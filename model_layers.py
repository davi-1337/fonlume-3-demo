"""Exact matrix layouts used in the published FonLume 4 checkpoints."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar

import mlx.core as mx
from mlx import nn

_BASE_VOICE = ContextVar("base_voice", default=False)


@contextmanager
def base_voice():
    """Use Cohere's original projections on this call, sharing the loaded 6-bit model."""
    token = _BASE_VOICE.set(True)
    try:
        yield
    finally:
        _BASE_VOICE.reset(token)


def validated(state, key, dims, dtype=mx.bfloat16):
    value = state.get(key)
    if value is None or value.shape != dims or value.dtype != dtype:
        raise ValueError(f"Unexpected size or data type for {key}")
    if not mx.all(mx.isfinite(value)).item():
        raise ValueError(f"Invalid coefficients in {key}")
    return value


class Matrix(nn.Module):
    """Add a full offset only in the recurrence where it was trained."""

    def __init__(self, projection, delta, emit, key, layer, kind, policy=None, first=None):
        super().__init__()
        self.projection = projection
        self.delta = delta
        self.early = first
        self.policy = policy
        self._emit = emit
        self._event = {
            "type": "activity",
            "model": key,
            "layer": layer,
            "projection": kind,
            "count": 1,
        }
        self.pass_id = 0

    def __call__(self, x):
        raw = self.projection(x)
        if self._event["model"] == "s8" and _BASE_VOICE.get():
            return raw
        if self.policy == "late" and self.pass_id == 0:
            return raw
        change = self.early if self.policy == "split" and self.pass_id == 0 else self.delta
        self._emit(dict(self._event))
        return raw + (x @ change.T).astype(raw.dtype)


class Bridge(nn.Module):
    """Optional frame-wise repair of the acoustic projection, before cross-attention."""

    def __init__(self, projection, state):
        super().__init__()
        self.projection = projection
        prefix = "model.multi_modal_projector.linear."
        self.stem = validated(state, prefix + "stem", (512, 1280)).astype(mx.float32)
        self.time = validated(state, prefix + "time", (512,)).astype(mx.float32)
        self.gate = validated(state, prefix + "gate", (1, 512)).astype(mx.float32)
        self.up = validated(state, prefix + "up", (1024, 512)).astype(mx.float32)

    def __call__(self, x):
        reference = self.projection(x)
        if _BASE_VOICE.get():
            return reference
        signal = mx.fast.layer_norm(x.astype(mx.float32), weight=None, bias=None, eps=1e-5)
        hidden = signal @ self.stem.T
        smooth = mx.pad(hidden, [(0, 0), (1, 1), (0, 0)])
        motion = (smooth[:, 2:] + smooth[:, :-2]) * 0.5 - hidden
        transformed = nn.silu(hidden + motion * self.time)
        gate = mx.sigmoid(transformed @ self.gate.T)
        scale = mx.sqrt(
            mx.mean(mx.square(reference.astype(mx.float32)), axis=-1, keepdims=True)
        )
        update = scale * gate * 0.25 * mx.tanh((transformed @ self.up.T) / 0.25)
        return reference + update.astype(reference.dtype)


def speech(folder, adapter, emit):
    from mlx_audio.stt import load

    model = load(str(folder))
    model._frontend.config.dither = 0.0
    state = mx.load(str(adapter / "adapter.safetensors"))
    decoder = model.model["decoder"]
    if len(decoder.layers) != 8 or len(state) not in (16, 20):
        raise ValueError("Expected eight Cohere Transcribe 2 decoder layers")
    if len(state) == 20:
        decoder.proj = Bridge(decoder.proj, state)
    for index, layer in enumerate(decoder.layers):
        attention = layer.encoder_attn
        for kind in ("q", "v"):
            attr = f"{kind}_proj"
            base = getattr(attention, attr)
            if not isinstance(base, nn.QuantizedLinear) or base.bits != 6:
                raise ValueError("Expected six-bit Cohere cross-attention")
            key = f"model.decoder.layers.{index}.encoder_attn.{attr}.delta"
            change = validated(state, key, (1024, 1024))
            setattr(attention, attr, Matrix(base, change, emit, "s8", index, kind))
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    return model


class Router:
    """Keep model features in FP32 for this small head, as in training."""

    def __init__(self, folder):
        state = mx.load(str(folder / "router.safetensors"))
        if len(state) != 2:
            raise ValueError("Invalid decision head")
        self.weight = validated(state, "weight", (3, 3072), mx.float32)
        self.bias = validated(state, "bias", (3,), mx.float32)

    def __call__(self, x):
        h = mx.fast.layer_norm(x.astype(mx.float32), weight=None, bias=None, eps=1e-5)
        return mx.softmax(h @ self.weight.T + self.bias, axis=-1)[0].tolist()


class Recurrent:
    """Run each physical block twice. Each logical layer owns a separate KV cache."""

    def __init__(self, model, policy):
        self._target = model
        self.make_cache = model.make_cache
        self.lm_head = model.lm_head
        self.policy = policy

    def model(self, ids, cache):
        if self.policy not in ("late", "split"):
            return self._target.model(ids, cache=cache)
        from mlx_lm.models.base import create_attention_mask

        stack = self._target.model
        x = stack.embed_tokens(ids)
        mask = create_attention_mask(x, cache[0])
        for p in (0, 1):
            for i, layer in enumerate(stack.layers):
                if i >= 10:
                    layer.self_attn.k_proj.pass_id = p
                    layer.self_attn.v_proj.pass_id = p
                x = layer(x, mask, cache[p * 22 + i])
            x = stack.norm(x)
        return x


def editor(folder, adapter, emit):
    from mlx_lm.tokenizer_utils import SPMStreamingDetokenizer, TokenizerWrapper
    from mlx_lm.utils import load_model
    from transformers import LlamaTokenizer

    model, config = load_model(folder, trust_remote_code=False)
    if (
        config.get("model_type") != "nanbeige"
        or len(model.model.layers) != 22
        or model.model.num_loops != 2
        or model.model.skip_loop_final_norm
    ):
        raise ValueError("Expected two passes of Nanbeige 4.3 with 22 physical layers")
    spec = json.loads((adapter / "adapter_config.json").read_text())
    mode = spec.get("policy", "dense")
    if (
        spec.get("fine_tune_type") != "dense_delta"
        or spec["num_layers"] != 12
        or spec["keys"] != ["self_attn.k_proj", "self_attn.v_proj"]
        or mode not in ("dense", "tied", "late", "drop", "split")
    ):
        raise ValueError("Unexpected recurrent adaptation policy")
    state = mx.load(str(adapter / "adapters.safetensors"))
    if len(state) != (48 if mode == "split" else 24):
        raise ValueError("Invalid recurrent matrix count")
    for index in range(10, 22):
        attention = model.model.layers[index].self_attn
        for kind in ("k", "v"):
            attr = f"{kind}_proj"
            base = getattr(attention, attr)
            key = f"model.layers.{index}.self_attn.{attr}."
            change = validated(state, key + "delta", (1024, 3072))
            early = validated(state, key + "early", (1024, 3072)) if mode == "split" else None
            setattr(attention, attr, Matrix(base, change, emit, "c4", index, kind, mode, early))
    model.eval()
    model.freeze()
    mx.eval(model.parameters())
    bpe = LlamaTokenizer.from_pretrained(folder, local_files_only=True)
    tokenizer = TokenizerWrapper(bpe, SPMStreamingDetokenizer)
    if tokenizer.eos_token_ids != {166101} or len(model.make_cache()) != 44:
        raise ValueError("Unexpected tokenizer or recurrent cache")
    return Recurrent(model, mode), tokenizer, Router(adapter)
