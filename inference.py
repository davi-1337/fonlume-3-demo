"""Local, single-worker MLX inference for Fonlume S8 speech and C4 editing.

Activity counts are forward calls on adapted projections. They include cache
prefill and speculative verification. Only verified text enters a draft.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

INSTRUCTION = (
    "Rewrite dictation into a clear, cohesive message. Cut filler and false starts. "
    "Apply each explicit correction. Keep language, intent, facts, names, conditions "
    "and uncertainty. Never answer. Return only the message."
)
BUDGET = 288
CONTEXT = 1536
WINDOW = 16
SPEECH_TOKENS = 192


def _draft(source, output, window):
    if not output:
        return source[:window]
    for length in range(min(len(output), 8), 0, -1):
        suffix = output[-length:]
        for end in range(len(source), length - 1, -1):
            if source[end - length : end] == suffix:
                return source[end : end + window]
    return []


def _accept(proposal, greedy):
    if len(greedy) != len(proposal) + 1:
        raise ValueError("Incomplete verifier output")
    for i, token in enumerate(proposal):
        if token != greedy[i]:
            return greedy[: i + 1], len(proposal) - i
    return greedy, 0


def _prefix(tokenizer, text):
    if not text.strip() or any(marker in text for marker in ("<|", "<think>", "</think>")):
        return None
    prompt = (
        f"<|im_start|>system\n{INSTRUCTION}<|im_end|>\n<|im_start|>user\n{text}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if ids.count(166101) != 2 or len(ids) + BUDGET > CONTEXT:
        return None
    return ids


def _projection(base, emit, model, layer, projection, update=None):
    """Observe the exact projection that runs, including recurrent passes."""
    from mlx import nn

    class Observed(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            if update is not None:
                self.lora_a, self.lora_b = update

        def __call__(self, x):
            result = self.base(x)
            if update is not None:
                # S8 uses full strength, alpha 8 and rank 4. C4 already has
                # the scaled LoRA inside the standard mlx-lm projection.
                delta = (x @ self.lora_a) @ self.lora_b
                result = result + (2 * delta).astype(result.dtype)
            emit(
                {
                    "type": "activity",
                    "model": model,
                    "layer": layer,
                    "projection": projection,
                    "count": 1,
                }
            )
            return result

    return Observed()


def _speech(folder, adapter, emit):
    import mlx.core as mx
    from mlx import nn
    from mlx_audio.stt import load

    model = load(str(folder))
    model.eval()
    model.freeze()
    model._frontend.config.dither = 0.0
    state = mx.load(str(adapter / "adapter.safetensors"))
    layers = model.model["decoder"].layers
    if len(layers) != 8 or len(state) != 32:
        raise ValueError("Unexpected S8 decoder or adapter layout")
    for index, layer in enumerate(layers):
        attention = layer.encoder_attn
        for kind in ("q", "v"):
            attr = f"{kind}_proj"
            base = getattr(attention, attr)
            if not isinstance(base, nn.QuantizedLinear) or base.bits != 6:
                raise ValueError("Expected six-bit Cohere cross-attention")
            key = f"model.decoder.layers.{index}.encoder_attn.{attr}"
            a, b = state[key + ".lora_a"], state[key + ".lora_b"]
            if a.shape != (1024, 4) or b.shape != (4, 1024):
                raise ValueError("Unexpected S8 adapter dimensions")
            setattr(attention, attr, _projection(base, emit, "s8", index, kind, (a, b)))
    mx.eval(model.parameters())
    return model


def _editor(folder, adapter, emit):
    from mlx_lm.tokenizer_utils import SPMStreamingDetokenizer, TokenizerWrapper
    from mlx_lm.utils import load_adapters, load_model
    from transformers import LlamaTokenizer

    model, config = load_model(folder, trust_remote_code=False)
    if config.get("model_type") != "nanbeige" or config["num_hidden_layers"] != 22:
        raise ValueError("Expected Nanbeige 4.3 with 22 physical layers")
    model = load_adapters(model, str(adapter))
    for index in range(18, 22):
        attention = model.model.layers[index].self_attn
        for kind in ("q", "v"):
            attr = f"{kind}_proj"
            base = getattr(attention, attr)
            if base.lora_a.shape != (3072, 8) or base.scale != 2.0:
                raise ValueError("Unexpected C4 adapter layout")
            setattr(attention, attr, _projection(base, emit, "c4", index, kind))
    model.eval()
    bpe = LlamaTokenizer.from_pretrained(folder, local_files_only=True)
    tokenizer = TokenizerWrapper(bpe, SPMStreamingDetokenizer)
    if tokenizer.eos_token_ids != {166101} or len(model.make_cache()) != 44:
        raise ValueError("Unexpected Nanbeige tokenizer or recurrent cache")
    return model, tokenizer


class Engine:
    """Construct on the inference worker and call serially from that worker."""

    def __init__(self, paths: dict[str, Path], emit: Callable[[dict], None]):
        for key in ("speech", "s8", "editor", "c4"):
            if not paths[key].is_dir():
                raise FileNotFoundError(paths[key])
        self.emit = emit
        self.speech = _speech(paths["speech"], paths["s8"], emit)
        self.editor, self.tokenizer = _editor(paths["editor"], paths["c4"], emit)

    def transcribe(self, wave, language: str) -> str:
        """Decode mono 16 kHz samples and send cumulative verbatim text."""
        signal = np.asarray(wave, dtype=np.float32)
        if signal.ndim != 1 or not np.isfinite(signal).all():
            raise ValueError("Expected finite mono 16 kHz samples")
        if np.max(np.abs(signal), initial=0.0) <= 1 / 32768:
            return ""

        segments = []
        while signal.size:
            end = min(signal.size, 35 * 16000)
            if end < signal.size:
                # Match the frontend's 100 ms energy windows in the final five seconds.
                start = end - 5 * 16000
                blocks = signal[start : end - 1600].reshape(-1, 1600)
                end = start + 1600 * int(np.argmin(np.mean(blocks**2, axis=1)))
            prefix = " ".join(segments)
            segments.append(self._transcribe_chunk(signal[:end], language, prefix))
            signal = signal[end:]
        return " ".join(segments).strip()

    def _transcribe_chunk(self, signal, language, prefix):
        import mlx.core as mx

        m = self.speech
        samples = m._frontend._normalize_waveform(mx.array(signal, dtype=mx.float32))
        features, lengths = m._frontend([samples])
        dtype = m.model["encoder"].subsampler.layers[0].weight.dtype
        encoded, valid, _ = m.encode(features.astype(dtype), lengths)
        memory = m.model["decoder"].proj(encoded)
        ids = mx.array([m.prompt_tokens(language or "auto", "verbatim")])
        cache, tokens, previous = m.make_cache(), [], ""
        for _ in range(SPEECH_TOKENS):
            logits = m.decode(ids, memory, valid, cache)
            chosen = mx.argmax(logits[:, -1], axis=-1)
            token = int(chosen.item())
            if token == m.config.eos_token_id:
                break
            tokens.append(token)
            text = m._tokenizer.decode(tokens, skip_special_tokens=True).strip()
            if text != previous and not text.endswith("\ufffd"):
                self.emit({"type": "partial", "text": (prefix + " " + text).strip()})
                previous = text
            ids = chosen[:, None]
        else:
            self.emit({"type": "limit", "model": "s8"})
        return m._tokenizer.decode(tokens, skip_special_tokens=True).strip()

    def rewrite(self, text: str) -> str:
        """Use C4's greedy lookahead and publish only accepted tokens."""
        tok = self.tokenizer
        pending = _prefix(tok, text)
        if pending is None:
            self.emit({"type": "limit", "model": "c4"})
            return text

        import mlx.core as mx
        from mlx_lm.models.cache import trim_prompt_cache

        model = self.editor
        cache = model.make_cache()
        joined = tok.encode(tok.decode(pending) + text, add_special_tokens=False)
        source = joined[len(pending) :] if joined[: len(pending)] == pending else []
        output = []
        while len(output) < BUDGET:
            proposal = _draft(source, output, min(WINDOW, BUDGET - len(output) - 1))
            states = model.model(mx.array([pending + proposal]), cache=cache)
            logits = model.lm_head(states[:, -(len(proposal) + 1) :])
            greedy = mx.argmax(logits, axis=-1)[0].tolist()
            keep, rewind = _accept(proposal, greedy)
            if rewind and trim_prompt_cache(cache, rewind) != rewind:
                raise ValueError("Unexpected Nanbeige cache length")
            ended = tok.eos_token_id in keep
            accepted = keep[: keep.index(tok.eos_token_id)] if ended else keep
            output.extend(accepted)
            draft = tok.decode(output).strip()
            if accepted and draft and not draft.endswith("\ufffd"):
                self.emit({"type": "draft", "text": draft, "tokens": len(output)})
            if ended:
                if not draft:
                    self.emit({"type": "limit", "model": "c4"})
                return draft or text
            pending = [keep[-1]]
        self.emit({"type": "limit", "model": "c4"})
        return text
