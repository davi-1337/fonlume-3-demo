"""Local, single-worker MLX inference for FonLume 4 dictation.

Activity counts are forward calls on adapted projections. They include cache
prefill and speculative verification. Only verified text enters a draft.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from omissions import Verifier
from rewrite_engine import accept as _accept
from rewrite_engine import decide
from rewrite_engine import draft as _draft
from rewrite_engine import prefix as _prefix

BUDGET = 2048
CONTEXT = 4096
WINDOW = 16
SPEECH_TOKENS = 192


class Engine:
    """Construct on the inference worker and call serially from that worker."""

    verifier: Verifier | None = None

    def __init__(self, paths: dict[str, Path], emit: Callable[[dict], None]):
        for key in ("speech", "s8", "editor", "c4"):
            if not paths[key].is_dir():
                raise FileNotFoundError(paths[key])
        self.emit = emit
        from model_layers import editor, speech

        self.verifier = Verifier.load(paths["c4"] / "omissions.json")
        self.speech = speech(paths["speech"], paths["s8"], emit)
        self.editor, self.tokenizer, self.router = editor(paths["editor"], paths["c4"], emit)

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

    def rewrite(self, text: str, *, window: int = WINDOW, direct: bool = False) -> str:
        """Read the route from the last prompt state. Verify every suggested token."""
        tok = self.tokenizer
        pending = _prefix(tok, text, CONTEXT)
        self.last_decision = None
        self.decode_stats = {"calls": 0, "proposed": 0, "accepted": 0, "emitted": 0}
        if pending is None:
            self.emit({"type": "limit", "model": "c4"})
            return text

        import mlx.core as mx
        from mlx_lm.models.cache import trim_prompt_cache

        if not 0 <= window <= 64:
            raise ValueError("Draft window must be between 0 and 64")
        model = self.editor
        cache = model.make_cache()
        cap = min(BUDGET, max(128, len(pending) + 64), CONTEXT - len(pending))
        joined = tok.encode(tok.decode(pending) + text, add_special_tokens=False)
        source = joined[len(pending) :] if joined[: len(pending)] == pending else []
        output = []
        probabilities = None

        def decision(action):
            self.last_decision = {"action": action, "probabilities": probabilities}
            self.emit({"type": "decision", **self.last_decision})

        while len(output) < cap:
            proposal = (
                _draft(source, output, min(window, cap - len(output) - 1))
                if output and window
                else []
            )
            states = model.model(mx.array([pending + proposal]), cache=cache)
            self.decode_stats["calls"] += 1
            if not output and not direct:
                probabilities = self.router(states[:, len(pending) - 1])
                action = decide(probabilities)
                decision(action)
                if action != "edit":
                    return text if action == "keep" else ""
            logits = model.lm_head(states[:, -(len(proposal) + 1) :])
            greedy = mx.argmax(logits, axis=-1)[0].tolist()
            keep, rewind = _accept(proposal, greedy)
            if rewind and trim_prompt_cache(cache, rewind) != rewind:
                raise ValueError("Unexpected Nanbeige cache length")
            ended = tok.eos_token_id in keep
            accepted = keep[: keep.index(tok.eos_token_id)] if ended else keep
            output.extend(accepted)
            self.decode_stats["proposed"] += len(proposal)
            self.decode_stats["accepted"] += min(len(proposal) - rewind, len(accepted))
            self.decode_stats["emitted"] = len(output)
            candidate = tok.decode(output)
            if accepted and candidate.strip() and not candidate.endswith("\ufffd"):
                self.emit({"type": "draft", "text": candidate, "tokens": len(output)})
            if ended:
                if direct:
                    return candidate
                if candidate.strip():
                    if self.verifier and self.verifier.flag(text, candidate):
                        decision("review")
                        self.emit({"type": "draft", "text": text, "tokens": len(output)})
                        return text
                    return candidate
                break
            pending = [keep[-1]]
        decision("review")
        self.emit({"type": "limit", "model": "c4"})
        return text
