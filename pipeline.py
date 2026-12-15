"""One serial MLX worker. Keep recordings only for the current connection."""

from __future__ import annotations

import asyncio
import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly

import assets
from inference import Engine
from instruments import Atlas

RATE = 16_000
SECONDS = 35
LANGUAGES = ("pt", "en", "auto")
VOICES = ("fonlume", "base")


def mono16(wave: np.ndarray, rate: int) -> np.ndarray:
    if type(rate) is not int or not 8_000 <= rate <= 192_000:
        raise ValueError("Invalid sample rate")
    signal = np.asarray(wave, dtype=np.float32)
    if signal.ndim != 1 or not np.isfinite(signal).all() or len(signal) > rate * SECONDS:
        raise ValueError("Use up to 35 seconds of finite, mono audio")
    if not len(signal):
        return signal
    signal = np.clip(signal, -1, 1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        signal = resample_poly(signal, RATE // divisor, rate // divisor)
    return np.ascontiguousarray(signal, dtype=np.float32)


def audible(wave):
    # Reject digital silence and a continuous near-zero mic floor before the
    # recognizer normalizes the waveform. This is not a voice detector.
    if len(wave) < RATE // 5:
        return False
    blocks = wave[: len(wave) // 320 * 320].reshape(-1, 320)
    return bool(np.count_nonzero(np.mean(blocks**2, axis=1) > 0.001**2) >= 3)


class Runtime:
    """Use the same thread to load and call both MLX models across utterances."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fonlume")
        self.stopping = threading.Event()
        self.engine = self.atlas = None
        self.report = lambda event: None
        self.owner = None

    def load(self, cache: Path, offline: bool, emit):
        def progress(event):
            if self.stopping.is_set():
                raise InterruptedError("Closing studio")
            emit(event)

        paths = assets.prepare(cache, progress, offline)
        progress({"type": "loading"})
        self.atlas = Atlas(paths)
        self.engine = Engine(paths, lambda event: self.report(event))

    def run(self, report, action, *args):
        self.report = report
        try:
            if action == "voice":
                voice = args[3] if len(args) > 3 else "fonlume"
                if voice not in VOICES:
                    raise ValueError("Invalid speech recognizer")
                samples = mono16(args[0], args[1])
                if not audible(samples):
                    return ""
                if voice == "base":
                    from model_layers import base_voice

                    with base_voice():
                        return self.engine.transcribe(samples, args[2])
                return self.engine.transcribe(samples, args[2])
            return self.engine.rewrite(args[0])
        finally:
            self.report = lambda event: None

    def close(self):
        self.stopping.set()
        self.pool.shutdown(wait=False, cancel_futures=True)


class Take:
    """A single dictation with at most one pending preview and one final decode."""

    def __init__(self, runtime, send, rate, language, live, voice="fonlume"):
        if type(rate) is not int or not 8_000 <= rate <= 192_000 or language not in LANGUAGES:
            raise ValueError("Bad recording format")
        if voice not in VOICES:
            raise ValueError("Invalid speech recognizer")
        self.voice = voice
        self.runtime, self.send = runtime, send
        self.loop = asyncio.get_running_loop()
        self.rate, self.language, self.live = rate, language, live
        self.data = bytearray()
        self.preview = self.final = None
        self.next_preview = 1.25
        self.counts = Counter()
        self.flush_handle = None
        self.cancelled = False
        self.limits = set()

    def append(self, chunk):
        if self.final is not None or not chunk or len(chunk) % 4:
            raise ValueError("Unexpected audio")
        if len(self.data) + len(chunk) > self.rate * SECONDS * 4:
            raise ValueError("Clip exceeds 35 seconds")
        self.data.extend(chunk)
        duration = len(self.data) / (4 * self.rate)
        if (
            self.live
            and duration >= self.next_preview
            and (self.preview is None or self.preview.done())
        ):
            self.next_preview = duration + 1.5
            self.preview = self.loop.create_task(self._peek(bytes(self.data)))

    def _events(self, event, provisional):
        if self.cancelled:
            return
        kind = event["type"]
        if kind == "activity":
            key = (event["model"], event["layer"], event["projection"])
            self.counts[key] += event["count"]
            if self.flush_handle is None:
                self.flush_handle = self.loop.call_later(0.025, self.flush)
        elif not provisional:
            if kind == "limit":
                self.limits.add(event["model"])
            self.send(event)

    def flush(self):
        if self.flush_handle:
            self.flush_handle.cancel()
            self.flush_handle = None
        if self.counts and not self.cancelled:
            # Batch UI updates, preserving every actual projection call.
            self.send({"type": "activity", "calls": [[*k, n] for k, n in self.counts.items()]})
        self.counts.clear()

    async def _run(self, action, *args, provisional=False):
        def emit(event):
            if not self.cancelled and not self.runtime.stopping.is_set():
                self.loop.call_soon_threadsafe(self._events, event, provisional)

        if action == "voice" and self.voice == "base":
            args = (*args, self.voice)
        return await self.loop.run_in_executor(
            self.runtime.pool, self.runtime.run, emit, action, *args
        )

    async def _peek(self, data):
        try:
            text = await self._run(
                "voice", np.frombuffer(data, "<f4"), self.rate, self.language, provisional=True
            )
            if text and not self.cancelled and self.final is None:
                self.send({"type": "preview", "text": text})
        except (ValueError, RuntimeError, OSError):
            # The final pass always receives the complete capture.
            return

    def finish(self):
        if self.final is not None or self.cancelled:
            raise ValueError("Not recording")
        self.final = self.loop.create_task(self._finish())

    async def _finish(self):
        started = perf_counter()
        try:
            self.send({"type": "decoding"})
            if self.preview is not None:
                await self.preview
            if self.cancelled:
                return
            data = np.frombuffer(bytes(self.data), "<f4")
            self.data.clear()
            before = perf_counter()
            text = await self._run("voice", data, self.rate, self.language)
            after = perf_counter()
            if self.cancelled:
                return
            if not text.strip():
                self.flush()
                self.send({"type": "silent"})
                return
            self.flush()
            self.send(
                {"type": "transcript", "text": text, "ms": round((after - before) * 1000)}
            )
            draft = await self._run("edit", text)
            end = perf_counter()
            if not self.cancelled:
                self.flush()
                self.send(
                    {
                        "type": "result",
                        "text": draft,
                        "original": text,
                        "seconds": len(data) / self.rate,
                        "voice_ms": round((after - before) * 1000),
                        "edit_ms": round((end - after) * 1000),
                        "total_ms": round((end - started) * 1000),
                        "limits": sorted(self.limits),
                    }
                )
        except asyncio.CancelledError:
            raise
        except (
            ValueError,
            RuntimeError,
            OSError,
            ImportError,
            KeyError,
            TypeError,
            MemoryError,
        ) as error:
            if not self.cancelled:
                print("Inference failed", type(error).__name__, flush=True)
                self.send({"type": "error", "code": "inference"})
        finally:
            self.release()

    def release(self):
        self.data.clear()
        self.flush()
        if self.runtime.owner is self:
            self.runtime.owner = None

    def cancel(self):
        self.cancelled = True
        for job in (self.preview, self.final):
            if job and not job.done():
                job.cancel()
        self.release()
