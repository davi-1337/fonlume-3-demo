"""CPU-only checks of the shared voice model, CLI comparison and local recording."""

import asyncio
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

import demo
import pipeline
import studio


def layers(test):
    """Use an array stand-in and never import the installed MLX runtime."""
    mx = SimpleNamespace(bfloat16=np.float32)
    test.enterContext(
        patch.dict(
            sys.modules,
            {
                "mlx": SimpleNamespace(core=mx, nn=SimpleNamespace(Module=object)),
                "mlx.core": mx,
            },
        )
    )
    sys.modules.pop("model_layers", None)
    import model_layers

    return model_layers


class FakeEngine:
    def __init__(self, runtime, module):
        self.voices = []
        self.edits = []
        self.last_decision = {"action": "edit"}
        self.decode_stats = {"calls": 1}
        self.runtime = runtime
        self.layer = module.Matrix(
            lambda x: x, np.ones((1, 1)), lambda e: runtime.report(e), "s8", 0, "q"
        )

    def transcribe(self, samples, language):
        output = self.layer(np.ones((1, 1))).item()
        name = "adapted" if output == 2 else "original"
        self.voices.append((name, samples.copy(), language))
        return name

    def rewrite(self, text):
        self.edits.append(text)
        self.runtime.report(
            {"type": "activity", "model": "c4", "layer": 10, "projection": "k", "count": 1}
        )
        return text + "!"


def runtime_with_stub(test):
    runtime = pipeline.Runtime()
    test.addCleanup(runtime.close)
    runtime.engine = FakeEngine(runtime, layers(test))
    return runtime


class VoiceTests(unittest.TestCase):
    def test_base_bypasses_voice_only_and_restores_on_failure(self):
        module = layers(self)
        calls = []
        x = np.ones((1, 1))
        voice = module.Matrix(lambda x: x, x, calls.append, "s8", 3, "v")
        editor = module.Matrix(lambda x: x, x, calls.append, "c4", 10, "k")
        bridge = module.Bridge.__new__(module.Bridge)
        bridge.projection = lambda x: x
        with self.assertRaisesRegex(RuntimeError, "interrupt"), module.base_voice():
            self.assertIs(voice(x), x)
            self.assertIs(bridge(x), x)
            with module.base_voice():
                self.assertEqual(editor(x).item(), 2)
            self.assertIs(voice(x), x)
            self.assertEqual([r["model"] for r in calls], ["c4"])
            raise RuntimeError("interrupt")
        self.assertEqual(voice(x).item(), 2)
        self.assertEqual([r["model"] for r in calls], ["c4", "s8"])

    def test_cli_both_uses_identical_samples_and_one_editor(self):
        runtime = runtime_with_stub(self)
        sound = Mock()
        sound.samplerate, sound.channels = 16_000, 2
        sound.read.return_value = np.ones((16_000, 2), dtype=np.float32) * [0.0, 0.5]
        sound.__len__ = Mock(return_value=16_000)
        self.enterContext(
            patch.object(studio.sf, "SoundFile", return_value=contextlib.nullcontext(sound))
        )
        self.enterContext(patch.object(studio, "Runtime", return_value=runtime))
        load = self.enterContext(patch.object(runtime, "load"))
        args = SimpleNamespace(
            check=Path("unused.wav"), language="pt", voice="both", cache=None, offline=True
        )
        with contextlib.redirect_stdout(io.StringIO()) as out:
            studio.check(args)
        result = json.loads(out.getvalue())
        load.assert_called_once()
        self.assertEqual(result["base"]["calls"], {"s8": 0, "c4": 1})
        self.assertEqual(result["fonlume"]["calls"], {"s8": 1, "c4": 1})
        self.assertEqual(result["base"]["suggestion"], "original!")
        self.assertEqual(result["fonlume"]["suggestion"], "adapted!")
        self.assertEqual(runtime.engine.edits, ["adapted", "original"])
        a, b = runtime.engine.voices
        self.assertEqual(a[2], b[2])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[1], 0.25)

    def test_cli_default_keeps_text_schema(self):
        runtime = runtime_with_stub(self)
        self.enterContext(patch.object(studio, "Runtime", return_value=runtime))
        self.enterContext(patch.object(runtime, "load"))
        args = SimpleNamespace(check=None, text="plain", cache=None, offline=True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            studio.check(args)
        result = json.loads(out.getvalue())
        self.assertEqual(result["transcript"], "plain")
        self.assertEqual(result["suggestion"], "plain!")
        self.assertNotIn("base", result)
        self.assertEqual(runtime.engine.voices, [])

    def test_invalid_cli_combinations_fail_before_loading(self):
        for args in [["--voice", "both"], ["--voice", "base", "--text", "no audio"]]:
            with (
                patch.object(sys, "argv", ["demo.py", *args]),
                patch.object(demo, "bootstrap") as bootstrap,
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                demo.main()
            bootstrap.assert_not_called()


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_final_and_next_take(self):
        runtime = runtime_with_stub(self)
        events = []
        for mode, expected in [("base", "original"), ("fonlume", "adapted")]:
            events.clear()
            take = pipeline.Take(runtime, events.append, 16000, "en", True, mode)
            runtime.owner = take
            take.append(np.full(24000, 0.35, dtype="<f4").tobytes())
            await take.preview
            self.assertIn({"type": "preview", "text": expected}, events)
            take.finish()
            await take.final
            self.assertEqual(events[-1]["text"], expected + "!")
            self.assertFalse(take.data)
            self.assertIsNone(runtime.owner)
            hits = [call for e in events if e["type"] == "activity" for call in e["calls"]]
            self.assertEqual(
                sum(n for key, _, _, n in hits if key == "s8"), 0 if mode == "base" else 2
            )
            self.assertEqual(sum(n for key, _, _, n in hits if key == "c4"), 1)
        self.assertEqual(
            [v[0] for v in runtime.engine.voices], ["original"] * 2 + ["adapted"] * 2
        )

    async def test_websocket_defaults_overrides_and_releases_audio(self):
        server = studio.Studio(
            SimpleNamespace(language="auto", voice="base", cache=None, offline=True)
        )
        self.addCleanup(server.runtime.close)
        server.runtime.engine = FakeEngine(server.runtime, layers(self))
        server.runtime.atlas = SimpleNamespace(overview={})
        async with TestClient(TestServer(server.application())) as client:
            server.address = f"{client.host}:{client.port}"
            with (
                patch.object(server.runtime, "load"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                await server.setup()
            async with client.ws_connect("/stream", origin="http://" + server.address) as ws:
                self.assertEqual((await ws.receive_json())["voice"], "base")
                start = {"type": "start", "rate": 16000, "language": "pt", "live": False}
                await ws.send_json(dict(start, voice="unsupported"))
                self.assertEqual((await ws.receive_json())["code"], "format")
                self.assertIsNone(server.runtime.owner)
                for config, expected in [
                    (start, "original"),
                    (dict(start, voice="fonlume"), "adapted"),
                ]:
                    await ws.send_json(config)
                    self.assertEqual((await ws.receive_json())["type"], "started")
                    take = server.runtime.owner
                    await ws.send_bytes(np.full(6400, 0.2, dtype="<f4").tobytes())
                    await ws.send_json({"type": "finish"})
                    async with asyncio.timeout(2):
                        while (event := await ws.receive_json())["type"] != "result":
                            self.assertNotEqual(event["type"], "error")
                    self.assertEqual(event["original"], expected)
                    self.assertIsNone(server.runtime.owner)
                    self.assertFalse(take.data)
                await ws.send_json(start)
                await ws.receive_json()
                take = server.runtime.owner
                await ws.send_bytes(np.full(6400, 0.2, dtype="<f4").tobytes())
                await ws.send_json({"type": "cancel"})
                self.assertEqual((await ws.receive_json())["type"], "cancelled")
                self.assertIsNone(server.runtime.owner)
                self.assertFalse(take.data)
            self.assertEqual(set(server.state), {"type", "language", "voice", "weights"})


if __name__ == "__main__":
    unittest.main()
