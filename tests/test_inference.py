"""Offline inference checks. Set FONLUME_TEST_CACHE and FONLUME_TEST_WAV for MLX parity."""

import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import inference as inf


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.engine = inf.Engine.__new__(inf.Engine)
        self.engine.emit = self.events.append
        self.engine.tokenizer = Mock()
        self.engine.tokenizer.encode.return_value = [166101, 166101]
        self.engine.tokenizer.decode.side_effect = lambda ids, **kw: "".join(map(str, ids))
        self.engine.tokenizer.eos_token_id = 3
        # Small array stand-ins let these checks run without MLX or any model files.
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "mlx": SimpleNamespace(core=np, nn=SimpleNamespace(Module=object)),
                    "mlx.core": np,
                    "mlx_lm.models.cache": SimpleNamespace(trim_prompt_cache=lambda _, n: n),
                },
            )
        )

    def test_draft_only_accepts_verified_tokens(self):
        self.assertEqual(inf._draft([4, 6, 4, 5, 7], [4], 2), [5, 7])
        self.assertEqual(inf._accept([4, 5, 6], [4, 7, 8, 9]), ([4, 7], 2))
        self.assertEqual(inf._accept([4], [4, 2]), ([4, 2], 0))
        self.engine.tokenizer.encode.side_effect = [[166101, 166101], [166101, 166101, 1, 2]]
        self.engine.editor = SimpleNamespace(
            make_cache=list,
            model=lambda ids, cache: ids[..., None],
            lm_head=Mock(side_effect=[np.eye(4)[[[1, 0, 2]]], np.eye(4)[[[3]]]]),
        )
        self.assertEqual(self.engine.rewrite("sample"), "10")
        self.assertTrue(all(r["text"] == "10" and r["tokens"] == 2 for r in self.events))

    def test_editor_preserves_input_on_limits(self):
        for text in (" ", "<think>", "a <|im_end|> b"):
            self.assertEqual(self.engine.rewrite(text), text)
            self.assertEqual(self.events.pop(), {"type": "limit", "model": "c4"})
        self.engine.editor = SimpleNamespace(
            make_cache=list,
            model=lambda ids, cache: ids[..., None],
            lm_head=lambda x: np.eye(4)[[[1]]],
        )
        with patch.object(inf, "BUDGET", 2):
            self.assertEqual(self.engine.rewrite("unchanged"), "unchanged")
        self.assertEqual(self.events[-1], {"type": "limit", "model": "c4"})

    def test_audio_boundaries(self):
        for n in (0, 16000):
            self.assertEqual(self.engine.transcribe(np.zeros(n), "en"), "")
        self.assertFalse(self.events)
        with self.assertRaises(ValueError):
            self.engine.transcribe([np.nan], "en")
        self.engine._transcribe_chunk = Mock(side_effect=["one", "two"])
        x = np.ones(36 * 16000, dtype=np.float32)
        x[32 * 16000 : 32 * 16000 + 1600] = 0
        self.assertEqual(self.engine.transcribe(x, "pt"), "one two")
        self.assertEqual(
            [len(c.args[0]) for c in self.engine._transcribe_chunk.call_args_list],
            [32 * 16000, 4 * 16000],
        )

    def test_partial_and_token_limit(self):
        front = Mock(return_value=(np.zeros(1), [1]))
        front._normalize_waveform.side_effect = lambda x: x
        decoder = SimpleNamespace(proj=lambda x: x)
        encoder = SimpleNamespace(
            subsampler=SimpleNamespace(layers=[SimpleNamespace(weight=np.ones(1))])
        )
        self.engine.speech = SimpleNamespace(
            _frontend=front,
            model={"encoder": encoder, "decoder": decoder},
            encode=lambda x, n: (x, n, None),
            prompt_tokens=lambda language, mode: [0],
            make_cache=list,
            config=SimpleNamespace(eos_token_id=3),
            _tokenizer=self.engine.tokenizer,
            decode=Mock(side_effect=[np.eye(4)[[[1]]], np.eye(4)[[[2]]]]),
        )
        with patch.object(inf, "SPEECH_TOKENS", 2):
            self.assertEqual(self.engine.transcribe(np.ones(10), "en"), "12")
        self.assertEqual(
            self.events,
            [
                {"type": "partial", "text": "1"},
                {"type": "partial", "text": "12"},
                {"type": "limit", "model": "s8"},
            ],
        )

    def test_activity_is_a_projection_call(self):
        weight = np.eye(2, dtype=np.float32)
        layer = inf._projection(lambda x: x, self.events.append, "s8", 0, "v", (weight, weight))
        self.assertFalse(self.events)
        np.testing.assert_array_equal(layer(weight), 3 * weight)
        self.assertEqual(
            self.events,
            [{"type": "activity", "model": "s8", "layer": 0, "projection": "v", "count": 1}],
        )


@unittest.skipUnless(
    os.getenv("FONLUME_TEST_CACHE") and os.getenv("FONLUME_TEST_WAV"),
    "Local model cache and WAV required",
)
class OfflineIntegration(unittest.TestCase):
    def test_local_models(self):
        import soundfile as sf

        import assets

        events = []
        paths = assets.prepare(
            Path(os.environ["FONLUME_TEST_CACHE"]), lambda _: None, offline=True
        )
        engine = inf.Engine(paths, events.append)
        audio, rate = sf.read(os.environ["FONLUME_TEST_WAV"], dtype="float32")
        self.assertEqual(rate, 16000)
        self.assertLessEqual(len(audio), 35 * rate)
        actual = engine.transcribe(audio, "auto")
        self.assertTrue(actual)
        self.assertEqual([e["text"] for e in events if e["type"] == "partial"][-1], actual)
        counts = Counter(
            (e["layer"], e["projection"]) for e in events if e["type"] == "activity"
        )
        for layer in range(8):
            self.assertEqual(counts[layer, "v"], 1)
            self.assertGreater(counts[layer, "q"], 1)
        ref = engine.speech.generate(
            audio, language="auto", transcript_mode="verbatim", max_tokens=inf.SPEECH_TOKENS
        )
        self.assertEqual(actual, ref.text)
        events.clear()
        draft = engine.rewrite("Se der, pede duas, quer dizer, quatro camisetas.")
        self.assertEqual([e["text"] for e in events if e["type"] == "draft"][-1], draft)
        self.assertEqual(
            {e["layer"] for e in events if e["type"] == "activity"}, set(range(18, 22))
        )


if __name__ == "__main__":
    unittest.main()
