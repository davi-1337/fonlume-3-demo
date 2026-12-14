"""CPU-only integration tests. No network or real weights are needed."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import assets


class Response(io.BytesIO):
    status = 200


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cache = root / "cache"
        self.manifest = root / "weights.json"
        self.models = assets._manifest()
        self.sources = {key: root / "source" / key for key in self.models}
        self.events = []
        self.contents = {}
        self.requests = {}
        self.total = 0
        for key, model in self.models.items():
            model["revision"] = "a" * 40
            for name, entry in model["files"].items():
                data = (key + "/" + name).encode() * 24
                self.contents[key, name] = data
                entry.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
                self.total += len(data)
                url = (
                    f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{name}"
                )
                self.requests[url] = data
        self.save()
        self.enterContext(patch.object(assets, "MANIFEST", self.manifest))
        self.enterContext(patch.object(assets, "SOURCES", self.sources))
        self.enterContext(patch.object(assets, "_CHUNK", 32))
        self.enterContext(patch.object(assets.time, "sleep"))
        self.network = self.enterContext(
            patch.object(assets, "_open", side_effect=lambda url: Response(self.requests[url]))
        )

    def save(self):
        self.manifest.write_text(json.dumps(self.models))

    def populate_sources(self):
        for (key, name), data in self.contents.items():
            path = self.sources[key] / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)

    def run_prepare(self, offline=False):
        self.events.clear()
        return assets.prepare(self.cache, self.events.append, offline)

    def assert_progress(self):
        self.assertEqual(self.events[0]["done"], 0)
        self.assertEqual(self.events[-1]["done"], self.total)
        self.assertEqual(self.events[-1]["status"], "ready")
        last = 0
        for event in self.events:
            self.assertEqual(set(event), {"type", "status", "file", "key", "done", "total"})
            self.assertEqual(event["type"], "download")
            self.assertIn(event["status"], {"verify", "download", "ready"})
            self.assertEqual(event["total"], self.total)
            self.assertIn((event["key"], event["file"]), self.contents)
            self.assertGreaterEqual(event["done"], last)
            last = event["done"]

    def test_clean_download_then_offline_cache(self):
        with patch.object(assets.time, "monotonic", return_value=1):
            dirs = self.run_prepare()
        self.assert_progress()
        self.assertEqual(len(self.events), 2 * len(self.contents))
        self.assertEqual(self.network.call_count, len(self.contents))
        for (key, name), data in self.contents.items():
            self.assertEqual((dirs[key] / name).read_bytes(), data)
        self.network.reset_mock()
        self.assertEqual(self.run_prepare(offline=True), dirs)
        self.assert_progress()
        self.network.assert_not_called()
        self.assertNotIn("download", {event["status"] for event in self.events})

    def test_complete_sibling_never_copies_or_downloads(self):
        self.populate_sources()
        self.assertEqual(self.run_prepare(offline=True), self.sources)
        self.assert_progress()
        self.assertFalse(self.cache.exists())
        self.network.assert_not_called()

    def test_partial_sibling_reuses_verified_files(self):
        self.populate_sources()
        missing = self.sources["speech"] / "config.json"
        missing.unlink()
        dirs = self.run_prepare()
        self.assertEqual(self.network.call_count, 1)
        self.assertFalse(missing.exists())
        self.assertEqual(dirs["speech"], self.cache / "speech")
        for (key, name), data in self.contents.items():
            self.assertEqual((dirs[key] / name).read_bytes(), data)
        self.network.reset_mock()
        self.assertEqual(self.run_prepare(offline=True), dirs)
        self.network.assert_not_called()

    def test_corrupt_cache_cannot_be_accepted_or_poisoned_by_a_bad_download(self):
        dirs = self.run_prepare()
        self.network.reset_mock()
        path = dirs["s8"] / "adapter.safetensors"
        corrupt = b"!" * path.stat().st_size
        path.write_bytes(corrupt)
        with self.assertRaises(FileNotFoundError):
            self.run_prepare(offline=True)
        self.network.assert_not_called()
        for payload in [b"short", b"?" * len(corrupt), corrupt + b"x"]:
            self.network.side_effect = lambda _, payload=payload: Response(payload)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_prepare()
            self.assertEqual(path.read_bytes(), corrupt)
            self.assertFalse(list(self.cache.rglob("*.part")))
            self.assertLess(self.events[-1]["done"], self.total)

    def test_interruption_leaves_previous_files_and_retry_finishes(self):
        urls = list(self.requests)
        self.network.side_effect = [
            Response(self.requests[urls[0]]),
            TimeoutError(),
            TimeoutError(),
            TimeoutError(),
        ]
        with self.assertRaises(OSError):
            self.run_prepare()
        self.assertFalse(list(self.cache.rglob("*.part")))
        self.assertEqual(len([p for p in self.cache.rglob("*") if p.is_file()]), 1)
        self.network.reset_mock()
        self.network.side_effect = lambda url: Response(self.requests[url])
        self.run_prepare()
        self.assert_progress()
        self.assertEqual(self.network.call_count, len(self.contents) - 1)
        self.assertNotIn(urls[0], [c.args[0] for c in self.network.call_args_list])

    def test_cancellation_while_writing_never_promotes_partial_file(self):
        class Interrupted(Response):
            def read(self, size):
                if self.tell() > 0:
                    raise KeyboardInterrupt
                return super().read(size)

        self.network.side_effect = lambda url: Interrupted(self.requests[url])
        with self.assertRaises(KeyboardInterrupt):
            self.run_prepare()
        self.assertFalse([p for p in self.cache.rglob("*") if p.is_file()])

    def test_paths_revisions_and_extra_weights_are_rejected(self):
        original = self.manifest.read_bytes()
        for revision in ["main", "abc", "../main", "0" * 39]:
            self.models["speech"]["revision"] = revision
            self.save()
            with self.assertRaisesRegex(ValueError, "immutable"):
                self.run_prepare()
        self.models = json.loads(original)
        self.models["s8"]["files"]["../escape"] = self.models["s8"]["files"].pop(
            "adapter.safetensors"
        )
        self.save()
        with self.assertRaisesRegex(ValueError, "file list"):
            self.run_prepare()
        self.manifest.write_bytes(original)
        folder = self.cache / "speech"
        folder.mkdir(parents=True)
        extra = folder / "unexpected.safetensors"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "Unexpected files"):
            self.run_prepare()
        extra.unlink()
        (folder / "alignment_tokenizer").symlink_to(self.cache, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Unexpected files"):
            self.run_prepare()
        self.network.assert_not_called()

    def test_missing_revision_in_adapter_is_rejected_before_fetch(self):
        self.models["s8"]["revision"] = ""
        self.save()
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.run_prepare()
        self.network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
