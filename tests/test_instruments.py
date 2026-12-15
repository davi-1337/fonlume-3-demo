"""Synthetic sparse safetensors exercise the real Atlas layouts with no downloads."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from instruments import Atlas


def _file(path, tensors, dtype, *, bad_value=False):
    """Write sparse tensors with signed endpoints. The first payload has an interior marker."""
    header, size = {}, 0
    stride = 2 if dtype == "BF16" else 4
    for key, shape in reversed(list(tensors.items())):
        end = size + math.prod(shape) * stride
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [size, end]}
        size = end
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    base = 8 + len(encoded)

    def encoded_float(value):
        return struct.pack("<f", value)[-stride:]

    with path.open("wb") as out:
        out.write(struct.pack("<Q", len(encoded)))
        out.write(encoded)
        for i, meta in enumerate(header.values()):
            start, end = meta["data_offsets"]
            out.seek(base + start)
            out.write(encoded_float(-i - 1))
            out.seek(base + end - stride)
            out.write(encoded_float(i + 1))
        out.seek(base + stride)
        out.write(encoded_float(float("nan") if bad_value else -9.25))


def _fixture(root, *, dense, bad_value=False):
    speech = {
        f"model.decoder.layers.{layer}.encoder_attn.{p}_proj.delta": [1024, 1024]
        for layer in range(8)
        for p in "qv"
    }
    shapes = {"delta": [1024, 3072]} if dense else {"lora_a": [3072, 8], "lora_b": [8, 1024]}
    edit = {
        f"model.layers.{layer}.self_attn.{p}_proj.{factor}": shape
        for layer in range(10, 22)
        for p in "kv"
        for factor, shape in shapes.items()
    }
    _file(root / "adapter.safetensors", speech, "F32", bad_value=bad_value)
    _file(root / "adapters.safetensors", edit, "BF16" if dense else "F32")
    save_file(
        {
            "weight": np.arange(9216, dtype=np.float32).reshape(3, 3072),
            "bias": np.asarray([-2, 4, 0], np.float32),
        },
        root / "router.safetensors",
    )
    return {"s8": root, "c4": root}


class AtlasTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_dense_samples_and_statistics(self):
        atlas = Atlas(_fixture(self.root, dense=True))
        speech, edit = atlas.overview["s8"], atlas.overview["c4"]
        self.assertEqual((speech["size"], edit["size"]), (16_777_216, 75_497_472))
        self.assertEqual(speech["projections"], ["q", "v"])
        self.assertEqual(edit["projections"], ["k", "v"])
        self.assertEqual(edit["layers"], list(range(10, 22)))
        for section, key, width, dtype in (
            (speech, "s8-7-v-delta", 1024, "FP32"),
            (edit, "c4-21-v-delta", 3072, "BF16"),
        ):
            info = section["matrices"][key]
            self.assertEqual(info["dtype"], dtype)
            self.assertEqual(info["shape"], [1024, width])
            self.assertEqual(info["grid"], [96, 160])
            self.assertEqual((info["min"], info["max"]), (-9.25, 1))
            self.assertAlmostEqual(info["rms"], math.sqrt((9.25**2 + 2) / (1024 * width)))
            self.assertEqual(len(info["sample"]), 48)
            self.assertEqual(info["sample"][::47], [-1, 1])
            view = np.frombuffer(atlas.binary(key), dtype="<f4")
            self.assertEqual(len(view), 96 * 160)
            self.assertEqual(view[0], -1)
            self.assertEqual(view[-1], 1)
        self.assertLess(len(json.dumps(atlas.overview)), 100_000)
        byte_count = sum(
            len(atlas.binary(k))
            for section in (speech, edit, edit["router"])
            for k in section["matrices"]
        )
        self.assertLess(byte_count, 2_500_000)

    def test_lora_and_router_are_separate(self):
        atlas = Atlas(_fixture(self.root, dense=False))
        edit = atlas.overview["c4"]
        self.assertEqual(edit["kind"], "lora")
        self.assertEqual(edit["size"], 786_432)
        self.assertEqual(edit["factors"], ["a", "b"])
        self.assertEqual(len(edit["matrices"]), 48)
        self.assertEqual(edit["matrices"]["c4-10-k-a"]["grid"], [96, 8])
        self.assertEqual(edit["matrices"]["c4-10-k-b"]["grid"], [8, 160])
        self.assertEqual(edit["router"]["size"], 9219)
        self.assertEqual(edit["router"]["labels"], ["keep", "edit", "empty"])
        self.assertEqual(edit["router"]["matrices"]["c4-router-bias"]["grid"], [3, 1])
        np.testing.assert_array_equal(
            np.frombuffer(atlas.binary("c4-router-bias"), dtype="<f4"), [-2, 4, 0]
        )
        grid = np.frombuffer(atlas.binary("c4-router-weight"), dtype="<f4").reshape(3, -1)
        self.assertEqual(grid.shape, (3, 160))
        self.assertEqual(grid[1, 57], 3072 + (57 * 3071 // 159))
        self.assertEqual(grid[-1, -1], 9215)
        with self.assertRaises(KeyError):
            atlas.binary("c4-10-k-delta")

    def test_rejects_nonfinite_values_even_between_samples(self):
        paths = _fixture(self.root, dense=False, bad_value=True)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            Atlas(paths)

    def test_rejects_extra_tensors_and_invalid_router(self):
        paths = _fixture(self.root, dense=False)
        save_file(
            {"weight": np.eye(3, dtype=np.float32), "bias": np.zeros(3, dtype=np.float32)},
            self.root / "router.safetensors",
        )
        with self.assertRaisesRegex(ValueError, "shape or precision"):
            Atlas(paths)
        save_file({"other": np.ones(1, dtype=np.float32)}, self.root / "adapter.safetensors")
        with self.assertRaisesRegex(ValueError, "tensor names"):
            Atlas(paths)


if __name__ == "__main__":
    unittest.main()
