"""Bounded, deterministic views of FonLume 4 adapters and the editor router."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open

_ROWS, _COLUMNS, _PREVIEW = 96, 160, 48
_BLOCK = 131_072
_STORAGE = {"F32": "<f4", "BF16": "<u2"}


def _positions(length: int, limit: int) -> np.ndarray:
    """Evenly spaced integer positions including both ends, with no interpolation."""
    count = min(length, limit)
    return np.arange(count) * (length - 1) // max(1, count - 1)


def _measure(stream, name, shape, dtype):
    """Read one tensor in bounded blocks, keeping only previews and an inspection grid."""
    rows, cols = shape[0], shape[1] if len(shape) == 2 else 1
    size = rows * cols
    preview = _positions(size, _PREVIEW)
    grid = _positions(rows, _ROWS)[:, None] * cols + _positions(cols, _COLUMNS)
    indices = grid.ravel()
    samples = np.empty(len(preview), dtype="<f4")
    values = np.empty(len(indices), dtype="<f4")
    low, high, square_sum = math.inf, -math.inf, 0.0
    for start in range(0, size, _BLOCK):
        count = min(size - start, _BLOCK)
        chunk = np.fromfile(stream, dtype=_STORAGE[dtype], count=count)
        if len(chunk) != count:
            raise ValueError(f"Truncated tensor {name}")
        if dtype == "BF16":
            # BF16 stores the upper half of each IEEE binary32 value.
            chunk = (chunk.astype("<u4") << 16).view("<f4")
        if not np.isfinite(chunk).all():
            raise ValueError(f"Non-finite coefficient in {name}")
        low = min(low, float(chunk.min()))
        high = max(high, float(chunk.max()))
        square_sum += float(np.square(chunk, dtype=np.float64).sum())
        for positions, target in ((preview, samples), (indices, values)):
            a, b = positions.searchsorted([start, start + count])
            target[a:b] = chunk[positions[a:b] - start]
    return {
        "name": name,
        "shape": list(shape),
        "grid": list(grid.shape),
        "dtype": "FP32" if dtype == "F32" else dtype,
        "min": low,
        "max": high,
        "rms": math.sqrt(square_sum / size),
        "sample": samples.tolist(),
    }, values.tobytes()


def _spec(model: str, dense: bool):
    speech = model == "s8"
    layers = list(range(8) if speech else range(10, 22))
    projections = ["q", "v"] if speech else ["k", "v"]
    prefix = "model.decoder.layers" if speech else "model.layers"
    attention = "encoder_attn" if speech else "self_attn"
    shapes = (
        {"delta": (1024, 1024 if speech else 3072)}
        if dense
        else {"a": (3072, 8), "b": (8, 1024)}
    )
    plan = {}
    for layer in layers:
        for projection in projections:
            for factor, shape in shapes.items():
                suffix = "delta" if dense else f"lora_{factor}"
                name = f"{prefix}.{layer}.{attention}.{projection}_proj.{suffix}"
                plan[name] = (f"{model}-{layer}-{projection}-{factor}", shape)
    meta = {
        "layers": layers,
        "projections": projections,
        "factors": list(shapes),
        "kind": "dense" if dense else "lora",
        "size": sum(math.prod(shape) for _, shape in plan.values()),
    }
    return meta, plan


class Atlas:
    """Measure the adapter files once. Retain under 2.5 MB of FP32 grid payloads."""

    def __init__(self, paths: dict[str, Path]):
        self._grids: dict[str, bytes] = {}
        self.overview = {}
        try:
            for model, filename in (
                ("s8", "adapter.safetensors"),
                ("c4", "adapters.safetensors"),
            ):
                path = paths[model] / filename
                with safe_open(path, framework="np") as source:
                    names = source.keys()
                    dense = model == "s8" or any(k.endswith(".delta") for k in names)
                    meta, plan = _spec(model, dense)
                    meta["matrices"] = self._read(path, source, plan, dense)
                    self.overview[model] = meta
            router = paths["c4"] / "router.safetensors"
            with safe_open(router, framework="np") as source:
                plan = {
                    "weight": ("c4-router-weight", (3, 3072)),
                    "bias": ("c4-router-bias", (3,)),
                }
                self.overview["c4"]["router"] = {
                    "labels": ["keep", "edit", "empty"],
                    "size": 3 * 3072 + 3,
                    "matrices": self._read(router, source, plan, dense=False),
                }
        except SafetensorError as error:
            raise ValueError("Invalid adapter or router file") from error

    def _read(self, path, source, plan, dense):
        if set(source.keys()) != set(plan):
            raise ValueError(f"Unexpected tensor names in {path.name}")
        matrices = {}
        # safe_open validates the file shape, dtype and contiguous payload ranges.
        # Reading in file order also supports BF16 without an extra NumPy dtype library.
        with path.open("rb") as stream:
            header = int.from_bytes(stream.read(8), "little")
            stream.seek(8 + header)
            for name in source.offset_keys():
                key, shape = plan[name]
                tensor = source.get_slice(name)
                dtype = tensor.get_dtype()
                if tuple(tensor.get_shape()) != shape or dtype not in _STORAGE:
                    raise ValueError(f"Unexpected shape or precision for {name}")
                if not dense and dtype != "F32":
                    raise ValueError(f"Expected FP32 in {name}")
                matrices[key], self._grids[key] = _measure(stream, name, shape, dtype)
            if stream.read(1):
                raise ValueError(f"Unconsumed tensor data in {path.name}")
        return matrices

    def binary(self, key: str) -> bytes:
        """Signed FP32 samples in grid row order. Unknown keys never touch the filesystem."""
        return self._grids[key]
