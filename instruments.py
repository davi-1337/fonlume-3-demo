"""Fixed adapter measurements for the local weight explorer."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


class Atlas:
    """Retain the original signed FP32 values, including the small LoRA factors."""

    def __init__(self, paths: dict[str, Path]):
        self.weights = {}
        self.overview = {}
        for model, filename, layers, size in (
            ("s8", "adapter.safetensors", range(8), 131_072),
            ("c4", "adapters.safetensors", range(18, 22), 425_984),
        ):
            tensors = load_file(str(paths[model] / filename))
            matrices = {}
            for name, values in sorted(tensors.items()):
                match = re.search(
                    r"\.layers\.(\d+)\.(?:encoder|self)_attn\.([qv])_proj\.lora_([ab])$", name
                )
                if not match or values.dtype != np.float32 or not np.isfinite(values).all():
                    raise ValueError(f"Unexpected {model} tensor")
                layer, proj, factor = match.groups()
                key = f"{model}-{layer}-{proj}-{factor}"
                self.weights[key] = values
                # Each small preview uses 48 evenly spaced scalars from this tensor.
                # The full tensor is available for exact inspection on demand.
                sample = values.ravel()[np.linspace(0, values.size - 1, 48, dtype=int)]
                matrices[key] = {
                    "name": name,
                    "shape": list(values.shape),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "rms": float(np.sqrt(np.mean(np.square(values, dtype=np.float64)))),
                    "sample": sample.tolist(),
                }
            expected = {
                f"{model}-{layer}-{proj}-{factor}"
                for layer in layers
                for proj in "qv"
                for factor in "ab"
            }
            if set(matrices) != expected or sum(self.weights[k].size for k in expected) != size:
                raise ValueError(f"Invalid {model} adapter size")
            self.overview[model] = {"layers": list(layers), "size": size, "matrices": matrices}

    def binary(self, key: str) -> bytes:
        return self.weights[key].astype("<f4", copy=False).tobytes()
