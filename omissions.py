"""Small lexical verifier for a single, completed rewrite. No neural runtime."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

TERMS = re.compile(r"[^\W_]+(?:[’'][^\W_]+)?")
FEATURES = (
    "source_log",
    "output_log",
    "length_change",
    "missing_log",
    "missing_rate",
    "unmatched_types",
    "new_log",
    "new_rate",
    "gap_log",
    "gap_rate",
    "gap_share",
    "prefix_log",
    "suffix_log",
    "run_count",
    "repeated_share",
    "lost_types_log",
)


def words(text):
    return TERMS.findall(unicodedata.normalize("NFKC", text).casefold())


def features(source, candidate):
    a, b = words(source), words(candidate)
    ca, cb = Counter(a), Counter(b)
    n, m = len(a), len(b)
    missing, added = sum((ca - cb).values()), sum((cb - ca).values())
    types = len(ca.keys() - cb.keys())
    # The final zero-width block makes a trailing loss observable.
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    prev = 0
    gaps = []
    for block in blocks:
        gaps.append(block.a - prev)
        prev = block.a + block.size
    gap = max(gaps)
    return (
        math.log1p(n),
        math.log1p(m),
        (n - m) / max(n, m, 1),
        math.log1p(missing),
        missing / max(1, n),
        types / max(1, len(ca)),
        math.log1p(added),
        added / max(1, m),
        math.log1p(gap),
        gap / max(1, n),
        gap / max(1, sum(gaps)),
        math.log1p(gaps[0]),
        math.log1p(gaps[-1]),
        math.log1p(sum(d > 0 for d in gaps)),
        (missing - types) / max(1, missing),
        math.log1p(types),
    )


class Verifier:
    def __init__(self, data):
        self.coef = tuple(data["coefficients"])
        self.intercept = data["intercept"]
        self.cutoff = data["cutoff"]
        if (
            data["version"] != 1
            or tuple(data["features"]) != FEATURES
            or len(self.coef) != len(FEATURES)
            or not 0 <= self.cutoff <= 1
            or not all(
                math.isfinite(v) for v in (*self.coef, self.intercept, self.cutoff)
            )
        ):
            raise ValueError("Invalid lexical verifier parameters")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_bytes()))

    def risk(self, source, candidate):
        if source == candidate:
            return 0.0
        v = features(source, candidate)
        z = self.intercept + math.fsum(w * t for w, t in zip(self.coef, v, strict=True))
        return 1 / (1 + math.exp(-max(-60, min(60, z))))

    def flag(self, source, candidate):
        return self.risk(source, candidate) > self.cutoff

    def verify(self, source, candidate):
        return source if self.flag(source, candidate) else candidate
