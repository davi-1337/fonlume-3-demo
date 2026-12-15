"""Resolve only pinned, verified MLX assets. No Hub client, credentials or model code."""

import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.request
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

MANIFEST = Path(__file__).resolve().with_name("weights.json")
_LOCAL = MANIFEST.parent.parent / "nexo-model" / ".local" / "v2"
SOURCES = {
    "speech": _LOCAL / "large/base",
    "editor": _LOCAL / "nanbeige/base",
    "s8": _LOCAL.parent / "v4/hub/voice",
    "c4": _LOCAL.parent / "v4/hub/edit",
}
_COMMON = {
    "model.safetensors",
    "model.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
}
_ALLOWED = {
    "speech": _COMMON
    | {
        "alignment_tokenizer/tokenizer.json",
        "alignment_tokenizer/tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
    },
    "editor": _COMMON | {"added_tokens.json", "tokenizer.model"},
    "s8": {"adapter.safetensors"},
    "c4": {
        "adapters.safetensors",
        "adapter_config.json",
        "router.safetensors",
        "omissions.json",
    },
}
_CHUNK = 2**20


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate entry in weights.json")
    return result


def _manifest():
    models = json.loads(MANIFEST.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if set(models) != set(_ALLOWED):
        raise ValueError("Unexpected model list in weights.json")
    for key, model in models.items():
        if not re.fullmatch(r"[\w-]+/[\w-][\w.-]*", model["repo"], flags=re.ASCII):
            raise ValueError(f"Invalid public repository for {key}")
        revision = model["revision"]
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError(f"Expected an immutable revision for {key}")
        if model["files"].keys() != _ALLOWED[key]:
            raise ValueError(f"Unexpected file list for {key}")
        for entry in model["files"].values():
            if (
                type(entry["size"]) is not int
                or entry["size"] <= 0
                or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
            ):
                raise ValueError(f"Invalid size or SHA-256 for {key}")
    return models


class _Progress:
    """One monotonic byte counter. Retries never count the same file twice."""

    def __init__(self, emit, total):
        self.emit = emit
        self.total = total
        self.complete = self.high = 0
        self.last = None
        self.next_update = 0.0

    def update(self, key, name, status, count=0):
        current = (key, name, status)
        now = time.monotonic()
        if current == self.last and now < self.next_update:
            return
        self.last = current
        self.next_update = now + 0.125
        self.high = max(self.high, self.complete + count)
        self.emit(
            {
                "type": "download",
                "key": key,
                "file": name,
                "status": status,
                "done": self.high,
                "total": self.total,
            }
        )


def _safe(folder, files):
    """Keep unlisted weights and runtime configuration out of model discovery."""
    if folder.is_symlink():
        return False
    if not folder.exists():
        return True
    if not folder.is_dir():
        return False
    for name in files:
        part = folder
        for segment in Path(name).parts:
            part = part / segment
            if part.is_symlink():
                return False
    for item in folder.iterdir():
        if item.name in files or item.name == "manifest.json":
            continue
        if item.suffix.lower() in {".safetensors", ".bin", ".py", ".json", ".model", ".jinja"}:
            return False
    return True


def _stream(source, spec, report, dest=None):
    size = spec["size"]
    digest = hashlib.sha256()
    count = 0
    while block := source.read(_CHUNK):
        count += len(block)
        if count > size:
            return False
        digest.update(block)
        if dest is not None:
            dest.write(block)
        # Reserve the final byte until the digest passes and the file is in place.
        report(min(count, size - 1))
    return count == size and digest.hexdigest() == spec["sha256"]


def _valid(path, spec, report):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    report(0)
    with path.open("rb") as file:
        return _stream(file, spec, report)


class _HTTPSRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise OSError("Expected HTTPS for public weights")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url):
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    return urllib.request.build_opener(_HTTPSRedirect).open(request, timeout=90)


def _install(path, spec, source, report):
    """Replace a single file atomically. Never use a partial file as a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".asset-", suffix=".part", delete_on_close=False
    ) as temp:
        if not _stream(source, spec, report, temp):
            raise ValueError(f"Wrong length or SHA-256 for {path.name}")
        temp.flush()
        os.fsync(temp.fileno())
        os.replace(temp.name, path)


def _download(model, name, path, spec, report):
    revision = model["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Download requires an immutable revision")
    url = f"https://huggingface.co/{model['repo']}/resolve/{revision}/{name}"
    for attempt in range(3):
        report(0)
        try:
            with _open(url) as source:
                if source.status != 200:
                    raise OSError("Incomplete response")
                _install(path, spec, source, report)
            return
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                # Redirect URLs may contain temporary signatures. Never display them.
                raise OSError(f"Unable to download {name} ({type(exc).__name__})") from None
            time.sleep(2**attempt)


def prepare(cache: Path, emit, offline: bool = False) -> dict[str, Path]:
    """Return a verified directory for each model. An offline run never opens a URL."""
    models = _manifest()
    cache = Path(cache).expanduser().absolute()
    sizes = [s["size"] for m in models.values() for s in m["files"].values()]
    progress = _Progress(emit, sum(sizes))
    resolved = {}
    for key, model in models.items():
        files = model["files"]
        src = SOURCES[key]
        target = cache / key
        available = _safe(src, files)
        # A partial local installation may still supply large verified files.
        local = {}
        for name, spec in files.items():
            verify = partial(progress.update, key, name, "verify")

            if available and _valid(src / name, spec, verify):
                local[name] = src / name
            else:
                if not _safe(target, files):
                    raise ValueError(f"Unexpected files or links in the {key} cache")
                path = target / name
                if not _valid(path, spec, verify):
                    if offline:
                        raise FileNotFoundError(
                            f"Offline asset missing or damaged: {key}/{name}"
                        )
                    _download(
                        model,
                        name,
                        path,
                        spec,
                        partial(progress.update, key, name, "download"),
                    )
            progress.complete += spec["size"]
            progress.update(key, name, "ready")
        if len(local) == len(files):
            resolved[key] = src
        else:
            for name, src_file in local.items():
                dest = target / name
                if not _valid(dest, files[name], lambda n: None):
                    with src_file.open("rb") as file:
                        _install(dest, files[name], file, lambda n: None)
            resolved[key] = target
    return resolved
