#!/usr/bin/env python3
"""Launch the on-device FonLume 4 voice studio on an Apple Silicon Mac."""

import argparse
import os
import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def bootstrap():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("FonLume 4 usa MLX. Abra o Terminal nativo de um Mac com Apple Silicon.")
    # A plain python3 invocation can use the same locked environment as uv run.
    if Path(sys.prefix).resolve() == (ROOT / ".venv").resolve():
        return
    uv = shutil.which("uv")
    if uv:
        command = [uv, "run", "--locked", "--project", str(ROOT), "--python", "3.12"]
        if "--offline" in sys.argv[1:]:
            command.append("--offline")
        os.execv(uv, [*command, "python", str(ROOT / "demo.py"), *sys.argv[1:]])
    python = ROOT / ".venv/bin/python"
    if python.is_file():
        os.execv(python, [str(python), str(ROOT / "demo.py"), *sys.argv[1:]])
    sys.exit("Instale uv com 'brew install uv' e rode 'uv run --locked demo.py'.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use verified local files only")
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the local URL without opening it"
    )
    parser.add_argument(
        "--port", type=int, default=0, help="Local port, defaults to an available one"
    )
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/fonlume-4")
    parser.add_argument("--language", choices=("auto", "pt", "en"), default="auto")
    parser.add_argument(
        "--voice",
        choices=("fonlume", "base", "both"),
        default="fonlume",
        help="Experimental FonLume 4 (default), Cohere Transcribe 2.0 base, or both with --check",
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text", help="Edit a string without microphone or server")
    inputs.add_argument(
        "--check", type=Path, metavar="AUDIO", help="Process one local audio file and exit"
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Port must be between 0 and 65535.")
    if args.voice == "both" and not args.check:
        parser.error("--voice both requires --check AUDIO.")
    if args.voice == "base" and args.text is not None:
        parser.error("--voice selects a speech recognizer and cannot be used with --text.")
    bootstrap()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TRANSFORMERS_OFFLINE="1",
    )

    import asyncio

    from studio import check, serve

    try:
        if args.check or args.text is not None:
            check(args)
        else:
            asyncio.run(serve(args))
    except (KeyboardInterrupt, EOFError):
        print("\nFonLume encerrado.")
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
