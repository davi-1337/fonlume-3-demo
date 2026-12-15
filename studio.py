"""Loopback-only HTTP and WebSocket interface for the voice studio."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import tempfile
import webbrowser
from functools import partial
from pathlib import Path
from time import perf_counter

import soundfile as sf
from aiohttp import WSMsgType, web

from pipeline import SECONDS, VOICES, Runtime, Take

WEB = Path(__file__).resolve().with_name("web")
SAMPLES = {
    "pt": ("Luciana", "Se tiver vaga, reserva pra terça, perdão, quinta de manhã."),
    "en": ("Samantha", "If there's room, book it for Tuesday, sorry, Thursday morning."),
}


def check(args):
    """Explicit CLI smoke test. The interactive server never logs a transcript."""
    if args.check:
        with sf.SoundFile(args.check) as f:
            if not 0 < len(f) <= f.samplerate * SECONDS or f.channels > 8:
                raise ValueError(
                    "Use a clip up to 35 seconds with no more than eight channels."
                )
            wave = f.read(dtype="float32", always_2d=True).mean(axis=1)
            rate = f.samplerate
    runtime = Runtime()
    voice = getattr(args, "voice", "fonlume")

    def evaluate(selected):
        calls = {"s8": 0, "c4": 0}

        def report(event):
            if event["type"] == "activity":
                calls[event["model"]] += event["count"]

        option = ("base",) if selected == "base" else ()
        start = perf_counter()
        text = (
            runtime.run(report, "voice", wave, rate, args.language, *option)
            if args.check
            else args.text
        )
        middle = perf_counter()
        draft = runtime.run(report, "edit", text) if text else ""
        end = perf_counter()
        return {
            "transcript": text,
            "suggestion": draft,
            "voice_ms": round((middle - start) * 1000),
            "edit_ms": round((end - middle) * 1000),
            "calls": calls,
            "decision": runtime.engine.last_decision if text else None,
            "verification": runtime.engine.decode_stats if text else None,
        }

    try:
        runtime.load(args.cache, args.offline, lambda e: None)
        result = {key: evaluate(key) for key in VOICES} if voice == "both" else evaluate(voice)
        print(json.dumps(result, ensure_ascii=False))
    finally:
        runtime.close()


async def sample(request):
    """Synthesize a fixed example locally only when requested. No microphone input."""
    item = SAMPLES.get(request.match_info["language"])
    if not item:
        raise web.HTTPNotFound()
    with tempfile.TemporaryDirectory(prefix="fonlume-example-") as directory:
        path = Path(directory) / "example.wav"
        voice, text = item
        proc = await asyncio.create_subprocess_exec(
            "/usr/bin/say",
            "-v",
            voice,
            "--data-format=LEI16@16000",
            "--file-format=WAVE",
            "-o",
            str(path),
            text,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(12):
                if await proc.wait() or not path.is_file():
                    raise web.HTTPServiceUnavailable()
                return web.Response(body=path.read_bytes(), content_type="audio/wav")
        except TimeoutError:
            raise web.HTTPServiceUnavailable() from None
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()


class Studio:
    def __init__(self, args):
        self.args = args
        self.runtime = Runtime()
        self.state = {"type": "starting"}
        self.clients = []
        self.address = ""
        self.last_percent = -1

    def state_changed(self, event):
        self.state = event
        kind = event["type"]
        if kind == "download":
            percent = event["done"] * 100 // event["total"]
            if percent != self.last_percent:
                action = "Baixando" if event["status"] == "download" else "Verificando"
                print(f"\r{action} modelos · {percent:3d}%   ", end="", flush=True)
                self.last_percent = percent
        elif kind == "loading":
            print("\nCarregando os dois modelos…", flush=True)
        elif kind == "ready":
            print("Pronto. Use Enter no navegador ou aqui. Ctrl+C encerra a demo.", flush=True)
        for send in list(self.clients):
            send(event)

    async def setup(self):
        loop = asyncio.get_running_loop()

        def progress(event):
            loop.call_soon_threadsafe(self.state_changed, event)

        try:
            await loop.run_in_executor(
                self.runtime.pool,
                self.runtime.load,
                self.args.cache,
                self.args.offline,
                progress,
            )
            self.state_changed(
                {
                    "type": "ready",
                    "weights": self.runtime.atlas.overview,
                    "language": self.args.language,
                    "voice": getattr(self.args, "voice", "fonlume"),
                }
            )
        except (
            ValueError,
            RuntimeError,
            OSError,
            ImportError,
            KeyError,
            TypeError,
            MemoryError,
        ) as error:
            print(f"\n{type(error).__name__} · {error}", file=sys.stderr, flush=True)
            self.state_changed(
                {
                    "type": "unavailable",
                    "code": "offline" if self.args.offline else "startup",
                }
            )

    def terminal(self):
        line = sys.stdin.readline()
        if not line:
            asyncio.get_running_loop().remove_reader(sys.stdin)
        elif not line.strip():
            if not self.clients:
                print("Abra http://" + self.address, flush=True)
            elif self.state["type"] == "ready":
                current = self.runtime.owner
                send = current.send if current is not None else self.clients[-1]
                send({"type": "toggle"})

    async def matrix(self, request):
        if self.runtime.atlas is None:
            raise web.HTTPServiceUnavailable()
        try:
            body = self.runtime.atlas.binary(request.match_info["key"])
        except KeyError:
            raise web.HTTPNotFound() from None
        return web.Response(body=body, content_type="application/octet-stream")

    async def socket(self, request):
        if request.headers.get("Origin") != "http://" + self.address:
            raise web.HTTPForbidden()
        socket = web.WebSocketResponse(max_msg_size=128 * 1024, heartbeat=30, compress=False)
        await socket.prepare(request)
        queue = asyncio.Queue(maxsize=512)

        def send(event):
            if not socket.closed:
                if queue.full():
                    asyncio.create_task(socket.close(code=1013))
                else:
                    queue.put_nowait(event)

        async def pump():
            while True:
                await socket.send_json(await queue.get())

        outgoing = asyncio.create_task(pump())
        self.clients.append(send)
        send(self.state)
        take = None
        try:
            async for msg in socket:
                try:
                    if msg.type == WSMsgType.BINARY:
                        if take is None or self.runtime.owner is not take:
                            continue
                        take.append(msg.data)
                        continue
                    if msg.type != WSMsgType.TEXT:
                        break
                    event = json.loads(msg.data)
                    if not isinstance(event, dict):
                        raise TypeError("Expected action")
                    action = event.get("type")
                    if action == "start":
                        if self.state["type"] != "ready" or self.runtime.owner is not None:
                            send({"type": "error", "code": "busy"})
                            continue
                        take = Take(
                            self.runtime,
                            send,
                            event.get("rate"),
                            event.get("language"),
                            event.get("live") is True,
                            event.get("voice", self.state.get("voice", "fonlume")),
                        )
                        self.runtime.owner = take
                        send({"type": "started"})
                    elif action == "finish":
                        if take is not None and self.runtime.owner is take:
                            take.finish()
                    elif action == "cancel":
                        if take is not None:
                            take.cancel()
                        take = None
                        send({"type": "cancelled"})
                    else:
                        raise ValueError("Unknown action")
                except (TypeError, ValueError):
                    if take:
                        take.cancel()
                    take = None
                    send({"type": "error", "code": "format"})
        finally:
            if take:
                take.cancel()
            self.clients.remove(send)
            outgoing.cancel()
            with contextlib.suppress(asyncio.CancelledError, ConnectionError):
                await outgoing
        return socket

    def application(self):
        @web.middleware
        async def local(request, handler):
            if (
                request.host != self.address
                or request.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                raise web.HTTPForbidden()
            response = await handler(request)
            if not response.prepared:
                response.headers.update(
                    {
                        "Cache-Control": "no-store",
                        "Content-Security-Policy": (
                            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                            f"connect-src 'self' ws://{self.address}; media-src 'self' blob:; "
                            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
                        ),
                        "Referrer-Policy": "no-referrer",
                        "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
                        "X-Content-Type-Options": "nosniff",
                    }
                )
            return response

        app = web.Application(middlewares=[local])
        app.router.add_get("/stream", self.socket)
        app.router.add_get("/matrix/{key}", self.matrix)
        app.router.add_get("/example/{language}", sample)
        for name in (
            "index.html",
            "studio.css",
            "studio.js",
            "scope.js",
            "recorder.js",
            "mark.svg",
            "words.js",
        ):
            app.router.add_get(
                "/" if name == "index.html" else "/" + name, partial(static, name)
            )
        return app


async def static(name, _request):
    return web.FileResponse(WEB / name)


async def serve(args):
    studio = Studio(args)
    runner = web.AppRunner(studio.application(), access_log=None, shutdown_timeout=1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", args.port).start()
        port = runner.addresses[0][1]
        studio.address = f"127.0.0.1:{port}"
        url = "http://" + studio.address
        print(f"FonLume 4 · {url}", flush=True)
        loop = asyncio.get_running_loop()
        if sys.stdin.isatty():
            loop.add_reader(sys.stdin, studio.terminal)
        if not args.no_browser:
            loop.run_in_executor(None, webbrowser.open, url)
        await studio.setup()
        await asyncio.Future()
    finally:
        if sys.stdin.isatty():
            asyncio.get_running_loop().remove_reader(sys.stdin)
        studio.runtime.close()
        await runner.cleanup()
