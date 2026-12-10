"""Record the live dashboard to an H.264 video, in real time, with headless Edge.

python tools/record_dashboard.py --config configs/demo.yaml --source samples/demo.mp4 --out docs/demo.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import multiprocessing as mp
import socket
import subprocess
import sys
import tempfile
import threading
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager, suppress
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path
from typing import Any

import aiohttp
import imageio_ffmpeg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
WIDTH, HEIGHT, FPS = 1920, 1080, 25
JPEG_QUALITY = 85


def run_server(config: str, source: str, port: int, go: MpEvent) -> None:
    """Child process: serve the dashboard, but hold the source until the page is ready."""
    import uvicorn

    from conveyor.config import load_config
    from conveyor.runner import Runner
    from conveyor.server import create_app

    runner = Runner(load_config(config), source)

    def start_when_ready() -> None:
        go.wait()
        runner.start()

    threading.Thread(target=start_when_ready, daemon=True).start()
    uvicorn.run(create_app(runner), port=port, log_level="warning")


class FrameClock:
    """Turns irregular screenshots into constant-rate frames without changing their timing.

    Raw JPEGs go to disk during the recording, so that encoding does not compete with the dashboard.
    """

    def __init__(self, path: Path) -> None:
        self.captured = self.written = 0
        self.duration = 0.0
        self._start: float | None = None
        self._last = b""
        self._path = path
        self._file = path.open("wb")

    def add(self, timestamp: float, jpeg: bytes) -> None:
        if self._start is None:
            self._start = timestamp
        self.captured += 1
        self.duration = timestamp - self._start
        # Repeat the previous picture up to the moment this one appeared.
        while self._last and self.written < self.duration * FPS:
            self._emit()
        self._last = jpeg

    def encode(self, out: Path) -> None:
        self._emit()
        self._file.close()
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "mjpeg", "-framerate", str(FPS), "-i", str(self._path),
                "-vf", "scale=in_color_matrix=bt601:out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-movflags", "+faststart",
                str(out),
            ],
            check=True,
        )  # fmt: skip

    def _emit(self) -> None:
        self._file.write(self._last)
        self.written += 1


class DevTools:
    """Minimal Chrome DevTools Protocol client."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._ws = ws
        self._next_id = 0
        self._replies: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self.on_event: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None

    async def pump(self) -> None:
        async for message in self._ws:
            data = message.json()
            if reply := self._replies.pop(data.get("id"), None):
                reply.set_result(data.get("result", {}))
            elif self.on_event and "method" in data:
                await self.on_event(data["method"], data["params"])

    async def post(self, method: str, **params: Any) -> int:
        self._next_id += 1
        await self._ws.send_json({"id": self._next_id, "method": method, "params": params})
        return self._next_id

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        reply = asyncio.get_running_loop().create_future()
        self._replies[self._next_id + 1] = reply
        await self.post(method, **params)
        return await asyncio.wait_for(reply, 20)

    async def wait_until(self, condition: str) -> None:
        for _ in range(400):
            result = await self.call("Runtime.evaluate", expression=condition)
            if result.get("result", {}).get("value") is True:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError(f"page never reached: {condition}")


async def get_json(http: aiohttp.ClientSession, url: str) -> Any:
    """GET with retries, for servers that are still starting."""
    for _ in range(150):
        try:
            async with http.get(url) as response:
                return await response.json(content_type=None)
        except aiohttp.ClientConnectionError:
            await asyncio.sleep(0.1)
    raise TimeoutError(url)


async def devtools_port(profile: Path) -> int:
    marker = profile / "DevToolsActivePort"
    for _ in range(150):
        if marker.exists() and (text := marker.read_text()):
            return int(text.splitlines()[0])
        await asyncio.sleep(0.1)
    raise TimeoutError("Edge did not start")


async def record(page_url: str, profile: Path, frames: FrameClock, go: MpEvent, hold_s: float) -> None:
    async with aiohttp.ClientSession() as http:
        await get_json(http, f"{page_url}/health")
        targets = await get_json(http, f"http://127.0.0.1:{await devtools_port(profile)}/json")
        target = next(t for t in targets if t["type"] == "page")
        async with http.ws_connect(target["webSocketDebuggerUrl"], max_msg_size=0) as ws:
            page = DevTools(ws)

            async def on_event(method: str, params: dict[str, Any]) -> None:
                if method == "Page.screencastFrame":
                    await page.post("Page.screencastFrameAck", sessionId=params["sessionId"])
                    frames.add(params["metadata"]["timestamp"], base64.b64decode(params["data"]))

            page.on_event = on_event
            pump = asyncio.create_task(page.pump())
            await page.call("Page.enable")
            await page.call(
                "Emulation.setDeviceMetricsOverride",
                width=WIDTH, height=HEIGHT, deviceScaleFactor=1, mobile=False,
            )  # fmt: skip
            await page.call("Page.navigate", url=page_url)
            await page.wait_until("document.body.dataset.signal === 'waiting'")
            go.set()
            await page.wait_until("document.body.dataset.signal === 'ok'")
            await page.call(
                "Page.startScreencast",
                format="jpeg", quality=JPEG_QUALITY, maxWidth=WIDTH, maxHeight=HEIGHT,
            )  # fmt: skip
            while (await get_json(http, f"{page_url}/health"))["status"] == "running":
                await asyncio.sleep(0.25)
            await asyncio.sleep(hold_s)
            await page.call("Page.stopScreencast")
            health = await get_json(http, f"{page_url}/health")
            pump.cancel()
    if health["error"]:
        raise RuntimeError(health["error"])


@contextmanager
def dashboard(config: str, source: str) -> Iterator[tuple[str, MpEvent]]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    go = mp.Event()
    server = mp.Process(target=run_server, args=(config, source, port, go), daemon=True)
    server.start()
    try:
        yield f"http://127.0.0.1:{port}", go
    finally:
        server.terminate()
        server.join()


@contextmanager
def headless_edge(profile: Path) -> Iterator[None]:
    edge = subprocess.Popen(
        [
            EDGE, "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
            f"--window-size={WIDTH},{HEIGHT}", "--force-device-scale-factor=1", "--hide-scrollbars",
            "--no-first-run", "--disable-extensions", "--disable-sync",
            "--edge-skip-compat-layer-relaunch",  # else Edge restarts under another PID and outlives us
            "about:blank",
        ],
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        yield
    finally:
        kill_tree = ["taskkill", "/F", "/T", "/PID", str(edge.pid)]
        subprocess.run(kill_tree, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with suppress(subprocess.TimeoutExpired):
            edge.wait(5)  # on a loaded machine Edge can take minutes to finish exiting


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hold", type=float, default=2.0, help="seconds to keep recording at the end")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="dashboard-", ignore_cleanup_errors=True) as tmp:
        profile = Path(tmp) / "edge"
        frames = FrameClock(Path(tmp) / "frames.mjpeg")
        with dashboard(args.config, args.source) as (url, go), headless_edge(profile):
            asyncio.run(record(url, profile, frames, go, args.hold))
        frames.encode(args.out)
    rate = frames.captured / frames.duration
    print(f"{args.out}: {frames.written / FPS:.1f} s, captured {rate:.1f} fps, written at {FPS} fps")


if __name__ == "__main__":
    main()
