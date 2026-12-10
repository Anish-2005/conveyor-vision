"""Web dashboard: one page, an MJPEG video stream and a JSON event stream."""
from __future__ import annotations

import asyncio
import csv
import io
import json
from collections.abc import AsyncIterator, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import Config
from .runner import Runner

WEB_DIR = Path(__file__).parent / "web"
STREAM_HZ = 12
NO_STORE = {"Cache-Control": "no-store"}


def create_app(runner: Runner) -> FastAPI:
    app = FastAPI(title="Conveyor monitor", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers=NO_STORE)

    @app.get("/video")
    def video() -> StreamingResponse:
        return StreamingResponse(
            _mjpeg(runner), media_type="multipart/x-mixed-replace; boundary=frame", headers=NO_STORE
        )

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        return StreamingResponse(_sse(runner), media_type="text/event-stream", headers=NO_STORE)

    @app.get("/linescan.jpg")
    def linescan() -> Response:
        return _jpeg(runner.linescan_jpeg)

    @app.get("/birdseye.jpg")
    def birdseye() -> Response:
        return _jpeg(runner.birdseye_jpeg)

    @app.post("/reset", status_code=204)
    def reset() -> None:
        runner.reset_count()

    @app.get("/export.csv")
    def export() -> Response:
        name = f"count-{datetime.now():%Y%m%d-%H%M%S}.csv"
        return Response(
            _csv(runner),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return runner.health()

    return app


def serve(
    cfg: Config, source: str, host: str = "127.0.0.1", port: int = 8000, loop: bool = False
) -> None:
    runner = Runner(cfg, source, loop=loop)
    runner.start()
    try:
        # Viewers hold their streams open, so don't wait for them on Ctrl+C.
        uvicorn.run(
            create_app(runner), host=host, port=port, log_level="warning", timeout_graceful_shutdown=1
        )
    finally:
        runner.stop()


def _mjpeg(runner: Runner) -> Iterator[bytes]:
    # The boundary trails each frame: browsers show a frame only once they see the next boundary.
    yield b"--frame\r\n"
    seq = 0
    while not runner.stopping:
        seq, jpeg = runner.wait_frame(seq)
        if jpeg:  # on a timeout this repeats the last frame, which browsers otherwise hold back
            yield b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n--frame\r\n"


async def _sse(runner: Runner) -> AsyncIterator[str]:
    seen = None
    while not runner.stopping:
        data = runner.snapshot(after_event=seen)
        seen = data["event_seq"]
        yield f"data: {json.dumps(data)}\n\n"
        await asyncio.sleep(1 / STREAM_HZ)


def _jpeg(data: bytes) -> Response:
    if not data:
        return Response(status_code=204)
    return Response(data, media_type="image/jpeg", headers=NO_STORE)


def _csv(runner: Runner) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["object_id", "counted_at", "stream_s", "speed_mm_s", "length_mm", "width_mm"])
    for row in list(runner.counted):
        counted_at = datetime.fromtimestamp(row["wall"]).isoformat(timespec="milliseconds")
        writer.writerow(
            [row["object_id"], counted_at, row["t"], row["speed_mm_s"], row["length_mm"], row["width_mm"]]
        )
    return out.getvalue()
