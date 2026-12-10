"""Runs the vision pipeline on a worker thread and publishes the latest results."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import cv2
import numpy as np

from .config import Config
from .types import BeltState, Event, EventKind, FrameResult

log = logging.getLogger(__name__)

JPEG_QUALITY = 85
BIRDSEYE_HZ = 5.0
LINESCAN_HZ = 10.0
HISTORY_FRAMES = 2000  # over 60 s of belt speed at 30 fps
LOG_EVENTS = 200
MAX_COUNTED = 100_000  # rows kept for CSV export


class Runner:
    """Source -> pipeline -> overlay -> latest JPEGs and numbers, ready for any number of viewers."""

    def __init__(self, cfg: Config, source_spec: str, loop: bool = False) -> None:
        self.cfg = cfg
        self.source_spec = source_spec
        self.loop = loop
        self.status = "waiting"  # waiting | running | ended | error
        self.error: str | None = None
        self.linescan_jpeg = b""
        self.birdseye_jpeg = b""
        self.counted: deque[dict[str, Any]] = deque(maxlen=MAX_COUNTED)

        self._frame_jpeg = b""
        self._frame_seq = 0
        self._latest: dict[str, Any] = {}
        self._source_info: dict[str, Any] = {}
        self._history: deque[tuple[float, float, bool]] = deque(maxlen=HISTORY_FRAMES)
        self._events: deque[dict[str, Any]] = deque(maxlen=LOG_EVENTS)
        self._event_seq = 0
        self._published: deque[float] = deque(maxlen=50)  # perf_counter stamps, for fps
        self._latency_ms: deque[float] = deque(maxlen=250)

        self._new_frame = threading.Condition()  # guards everything above
        self._stop = threading.Event()
        self._reset = threading.Event()
        self._source: Any = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="vision", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        if self._source is not None:
            self._source.close()  # unblocks a wait for the next camera frame
        if self._thread is not None:
            self._thread.join(timeout)
        with self._new_frame:
            self._new_frame.notify_all()

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    def reset_count(self) -> None:
        self._reset.set()

    def wait_frame(self, after_seq: int, timeout: float = 1.0) -> tuple[int, bytes]:
        """Block until a frame newer than ``after_seq`` exists, or the timeout passes."""
        with self._new_frame:
            self._new_frame.wait_for(lambda: self._frame_seq > after_seq or self.stopping, timeout)
            return self._frame_seq, self._frame_jpeg

    def snapshot(self, after_event: int | None = None) -> dict[str, Any]:
        """Everything the dashboard shows.

        With ``after_event``, only newer events; without it, also the recent past (first message).
        """
        with self._new_frame:
            return {
                **self._latest,
                **self.health(),
                "line": self.cfg.name,
                "source": self._source_info,
                "event_seq": self._event_seq,
                "events": [e for e in self._events if e["seq"] > (after_event or 0)],
                "history": list(self._history)[::2] if after_event is None else [],
            }

    def health(self) -> dict[str, Any]:
        with self._new_frame:
            return {
                "status": self.status,
                "error": self.error,
                "fps": self._fps(),
                "latency_ms": self._latency(),
                "frame_age_s": self._frame_age(),
            }

    def _run(self) -> None:
        # Imported here so the dashboard can be loaded without the vision stack.
        from .overlay import draw_overlay
        from .pipeline import Pipeline
        from .realtime import keep_pace
        from .sources import open_source

        keep_pace()
        encoder = ThreadPoolExecutor(1, "encoder")
        try:
            pipeline = Pipeline(self.cfg)
            self._source = source = open_source(self.source_spec, realtime=True, loop=self.loop)
            self._source_info = {
                "spec": self.source_spec,
                "size": list(source.size),
                "fps": round(source.fps, 2),
                "live": source.is_live,
            }
            self.status = "running"
            birdseye_due = linescan_due = 0.0
            encoding: Future[None] | None = None
            for _, t, frame in source:
                if self.stopping:
                    break
                started = time.perf_counter()
                if self._reset.is_set():
                    self._reset.clear()
                    pipeline.reset_count()
                    self.counted.clear()
                result = pipeline.process(frame, t)
                picture = draw_overlay(frame, result, pipeline)
                if started >= linescan_due:
                    linescan_due = started + 1 / LINESCAN_HZ
                    self.linescan_jpeg = _encode(pipeline.linescan_image())
                if started >= birdseye_due:
                    birdseye_due = started + 1 / BIRDSEYE_HZ
                    self.birdseye_jpeg = _encode(pipeline.birdseye_image())
                if encoding is not None:
                    encoding.result()
                encoding = encoder.submit(self._publish, result, picture, started)
            if encoding is not None:
                encoding.result()
            self.status = "ended"
        except Exception as exc:
            log.exception("Vision thread stopped")
            self.status, self.error = "error", str(exc)
        finally:
            encoder.shutdown()
            if self._source is not None:
                self._source.close()

    def _publish(self, result: FrameResult, picture: np.ndarray, started: float) -> None:
        """Runs on its own thread, so that compressing one picture overlaps with analysing the next."""
        jpeg = _encode(picture)
        latest = result.to_dict()
        now = time.perf_counter()
        with self._new_frame:
            self._latest = latest
            self._frame_jpeg = jpeg
            self._frame_seq += 1
            self._published.append(now)
            self._latency_ms.append((now - started) * 1000)
            if result.belt_state is not BeltState.STARTING_UP:
                stopped = result.belt_state is BeltState.STOPPED
                self._history.append((latest["t"], latest["belt_speed_mm_s"], stopped))
            for event in result.events:
                self._log_event(event, result)
            self._new_frame.notify_all()

    def _log_event(self, event: Event, result: FrameResult) -> None:
        self._event_seq += 1
        entry = {**event.to_dict(), "seq": self._event_seq, "wall": time.time()}
        if event.kind is EventKind.COUNT:
            obj = next((o.to_dict() for o in result.objects if o.id == event.object_id), {})
            entry |= {k: obj.get(k) for k in ("speed_mm_s", "length_mm", "width_mm")}
            self.counted.append(entry)
        self._events.append(entry)

    def _fps(self) -> float:
        if len(self._published) < 2 or self._frame_age() > 2.0:
            return 0.0
        return round((len(self._published) - 1) / (self._published[-1] - self._published[0]), 1)

    def _latency(self) -> dict[str, float]:
        if not self._latency_ms:
            return {"p50": 0.0, "p95": 0.0}
        p50, p95 = np.percentile(self._latency_ms, (50, 95))
        return {"p50": round(float(p50), 1), "p95": round(float(p95), 1)}

    def _frame_age(self) -> float:
        return round(time.perf_counter() - self._published[-1], 2) if self._published else 0.0


def _encode(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()
