"""Video sources: files, webcams and network cameras behind one iterator.

A source yields ``(index, t, frame)`` where ``t`` is the capture time in seconds
since the stream began. Speeds are computed from ``t``, so it has to be real
time rather than a frame count: live feeds drop and delay frames.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

Frame = tuple[int, float, np.ndarray]

DEFAULT_FPS = 25.0
MAX_CATCH_UP_S = 0.25  # paced files: lag beyond this is accepted, not raced through
BACKOFF_S = (0.5, 10.0)  # first and longest wait between reconnects

# RTSP over UDP smears frames on packet loss; TCP does not. The user can override.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")


class Source:
    """Iterable of frames. ``close()`` may be called from any thread."""

    fps: float
    size: tuple[int, int]  # (width, height)
    is_live: bool

    def __iter__(self) -> Iterator[Frame]:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Source:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class FileSource(Source):
    """A recording: every frame, in order, optionally paced to the wall clock."""

    is_live = False

    def __init__(self, path: str | Path, realtime: bool = True, loop: bool = False) -> None:
        self._path = str(path)
        self._realtime = realtime
        self._loop = loop
        self._lock = threading.Lock()  # close() must not release a capture mid-read
        self._cap = self._open()
        self.fps, self.size = _properties(self._cap)

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self._path)
        if not cap.isOpened():
            raise OSError(f"cannot decode video file: {self._path}")
        return cap

    def _read(self) -> tuple[float, np.ndarray] | None:
        """The next frame and its own timestamp: phones do not space their frames evenly."""
        with self._lock:
            if self._cap is None:
                return None
            ok, frame = self._cap.read()
            if not ok and self._loop:  # reopening is exact; seeking to 0 is not
                self._cap.release()
                self._cap = self._open()
                ok, frame = self._cap.read()
            return (self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, frame) if ok else None

    def __iter__(self) -> Iterator[Frame]:
        start = time.perf_counter()
        index = 0
        t = previous = -1 / self.fps
        while (read := self._read()) is not None:
            stamp, frame = read
            step = stamp - previous
            # A missing stamp, or the jump back to the start of a loop, counts as one ordinary frame.
            t += step if 0 < step < 10 else 1 / self.fps
            t, previous = max(t, 0.0), stamp
            if self._realtime:
                wait = start + t - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -MAX_CATCH_UP_S:
                    start -= wait
            yield index, t, frame
            index += 1

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


class LiveSource(Source):
    """A camera. A reader thread keeps only the newest frame, so a slow consumer
    skips frames instead of falling behind, and a dropped link is re-opened."""

    is_live = True

    def __init__(self, target: int | str) -> None:
        self._target = target
        self._name = re.sub(r"//[^/@]*@", "//", str(target))  # never log credentials
        self._stop = threading.Event()
        self._fresh = threading.Condition()
        self._latest: Frame | None = None
        cap = self._open()
        if not cap.isOpened():
            cap.release()
            raise ConnectionError(f"cannot open camera: {self._name}")
        self.fps, self.size = _properties(cap)
        self._start = time.perf_counter()  # monotonic() ticks only every 16 ms on Windows
        self._thread = threading.Thread(target=self._run, args=(cap,), name="camera", daemon=True)
        self._thread.start()

    def _open(self) -> cv2.VideoCapture:
        if isinstance(self._target, int) and os.name == "nt":
            return cv2.VideoCapture(self._target, cv2.CAP_DSHOW)  # MSMF takes ~10 s to open
        return cv2.VideoCapture(self._target)

    def _run(self, cap: cv2.VideoCapture) -> None:
        index = 0
        backoff = BACKOFF_S[0]
        while not self._stop.is_set():
            grabbed = cap.grab()
            t = time.perf_counter() - self._start  # stamp before the slow decode
            ok, frame = cap.retrieve() if grabbed else (False, None)
            if ok:
                backoff = BACKOFF_S[0]
                with self._fresh:
                    self._latest = (index, t, frame)
                    self._fresh.notify_all()
                index += 1
                continue
            cap.release()
            log.warning("camera %s lost, retrying in %.1f s", self._name, backoff)
            self._stop.wait(backoff)
            backoff = min(2 * backoff, BACKOFF_S[1])
            if not self._stop.is_set():
                cap = self._open()
        cap.release()

    def __iter__(self) -> Iterator[Frame]:
        while True:
            with self._fresh:
                self._fresh.wait_for(lambda: self._latest is not None or self._stop.is_set())
                if self._stop.is_set():
                    return
                item, self._latest = self._latest, None
            yield item

    def close(self) -> None:
        self._stop.set()
        with self._fresh:
            self._fresh.notify_all()
        self._thread.join(timeout=2.0)


def _properties(cap: cv2.VideoCapture) -> tuple[float, tuple[int, int]]:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1.0 <= fps <= 240.0:  # cameras often report 0 or a 90 kHz clock
        fps = DEFAULT_FPS
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return fps, size


def open_source(spec: str, realtime: bool = True, loop: bool = False) -> Source:
    """Open a file path, a webcam index ("0") or an rtsp:// / http:// URL."""
    if spec.isdigit():
        return LiveSource(int(spec))
    if spec.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return LiveSource(spec)
    if not Path(spec).is_file():
        raise FileNotFoundError(f"no such video file: {spec}")
    return FileSource(spec, realtime=realtime, loop=loop)
