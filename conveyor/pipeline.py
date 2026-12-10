"""One frame in, the three numbers out."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .belt import BeltSpeedEstimator
from .config import Config
from .detect import ObjectDetector
from .geometry import BeltGeometry
from .linescan import LineScan
from .monitor import LineMonitor
from .separate import Separator
from .track import Track, Tracker
from .types import FrameResult, ObjectMotion, ObjectState


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._index = 0
        self._count = 0
        self._t0 = self._last_t = 0.0

    def _start(self, frame: np.ndarray, t: float) -> None:
        cfg = self.cfg
        self.geometry = BeltGeometry(cfg.calibration, (frame.shape[1], frame.shape[0]), cfg.px_per_mm)
        size, ppm = self.geometry.size, self.geometry.ppm
        self._belt = BeltSpeedEstimator(ppm, size, cfg.max_speed_mm_s)
        separator = Separator(self.geometry, cfg.min_object_mm)
        self._detector = ObjectDetector(size, ppm, cfg.min_object_mm, cfg.object_contrast, separator)
        self._tracker = Tracker(self.geometry.length_mm, cfg.line_mm, cfg.stop_speed_mm_s)
        self._scan = LineScan(self.geometry.width_mm, cfg.line_mm, ppm)
        self._monitor = LineMonitor(cfg.stop_speed_mm_s)
        self._mask = np.zeros((size[1], size[0]), np.uint8)
        self._known = np.zeros_like(self._mask)
        self._travel = 0.0
        self._t0, self._last_t = t, t - 0.04

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        """``t`` is the capture time in seconds, so dropped frames never distort a speed."""
        clock = time.perf_counter()
        if self._index == 0:
            self._start(frame, t)
        dt = max(t - self._last_t, 1e-3)
        self._last_t = t
        t -= self._t0

        self._bird = bird = self.geometry.to_birdseye(frame)
        bare = cv2.dilate(self._mask, np.ones((15, 15), np.uint8)) == 0
        belt = self._belt.update(cv2.cvtColor(bird, cv2.COLOR_BGR2GRAY), bare, t, self._object_consensus())
        speed = belt.speed_mm_s
        moving = abs(speed) >= self.cfg.stop_speed_mm_s
        self._travel += speed * dt
        self._scan.advance(bird, speed * dt)

        self._mask = self._detector.segment(bird, dt, speed * dt, self._known)
        detections = self._detector.extract(self._mask, bird, self._tracker.settled(speed * dt))
        crossed = self._tracker.update(detections, t, dt, self._travel, speed)
        self._known = self._known_objects()
        self._count += len(crossed)
        for tr in crossed:
            self._scan.mark(tr.id)

        tracks = [tr for tr in self._tracker.tracks if tr.confirmed]
        light = self._detector.light_level
        state, events = self._monitor.update(t, speed, light, tracks, crossed)
        speeds = [tr.speed for tr in tracks if tr.speed is not None]
        result = FrameResult(
            index=self._index,
            t=t,
            count=self._count,
            belt_speed_mm_s=speed if moving else 0.0,
            belt_confidence=belt.confidence,
            belt_state=state,
            belt_travel_mm=self._travel,
            objects=[self._export(tr, t) for tr in tracks],
            throughput_per_min=self._monitor.throughput(t),
            mean_object_speed_mm_s=float(np.mean(speeds)) if speeds else None,
            light_level=light,
            process_ms=(time.perf_counter() - clock) * 1000,
            events=events,
        )
        self._index += 1
        return result

    def reset_count(self) -> None:
        self._count = 0
        if self._index:
            self._monitor.reset()

    def linescan_image(self) -> np.ndarray:
        return self._scan.image()

    def birdseye_image(self) -> np.ndarray:
        out = self._bird.copy()
        for tr in self._tracker.tracks:
            if tr.confirmed:
                colour = (0, 0, 255) if tr.motion is ObjectMotion.JAMMED else (255, 255, 255)
                cv2.polylines(out, [self._outline(tr)], True, colour, 2, cv2.LINE_AA)
        x = round(self.cfg.line_mm * self.geometry.ppm)
        cv2.line(out, (x, 0), (x, out.shape[0]), (255, 255, 255), 1)
        return out

    def _object_consensus(self) -> float | None:
        """What the objects say the belt is doing: used only when no bare belt can be read."""
        speeds = [tr.speed for tr in self._tracker.tracks if tr.confirmed and tr.visible and tr.speed is not None]
        return float(np.median(speeds)) if speeds else None

    def _outline(self, tr: Track) -> np.ndarray:
        """Last seen contour, carried along to where the object is now."""
        shift = round((tr.x - tr.det.x_mm) * self.geometry.ppm)
        return (tr.det.contour + [shift, 0]).astype(np.int32)

    def _known_objects(self) -> np.ndarray:
        """Where tracked objects are, for the detector: 1 if moving, 2 if jammed."""
        mask = np.zeros_like(self._mask)
        for tr in self._tracker.tracks:
            if tr.confirmed or tr.x - tr.born_x > 15:
                value = 2 if tr.motion is ObjectMotion.JAMMED else 1
                cv2.drawContours(mask, [self._outline(tr)], -1, value, cv2.FILLED)
        return cv2.dilate(mask, np.ones((31, 31), np.uint8))  # wide enough to take in their shadows

    def _export(self, tr: Track, t: float) -> ObjectState:
        d = tr.det
        return ObjectState(
            id=tr.id,
            x_mm=tr.x,
            y_mm=tr.y,
            length_mm=d.x_max_mm - d.x_min_mm,
            width_mm=d.y_max_mm - d.y_min_mm,
            speed_mm_s=tr.speed,
            motion=tr.motion,
            counted=tr.counted,
            touching=d.touching or tr.merged,
            age_s=t - tr.born_t,
            polygon_px=self.geometry.bird_points_to_image(self._outline(tr)),
            visible=tr.visible,
        )
