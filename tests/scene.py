"""A tiny synthetic conveyor: a textured belt seen off-angle, with coloured boxes on it.

Deliberately unrelated to ``sim/``, so the tests and the benchmark cannot share a mistake.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from conveyor.config import Calibration, Config
from conveyor.pipeline import Pipeline
from conveyor.types import Event, EventKind, FrameResult

LENGTH, WIDTH, LINE = 1200, 400, 720
SIZE = (960, 540)
VISIBLE = (-700, 1900)  # more belt than the camera can see, mm
EDGE = 15  # belt beyond the calibrated zone on each side, mm

BLUE, ORANGE, GREEN, WHITE = (190, 110, 40), (40, 120, 225), (70, 160, 60), (225, 230, 230)


@dataclass
class Box:
    x: float  # centre when the belt has travelled 0 mm
    y: float = 200
    length: float = 120
    width: float = 120
    colour: tuple[int, int, int] = BLUE
    held_at: float = np.inf  # something blocks it here

    def corners(self, travel: float) -> np.ndarray:
        x = min(self.x + travel, self.held_at)
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        return np.array([x, self.y]) + signs * [self.length / 2, self.width / 2]


def _belt_to_image() -> np.ndarray:
    """A pinhole camera beside the belt, above it and a little upstream."""
    eye, target, focal = np.array([470.0, -760, 1050]), np.array([600.0, 190, 0]), 960.0
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    intrinsics = np.array([[focal, 0, SIZE[0] / 2], [0, focal, SIZE[1] / 2], [0, 0, 1]])
    pose = np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ eye])
    return intrinsics @ pose


H = _belt_to_image()


def project(points: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(1, -1, 2), H)[0]


def config() -> Config:
    zone = project([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]])
    calibration = Calibration(zone.tolist(), LENGTH, WIDTH, list(SIZE))
    return Config(calibration, count_line_mm=LINE, px_per_mm=0.5)  # coarser than usual, for speed


def clock(seconds: float, fps: float = 25) -> np.ndarray:
    return np.arange(round(seconds * fps)) / fps


def render(
    travel: Callable[[float], float],
    times: Iterable[float],
    boxes: Iterable[Box] = (),
    light: Callable[[float], float] = lambda t: 1.0,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t, frame). ``travel(t)`` is how far the belt has moved, in mm."""
    rng = np.random.default_rng(7)
    times = np.asarray(times)
    furthest = max(travel(t) for t in times)
    origin = VISIBLE[0] - furthest - 10  # belt coordinate of the texture's first column
    shape = (WIDTH + 2 * EDGE, int(VISIBLE[1] - origin) + 20)
    fine, coarse = (cv2.GaussianBlur(rng.normal(size=shape), (0, 0), s) for s in (3, 25))
    belt = np.uint8(np.clip(60 + 7 * fine / fine.std() + 5 * coarse / coarse.std(), 0, 255))
    floor = cv2.resize(rng.uniform(95, 135, (9, 16)).astype(np.uint8), SIZE)
    noise = [rng.normal(0, 2, (SIZE[1], SIZE[0], 3)).round().astype(np.int16) for _ in range(6)]

    for i, t in enumerate(times):
        moved = travel(t)
        shift = np.array([[1, 0, origin + moved], [0, 1, -EDGE], [0, 0, 1.0]])
        gray = cv2.warpPerspective(
            belt, H @ shift, SIZE, dst=floor.copy(), borderMode=cv2.BORDER_TRANSPARENT
        )
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for box in boxes:
            outline = np.int32(np.round(project(box.corners(moved)) * 16))
            cv2.fillConvexPoly(frame, outline, box.colour, cv2.LINE_AA, shift=4)
        lit = cv2.convertScaleAbs(frame, alpha=light(t))
        yield float(t), cv2.add(lit, noise[i % len(noise)], dtype=cv2.CV_8U)


def watch(*args, **kwargs) -> list[FrameResult]:
    """Run the pipeline over a rendered scene."""
    pipeline = Pipeline(config())
    return [pipeline.process(frame, t) for t, frame in render(*args, **kwargs)]


def events(results: list[FrameResult], kind: EventKind) -> list[Event]:
    return [e for r in results for e in r.events if e.kind is kind]
