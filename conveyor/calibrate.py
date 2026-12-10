"""Calibration: click four points on the belt that mark a rectangle of known size.

    python -m conveyor calibrate --source cam.mp4 --length-mm 1200 --width-mm 400 \\
        --out configs/mycam.yaml

A live top-down preview with a 100 mm grid shows whether the points are right:
the belt edges should be straight and things on the belt should look undistorted.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .config import Calibration, Config, load_config, save_config
from .sources import open_source

WINDOW = "Conveyor calibration"
CORNERS = (
    "upstream end, near edge",
    "downstream end, near edge",
    "downstream end, far edge",
    "upstream end, far edge",
)
VIEW_SIZE = (960, 540)  # largest camera panel on screen
PREVIEW_HEIGHT = 340
GRAB_RADIUS = 16  # screen pixels
GRID_MM = 100
BIRDSEYE_WIDTH = 720  # pixels along the belt in the measured top-down view
CAMERA_SETTLE_S = 1.0  # let a live camera's exposure settle before using a frame

INK, ACCENT, WARNING = (235, 235, 235), (80, 200, 255), (90, 90, 255)
PANEL = (32, 30, 28)


def check_quad(points: np.ndarray) -> str | None:
    """Why these four points cannot be a belt rectangle, or None if they can."""
    p = np.asarray(points, float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        return "need exactly four x,y points"
    edges = np.roll(p, -1, axis=0) - p
    if np.linalg.norm(edges, axis=1).min() < 10:
        return "two of the points are almost on top of each other"
    following = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    left, right = (turns > 0).sum(), (turns < 0).sum()
    if left == right == 2:
        return "the outline crosses itself: the points are out of order"
    sharpness = np.abs(turns) / (
        np.linalg.norm(edges, axis=1) * np.linalg.norm(following, axis=1)
    )
    if max(left, right) < 4 or sharpness.min() < 0.02:
        return "three of the points are in a line, or one is inside the others"
    return None


def grab_frame(spec: str) -> np.ndarray:
    with open_source(spec, realtime=False) as source:
        for _, t, frame in source:
            if not source.is_live or t >= CAMERA_SETTLE_S:
                return frame
    raise OSError(f"no frames in {spec}")


def rectify(
    frame: np.ndarray, points: np.ndarray, length_mm: float, width_mm: float, size: tuple[int, int]
) -> np.ndarray:
    """Top-down view of the zone: travel to the right, near edge at the bottom."""
    w, h = size
    target = np.float32([[0, h], [w, h], [w, 0], [0, 0]])
    view = cv2.warpPerspective(
        frame, cv2.getPerspectiveTransform(np.float32(points), target), size
    )
    grid = view.copy()
    for x in np.arange(0, length_mm, GRID_MM):
        u = round(x / length_mm * w)
        cv2.line(grid, (u, 0), (u, h), INK, 1)
    for y in np.arange(0, width_mm, GRID_MM):
        v = round(h - y / width_mm * h)
        cv2.line(grid, (0, v), (w, v), INK, 1)
    return cv2.addWeighted(grid, 0.45, view, 0.55, 0)


class Picker:
    """The interactive window: click, drag, undo, save."""

    def __init__(self, frame: np.ndarray, length_mm: float, width_mm: float, line_mm: float):
        self.frame = frame
        self.length_mm, self.width_mm, self.line_mm = length_mm, width_mm, line_mm
        h, w = frame.shape[:2]
        self.scale = min(VIEW_SIZE[0] / w, VIEW_SIZE[1] / h)
        self.view = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        self.points: list[np.ndarray] = []  # full-resolution pixels
        self.dragged: int | None = None

    @property
    def problem(self) -> str | None:
        return check_quad(np.array(self.points)) if len(self.points) == 4 else None

    def on_mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        vh, vw = self.view.shape[:2]
        at = np.array([min(max(x, 0), vw - 1), min(max(y, 0), vh - 1)]) / self.scale
        if event == cv2.EVENT_LBUTTONDOWN and y < vh:
            gaps = [np.linalg.norm(p - at) * self.scale for p in self.points]
            if gaps and min(gaps) < GRAB_RADIUS:
                self.dragged = int(np.argmin(gaps))
            elif len(self.points) < 4:
                self.points.append(at)
                self.dragged = len(self.points) - 1
        elif event == cv2.EVENT_MOUSEMOVE and self.dragged is not None:
            self.points[self.dragged] = at
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragged = None

    def draw(self) -> np.ndarray:
        view = self.view.copy()
        shown = [tuple(int(v) for v in np.round(p * self.scale)) for p in self.points]
        if len(shown) > 1:
            colour = WARNING if self.problem else ACCENT
            cv2.polylines(view, [np.array(shown)], len(shown) == 4, colour, 2, cv2.LINE_AA)
        for number, centre in enumerate(shown, start=1):
            cv2.circle(view, centre, 6, ACCENT, 2, cv2.LINE_AA)
            _text(view, str(number), (centre[0] + 9, centre[1] - 9))

        panel = np.full((PREVIEW_HEIGHT, view.shape[1], 3), PANEL, np.uint8)
        if len(self.points) < 4:
            n = len(self.points)
            _text(panel, f"Click point {n + 1} of 4: {CORNERS[n]}", (16, 32))
            _text(panel, "U undo   Esc cancel", (16, 60), 0.5)
        elif self.problem:
            _text(panel, f"Not a usable rectangle: {self.problem}", (16, 32), colour=WARNING)
            _text(panel, "Drag a point to fix it, or U to undo", (16, 60), 0.5)
        else:
            _text(panel, "Travel: left to right. Grid: 100 mm. Drag points to adjust.", (16, 28), 0.5)
            _text(panel, "Enter save   U undo   Esc cancel", (view.shape[1] - 290, 28), 0.5)
            self._draw_preview(panel)
        return np.vstack([view, panel])

    def _draw_preview(self, panel: np.ndarray) -> None:
        room_w, room_h = panel.shape[1] - 32, panel.shape[0] - 56
        scale = min(room_w / self.length_mm, room_h / self.width_mm)
        w, h = round(self.length_mm * scale), round(self.width_mm * scale)
        preview = rectify(self.frame, np.array(self.points), self.length_mm, self.width_mm, (w, h))
        u = round(self.line_mm * scale)
        cv2.line(preview, (u, 0), (u, h), ACCENT, 2)
        _text(preview, "count line", (u + 6, 18), 0.45, ACCENT)
        panel[40 : 40 + h, 16 : 16 + w] = preview

    def run(self) -> np.ndarray | None:
        """The four chosen points, or None if the user cancelled."""
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        try:
            while True:
                cv2.imshow(WINDOW, self.draw())
                key = cv2.waitKey(20) & 0xFF
                if key in (10, 13) and len(self.points) == 4 and not self.problem:
                    return np.array(self.points)
                if key in (ord("u"), ord("U")) and self.points:
                    self.points.pop()
                    self.dragged = None
                if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return None
        finally:
            cv2.destroyAllWindows()


def _text(
    image: np.ndarray,
    text: str,
    at: tuple[int, int],
    size: float = 0.6,
    colour: tuple[int, int, int] = INK,
) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def parse_points(text: str) -> np.ndarray:
    try:
        points = np.array([[float(v) for v in pair.split(",")] for pair in text.split()])
    except ValueError:
        raise argparse.ArgumentTypeError('expected "x,y x,y x,y x,y"') from None
    if problem := check_quad(points):
        raise argparse.ArgumentTypeError(problem)
    return points


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="conveyor calibrate", description="Calibrate a camera from four points on the belt."
    )
    parser.add_argument("--source", required=True, help="video file, webcam index or stream URL")
    parser.add_argument("--length-mm", type=float, required=True, help="along the direction of travel")
    parser.add_argument("--width-mm", type=float, required=True, help="across the belt")
    parser.add_argument("--out", type=Path, required=True, help="YAML file to write")
    parser.add_argument("--count-line-mm", type=float, help="default: 60%% of the length")
    order = "; ".join(f"{i}) {name}" for i, name in enumerate(CORNERS, start=1))
    parser.add_argument(
        "--points", type=parse_points, help=f'"x,y x,y x,y x,y" to skip the window: {order}'
    )
    args = parser.parse_args(argv)
    if args.length_mm <= 0 or args.width_mm <= 0:
        parser.error("--length-mm and --width-mm must be positive")
    if args.count_line_mm is not None and not 0 < args.count_line_mm < args.length_mm:
        parser.error("--count-line-mm must lie inside the zone")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        frame = grab_frame(args.source)
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    points = args.points
    if points is None:
        line_mm = args.count_line_mm or 0.6 * args.length_mm
        points = Picker(frame, args.length_mm, args.width_mm, line_mm).run()
        if points is None:
            print("cancelled, nothing saved")
            return 1

    height, width = frame.shape[:2]
    calibration = Calibration(
        image_points=[[round(float(u), 1), round(float(v), 1)] for u, v in points],
        length_mm=args.length_mm,
        width_mm=args.width_mm,
        image_size=[width, height],
    )
    if args.out.exists():  # recalibrating keeps the other settings
        config = load_config(args.out)
        config.calibration = calibration
    else:
        # About the same detail whatever the size of the set-up, from a table top to a factory.
        detail = float(np.clip(BIRDSEYE_WIDTH / args.length_mm, 0.3, 3.0))
        config = Config(calibration, px_per_mm=round(detail, 3))
    config.source = args.source
    config.count_line_mm = args.count_line_mm
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_config(config, args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
