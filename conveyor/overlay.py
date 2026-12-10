"""Annotations drawn on the camera picture."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from .types import FrameResult, ObjectMotion

if TYPE_CHECKING:
    from .pipeline import Pipeline

_WHITE, _INK = (245, 245, 245), (24, 24, 24)
_COLOURS = {ObjectMotion.SLIPPING: (40, 170, 245), ObjectMotion.JAMMED: (60, 60, 230)}
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_overlay(frame: np.ndarray, result: FrameResult, pipeline: Pipeline) -> np.ndarray:
    out = frame.copy()
    geo, x = pipeline.geometry, pipeline.cfg.line_mm
    near, far = geo.belt_points_to_image([[x, 0], [x, geo.width_mm]])
    _stroke(out, np.array([near, far]), _WHITE, closed=False)
    _tag(out, "COUNT LINE", (int(near[0]), int(near[1]) + 26), _WHITE)

    for obj in result.objects:
        colour = _COLOURS.get(obj.motion, _WHITE)
        hull = cv2.convexHull(obj.polygon_px)[:, 0]
        if obj.visible:
            _stroke(out, hull, colour, closed=True)
        speed = "--" if obj.speed_mm_s is None else f"{max(obj.speed_mm_s, 0):.0f}"
        top = hull[np.argmin(hull[:, 1])]
        _tag(out, f"#{obj.id}  {speed} mm/s", (int(top[0]), int(top[1]) - 8), colour)
    return out


def _stroke(out: np.ndarray, pts: np.ndarray, colour: tuple[int, int, int], closed: bool) -> None:
    for c, width in ((_INK, 4), (colour, 2)):
        cv2.polylines(out, [pts], closed, c, width, cv2.LINE_AA)


def _tag(out: np.ndarray, text: str, anchor: tuple[int, int], colour: tuple[int, int, int]) -> None:
    (w, h), _ = cv2.getTextSize(text, _FONT, 0.5, 1)
    x = int(np.clip(anchor[0] - w // 2, 6, out.shape[1] - w - 6))
    y = int(np.clip(anchor[1], h + 8, out.shape[0] - 6))
    cv2.rectangle(out, (x - 5, y - h - 5), (x + w + 5, y + 5), _INK, -1)
    cv2.putText(out, text, (x, y), _FONT, 0.5, colour, 1, cv2.LINE_AA)
