"""Tell touching objects apart.

Three clues, strongest first:

* **Notch.** One box or can always casts a convex outline, so a dent in the
  outline means two objects.
* **Seam.** Flush neighbours leave an edge that runs unbroken across the blob.
  Labels and tape make edges too, but not all the way across.
* **Change of colour** between objects lying side by side across the belt.

A wrong guess in one frame does little harm: the tracker only believes a split
that keeps showing up.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import cached_property

import cv2
import numpy as np

from .geometry import BeltGeometry

_NOTCH_MM = 8.5  # a dent this deep is no accident of the outline
_TALLEST_MM = 90.0  # how far up a visible side face may reach
_SEAM_LEANS = np.arange(-0.3, 0.31, 0.05)  # objects lie at most 17 degrees askew
_SEAM_MEAN = 0.55  # edge strength a seam must average over its length
_SEAM_TOP = 0.6  # share of the blob to judge it on: the rest is the shaded near face, where seams fade
_SEAM_COVER = 0.75  # share of that it must span without a break
_SEAM_HUE = 0.16  # colour difference between side-by-side neighbours

_LOG = np.log(np.arange(256, dtype=np.float32) + 8.0)
_HUE = np.array([[2**-0.5, 0, -(2**-0.5)], [6**-0.5, -2 * 6**-0.5, 6**-0.5]])


class _Edges:
    """Edges in a picture, 0..1. Costly, and most blobs are too small to need them, so worked out on request."""

    def __init__(self, picture: np.ndarray):
        self._picture = picture

    @cached_property
    def _log(self) -> np.ndarray:
        return cv2.LUT(self._picture, _LOG)

    @cached_property
    def hue(self) -> np.ndarray:
        return cv2.transform(self._log, _HUE)

    # Averaging along the seam before taking the size keeps grain from looking like an edge.

    @cached_property
    def end_to_end(self) -> np.ndarray:
        edge = np.abs(cv2.blur(cv2.Scharr(self._log, cv2.CV_32F, 1, 0), (1, 5))).max(axis=2)
        return np.minimum(edge / 1.2, 1)

    @cached_property
    def side_by_side(self) -> np.ndarray:
        edge = np.abs(cv2.blur(cv2.Scharr(self.hue, cv2.CV_32F, 0, 1), (5, 1))).max(axis=2)
        return np.ascontiguousarray(np.minimum(edge / 2.5, 1).T)


class Separator:
    def __init__(self, geometry: BeltGeometry, min_object_mm: float):
        x, y, height = geometry.camera
        self._min_px = min_object_mm * geometry.ppm
        self._notch_px = _NOTCH_MM * geometry.unit * geometry.ppm
        self._camera_px = np.array([x, geometry.width_mm - y]) * geometry.ppm  # column, row in the top-down view
        tallest = _TALLEST_MM * geometry.unit
        self._lean = tallest / max(height - tallest, tallest)

    def split(self, blob: np.ndarray, picture: np.ndarray, corner: tuple[int, int]) -> list[np.ndarray]:
        """Masks of the individual objects in ``blob``. ``corner`` is its top left in the top-down view."""
        return self._split(blob, _Edges(picture), corner)

    def _split(self, blob: np.ndarray, edges: _Edges, corner: tuple[int, int]) -> list[np.ndarray]:
        parts = (
            self._at_notch(blob, corner)
            or self._at_seam(blob, edges, corner)
            or self._at_colour_change(blob, edges, corner)
        )
        if not parts:
            return [blob]
        return [piece for part in parts for piece in self._split(part, edges, corner)]

    def _side_faces(self, blob: np.ndarray, corner: tuple[int, int]) -> tuple[float, float, float]:
        """Widest side face the camera could be seeing upstream, downstream and on the near side.

        The edge between an object's top and its side looks just like a seam, so no seam is accepted there.
        """
        x, y, w, h = cv2.boundingRect(blob)
        column, row = self._camera_px - corner
        gaps = (x - column, column - (x + w), row - (y + h))
        upstream, downstream, near = (max(0.0, float(g)) * self._lean for g in gaps)
        return upstream, downstream, near

    def _at_notch(self, blob: np.ndarray, corner: tuple[int, int]) -> list[np.ndarray] | None:
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 20:
            return None
        hull = np.sort(cv2.convexHull(contour, returnPoints=False), axis=0)[::-1]  # OpenCV insists on order
        defects = cv2.convexityDefects(contour, hull)
        if defects is None:
            return None
        index, depth = defects[:, 0, 2], defects[:, 0, 3] / 256
        deepest = int(np.argmax(depth))
        if depth[deepest] < self._notch_px:
            return None

        pts = contour[:, 0]
        start = pts[index[deepest]]
        along = np.abs(np.arange(len(pts)) - index[deepest])
        far = np.minimum(along, len(pts) - along) > 0.6 * self._min_px
        if not far.any():
            return None
        # Prefer ending the cut in another notch; otherwise take the shortest way across.
        reach = np.hypot(*(pts - start).T).astype(np.float64)
        reach[~far] = np.inf
        nearest = int(np.argmin(reach))
        reward = reach.copy()
        reward[index] -= np.where(depth > 2, 3 * depth, 0)
        end = int(np.argmin(reward))
        if reach[end] > 1.7 * reach[nearest]:
            end = nearest

        cut = blob.copy()
        cv2.line(cut, tuple(map(int, start)), tuple(map(int, pts[end])), 0, 2)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cut, connectivity=4)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.4 * self._min_px**2]
        return self._plausible([(labels == i).astype(np.uint8) for i in big], corner)

    def _at_seam(self, blob: np.ndarray, edges: _Edges, corner: tuple[int, int]) -> list[np.ndarray] | None:
        upstream, downstream, _ = self._side_faces(blob, corner)
        return self._plausible(self._trace(blob, lambda: edges.end_to_end, upstream, downstream), corner)

    def _trace(
        self, blob: np.ndarray, edges: Callable[[], np.ndarray], skip_left: float, skip_right: float
    ) -> list[np.ndarray]:
        """Cut along the strongest straight edge that runs down through the top face."""
        x, y, w, h = cv2.boundingRect(blob)
        first, last = int(1.2 * self._min_px + skip_left), w - int(1.2 * self._min_px + skip_right)
        rows = int(_SEAM_TOP * h)
        if last - first < 4 or rows < 12:
            return []
        inner = blob[y : y + h, x : x + w]
        # Where the neighbours differ in height, the seam runs on along the outline of the taller one.
        strength = edges()[y : y + h, x : x + w] * cv2.dilate(inner, np.ones((5, 5), np.uint8))
        if strength[:rows, first:last].max(axis=1).mean() < _SEAM_MEAN:
            return []  # not even the best column of every row adds up to a seam
        # On a dark or grainy object edges are everywhere, so a seam has to stand out from those.
        strength = np.minimum(strength / max(1.0, 3 * float(np.median(strength[inner > 0]))), 1)

        r = np.arange(0, rows, 2)[:, None]
        columns = np.arange(first, last)[None]
        best, best_lean, best_column = 0.0, 0.0, 0
        for lean in _SEAM_LEANS:
            at = np.rint(columns + lean * r).astype(int)
            score = strength[r, np.clip(at, 0, w - 1)].mean(axis=0)
            score[(at[-1] < first) | (at[-1] >= last)] = 0  # it must not wander off through a corner
            i = int(score.argmax())
            if score[i] > best:
                best, best_lean, best_column = float(score[i]), lean, first + i
        along = strength[r, np.clip(np.rint(best_column + best_lean * r).astype(int), 0, w - 1)]
        if best < _SEAM_MEAN or (along > 0.35).mean() < _SEAM_COVER:
            return []
        border = x + best_column + best_lean * np.arange(h)
        left = blob.copy()
        left[y : y + h] *= np.arange(blob.shape[1])[None] < border[:, None]
        return [left, blob - left]

    def _at_colour_change(self, blob: np.ndarray, edges: _Edges, corner: tuple[int, int]) -> list[np.ndarray] | None:
        near = self._side_faces(blob, corner)[2]
        turned = self._trace(np.ascontiguousarray(blob.T), lambda: edges.side_by_side, 0, near)
        parts = self._plausible([np.ascontiguousarray(p.T) for p in turned], corner)
        if parts is None:
            return None
        # A crate's walls draw lines as well, but both sides of them are the same colour.
        a, b = (np.median(edges.hue[p > 0], axis=0) for p in parts)
        return parts if np.hypot(*(a - b)) > _SEAM_HUE else None

    def _plausible(self, parts: list[np.ndarray], corner: tuple[int, int]) -> list[np.ndarray] | None:
        if len(parts) < 2:
            return None
        boxes = [cv2.boundingRect(p) for p in parts]
        if any(min(w, h) < self._min_px for _, _, w, h in boxes):
            return None
        near_to_far = sorted(zip(boxes, parts), key=lambda bp: -(bp[0][1] + bp[0][3]))
        (x, _, w, h), part = near_to_far[0]
        for (x2, _, w2, _), _ in near_to_far[1:]:
            overlap = min(x + w, x2 + w2) - max(x, x2)
            if overlap > 0.6 * min(w, w2) and h < self._side_faces(part, corner)[2] + 0.7 * self._min_px:
                return None  # not one behind the other: the "near" one is just the front of a single object
        return parts
