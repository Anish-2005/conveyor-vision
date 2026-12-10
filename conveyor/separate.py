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

import cv2
import numpy as np

_TALLEST_MM = 110.0  # how far up a visible side face may reach
_SEAM_STEP = 3  # rows per step when tracing a seam; lets it lean by about 30 degrees
_SEAM_MEAN = 0.60  # edge strength a seam must average over its length
_SEAM_COVER = 0.72  # share of the blob's height it must span; it fades on the shaded near face
_SEAM_HUE = 0.16  # colour difference between side-by-side neighbours

_LOG = np.log(np.arange(256, dtype=np.float32) + 8.0)
_HUE = np.array([[2**-0.5, 0, -(2**-0.5)], [6**-0.5, -2 * 6**-0.5, 6**-0.5]])


class Separator:
    def __init__(self, ppm: float, min_object_mm: float, camera_x_mm: float, camera_height_mm: float):
        self._min_px = min_object_mm * ppm
        self._camera_px = camera_x_mm * ppm
        self._lean = _TALLEST_MM / max(camera_height_mm - _TALLEST_MM, _TALLEST_MM)

    def split(self, blob: np.ndarray, picture: np.ndarray, left_px: int) -> list[np.ndarray]:
        """Masks of the individual objects in ``blob``. ``left_px`` is its first column in the top-down view."""
        log = cv2.LUT(picture, _LOG)
        hue = cv2.transform(log, _HUE)
        # Averaging along the seam before taking the size keeps grain from looking like an edge.
        ends = np.abs(cv2.blur(cv2.Scharr(log, cv2.CV_32F, 1, 0), (1, 5))).max(axis=2) / 1.2
        sides = np.abs(cv2.blur(cv2.Scharr(hue, cv2.CV_32F, 0, 1), (5, 1))).max(axis=2) / 2.5
        return self._split(blob, np.minimum(ends, 1), np.minimum(sides, 1), hue, left_px)

    def _split(
        self, blob: np.ndarray, ends: np.ndarray, sides: np.ndarray, hue: np.ndarray, left_px: int
    ) -> list[np.ndarray]:
        parts = (
            self._at_notch(blob)
            or self._at_seam(blob, ends, self._side_faces(blob, left_px))
            or self._at_colour_change(blob, sides, hue)
        )
        if not parts:
            return [blob]
        return [piece for part in parts for piece in self._split(part, ends, sides, hue, left_px)]

    def _side_faces(self, blob: np.ndarray, left_px: int) -> tuple[float, float]:
        """Widest side face the camera could be seeing at the upstream and downstream end.

        The edge between a box's top and its side looks just like a seam, so no seam is accepted there.
        """
        x, _, w, _ = cv2.boundingRect(blob)
        start, stop = left_px + x, left_px + x + w
        return max(0.0, start - self._camera_px) * self._lean, max(0.0, self._camera_px - stop) * self._lean

    def _at_notch(self, blob: np.ndarray) -> list[np.ndarray] | None:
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
        if depth[deepest] < 0.28 * self._min_px:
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
        return self._plausible([(labels == i).astype(np.uint8) for i in big])

    def _at_seam(
        self, blob: np.ndarray, edges: np.ndarray, side_faces: tuple[float, float] = (0.0, 0.0)
    ) -> list[np.ndarray] | None:
        """Trace the strongest top-to-bottom edge path by dynamic programming, as in seam carving."""
        x, y, w, h = cv2.boundingRect(blob)
        first = int(1.4 * self._min_px + side_faces[0])
        last = w - int(1.4 * self._min_px + side_faces[1])
        rows = h // _SEAM_STEP
        if last - first < 4 or rows < 4:
            return None
        inner = blob[y : y + h, x : x + w]
        solid = cv2.resize(inner.astype(np.float32), (w, rows), interpolation=cv2.INTER_AREA) > 0.5
        strength = cv2.resize(edges[y : y + h, x : x + w] * inner, (w, rows), interpolation=cv2.INTER_AREA)
        strength = np.where(solid, strength, 0.5).astype(np.float32)
        if strength[:, first:last].max(axis=1).mean() < _SEAM_MEAN:
            return None  # not even the best column of every row adds up to a seam

        reach = 2
        total, step = strength.copy(), np.zeros((rows, w), np.int8)
        for r in range(1, rows):
            padded = np.pad(total[r - 1], reach, constant_values=-1e3)
            options = np.stack([padded[k : k + w] for k in range(2 * reach + 1)])
            step[r] = options.argmax(axis=0) - reach
            total[r] += options.max(axis=0)
        path = np.empty(rows, int)
        path[-1] = first + int(np.argmax(total[-1, first:last]))
        for r in range(rows - 1, 0, -1):
            path[r - 1] = path[r] + step[r, path[r]]
        if path.min() < first or path.max() >= last:
            return None

        inside = solid[np.arange(rows), path]
        along = strength[np.arange(rows), path][inside]
        if inside.mean() < 0.6 or along.mean() < _SEAM_MEAN or (along > 0.35).mean() < _SEAM_COVER:
            return None
        border = np.interp(np.arange(h), np.linspace(0, h - 1, rows), path) + x
        left = blob.copy()
        left[y : y + h] *= np.arange(blob.shape[1])[None] < border[:, None]
        return self._plausible([left, blob - left])

    def _at_colour_change(self, blob: np.ndarray, edges: np.ndarray, hue: np.ndarray) -> list[np.ndarray] | None:
        turned = self._at_seam(np.ascontiguousarray(blob.T), np.ascontiguousarray(edges.T))
        if not turned:
            return None
        parts = [np.ascontiguousarray(p.T) for p in turned]
        # A crate's walls draw lines as well, but both sides of them are the same colour.
        a, b = (np.median(hue[p > 0], axis=0) for p in parts)
        return parts if np.hypot(*(a - b)) > _SEAM_HUE else None

    def _plausible(self, parts: list[np.ndarray]) -> list[np.ndarray] | None:
        sizes = [cv2.boundingRect(p)[2:] for p in parts]
        return parts if len(parts) > 1 and all(min(s) >= self._min_px for s in sizes) else None
