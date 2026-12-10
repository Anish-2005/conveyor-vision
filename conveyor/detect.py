"""Find objects on the belt.

The belt is its own reference: a pixel is an object if it does not look like
bare belt *after* the current lighting has been divided out. Working in log
intensity turns a change of light into a simple offset that can be measured on
the visible belt and subtracted, so dimming or a sunbeam is not an object.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_LOG = np.log(np.arange(256, dtype=np.float32) + 8.0)
_BRIGHTER, _DARKER, _COLOUR = 0.26, 0.42, 0.15  # log-contrast that marks an object
_LOW_RES = 4
_SEAM_MEAN = 0.62  # edge strength a seam must average over its whole length
_SEAM_STEP = 3  # rows per step when tracing a seam; allows a lean of about 30 degrees
# Splits a log-colour difference into brightness (first row) and hue (the other two).
_OPPONENT = np.array([[1 / 3, 1 / 3, 1 / 3], [2**-0.5, 0, -(2**-0.5)], [6**-0.5, -2 * 6**-0.5, 6**-0.5]])


@dataclass(slots=True)
class Detection:
    """One object's outline in bird's-eye pixels, with its extent in millimetres."""

    contour: np.ndarray  # (N, 2) int
    x_mm: float  # ground-contact point: the only part of the silhouette free of parallax
    y_mm: float
    x_min_mm: float
    x_max_mm: float
    y_min_mm: float
    y_max_mm: float
    clipped: bool  # cut by the start or end of the zone
    touching: bool


class ObjectDetector:
    def __init__(self, size: tuple[int, int], ppm: float, min_object_mm: float, contrast: float):
        self.ppm = ppm
        self.min_px = min_object_mm * ppm
        self.light_level = 1.0
        self._contrast = contrast
        self._belt: np.ndarray | None = None  # log appearance of bare belt, per pixel
        self._mask = np.zeros((size[1], size[0]), np.uint8)
        self._start_level: float | None = None

    def segment(self, bird: np.ndarray, dt: float, moving: bool, riding: np.ndarray) -> np.ndarray:
        """Return the object mask. ``riding`` marks known objects, which never become background."""
        log = cv2.LUT(cv2.GaussianBlur(bird, (5, 5), 0), _LOG)
        if self._belt is None:
            # A row of belt looks the same all along the line, so its median is a fair first guess.
            rows = np.median(log, axis=1, keepdims=True).astype(np.float32)
            self._belt = np.repeat(rows, log.shape[1], axis=1)

        diff = log - self._belt
        bare = cv2.dilate(self._mask, np.ones((17, 17), np.uint8)) == 0
        offset = self._global_light(diff, bare, log)
        diff -= offset
        diff -= self._local_light(diff, bare)

        light, hue_a, hue_b = cv2.split(cv2.transform(diff, _OPPONENT))
        hue = cv2.magnitude(hue_a, hue_b)
        # A grubby or badly lit belt is noisier, so it takes more to stand out from it.
        sample = bare[::4, ::4]
        spread = 1.48 * float(np.median(np.abs(light[::4, ::4][sample]))) if sample.any() else 0.0
        low, high = max(_DARKER, 3.5 * spread), max(_BRIGHTER, 3.5 * spread)

        def outside(k: float) -> np.ndarray:
            k *= self._contrast
            return (cv2.inRange(light, -low * k, high * k) & cv2.inRange(hue, 0, _COLOUR * k)) == 0

        self._mask = self._clean(outside(1.0).astype(np.uint8), core=outside(1.4))

        self._learn(log, offset, dt, moving, riding)
        return self._mask

    def extract(self, mask: np.ndarray, bird: np.ndarray) -> list[Detection]:
        """Turn the mask into one detection per object, separating those that touch."""
        detections: list[Detection] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            blob = np.zeros((h, w), np.uint8)
            cv2.drawContours(blob, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
            pieces = self._split(blob, _seam_edges(bird[y : y + h, x : x + w]))
            for piece in pieces:
                found = self._describe(piece, (x, y), mask.shape, touching=len(pieces) > 1)
                if found is not None:
                    detections.append(found)
        return detections

    # -- lighting and background ------------------------------------------------

    def _global_light(self, diff: np.ndarray, bare: np.ndarray, log: np.ndarray) -> np.ndarray:
        sample = bare[::4, ::4]
        if sample.sum() < 200:
            return np.zeros(3, np.float32)
        level = float(np.exp(np.median(log[::4, ::4][sample])) - 8)
        if self._start_level is None:
            self._start_level = max(level, 1.0)
        self.light_level = level / self._start_level
        return np.median(diff[::4, ::4][sample], axis=0).astype(np.float32)

    def _local_light(self, diff: np.ndarray, bare: np.ndarray) -> np.ndarray:
        """Broad, soft differences are light; interpolate them under the objects too."""
        small = (diff.shape[1] // _LOW_RES, diff.shape[0] // _LOW_RES)
        sigma = 70 * self.ppm / _LOW_RES
        value = cv2.resize(diff, small, interpolation=cv2.INTER_AREA)
        usable = cv2.resize(bare.astype(np.float32), small, interpolation=cv2.INTER_AREA)
        usable *= np.abs(value).max(axis=2) < 0.5
        weight = cv2.GaussianBlur(usable, (0, 0), sigma)
        value = cv2.GaussianBlur(value * usable[..., None], (0, 0), sigma) / (weight[..., None] + 0.08)
        return cv2.resize(value, (diff.shape[1], diff.shape[0]), interpolation=cv2.INTER_LINEAR)

    def _clean(self, mask: np.ndarray, core: np.ndarray) -> np.ndarray:
        """Tidy the mask, and drop any patch that is nowhere clearly different from the belt."""
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disc(max(3, int(self.min_px * 0.5) | 1)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disc(max(5, int(self.min_px * 0.4) | 1)))
        out = np.zeros_like(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.6 * self.min_px**2:
                continue
            x, y, w, h = cv2.boundingRect(c)
            patch = np.zeros((h, w), np.uint8)
            cv2.drawContours(patch, [c], -1, 1, cv2.FILLED, offset=(-x, -y))
            if np.count_nonzero(core[y : y + h, x : x + w] & (patch > 0)) > 0.25 * area:
                out[y : y + h, x : x + w] |= patch
        return out

    def _learn(self, log: np.ndarray, offset: np.ndarray, dt: float, moving: bool, riding: np.ndarray) -> None:
        near = cv2.dilate(self._mask, np.ones((9, 9), np.uint8))
        cv2.accumulateWeighted(log, self._belt, 1 - np.exp(-dt / 0.6), (1 - near) & (riding == 0))
        if moving:
            # A patch that stays put while the belt runs under it is light, not an object.
            cv2.accumulateWeighted(log, self._belt, 1 - np.exp(-dt / 2.0), near & (riding == 0))
        self._belt[riding > 0] += (1 - np.exp(-dt / 0.6)) * offset

    # -- separating touching objects --------------------------------------------

    def _split(self, blob: np.ndarray, edges: tuple[np.ndarray, np.ndarray]) -> list[np.ndarray]:
        end_to_end, side_by_side = edges
        parts = self._cut_notch(blob) or self._cut_seam(blob, end_to_end)
        if not parts:
            turned = self._cut_seam(np.ascontiguousarray(blob.T), np.ascontiguousarray(side_by_side.T))
            parts = [np.ascontiguousarray(p.T) for p in turned or []]
        if not parts:
            return [blob]
        return [piece for part in parts for piece in self._split(part, edges)]

    def _cut_notch(self, blob: np.ndarray) -> list[np.ndarray] | None:
        """A single box or can always casts a convex outline, so a notch means two objects."""
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 20:
            return None
        defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
        if defects is None:
            return None
        index, depth = defects[:, 0, 2], defects[:, 0, 3] / 256
        deepest = int(np.argmax(depth))
        if depth[deepest] < 0.28 * self.min_px:
            return None

        pts = contour[:, 0]
        start = pts[index[deepest]]
        along = np.abs(np.arange(len(pts)) - index[deepest])
        far = np.minimum(along, len(pts) - along) > 0.6 * self.min_px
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
        return self._sever(blob, start, pts[end])

    def _cut_seam(self, blob: np.ndarray, gradient: np.ndarray) -> list[np.ndarray] | None:
        """Flush neighbours leave a seam: an edge running unbroken from top to bottom of the blob.

        The strongest near-vertical path is found by dynamic programming, as in
        seam carving, so it may lean with perspective.
        """
        h, w = blob.shape
        margin = int(self.min_px)
        if w < 2 * margin + 4:
            return None
        rows = max(h // _SEAM_STEP, 2)
        solid = cv2.resize(blob.astype(np.float32), (w, rows), interpolation=cv2.INTER_AREA) > 0.5
        edges = cv2.resize(gradient * blob, (w, rows), interpolation=cv2.INTER_AREA)
        strength = np.where(solid, edges, 0.5).astype(np.float32)
        if strength[:, margin : w - margin].max(axis=1).mean() < _SEAM_MEAN:
            return None  # not even the best column of every row adds up to a seam

        reach = 2
        total, step = strength.copy(), np.zeros((rows, w), np.int8)
        for r in range(1, rows):
            padded = np.pad(total[r - 1], reach, constant_values=-1e3)
            options = np.stack([padded[k : k + w] for k in range(2 * reach + 1)])
            step[r] = options.argmax(axis=0) - reach
            total[r] += options.max(axis=0)
        path = np.empty(rows, int)
        path[-1] = margin + int(np.argmax(total[-1, margin : w - margin]))
        for r in range(rows - 1, 0, -1):
            path[r - 1] = path[r] + step[r, path[r]]

        inside = solid[np.arange(rows), path]
        if inside.sum() < 0.6 * rows:
            return None
        along = strength[np.arange(rows), path][inside]
        if along.mean() < _SEAM_MEAN or (along > 0.3).mean() < 0.85:
            return None
        border = np.interp(np.arange(h), np.linspace(0, h - 1, rows), path)
        left = (blob * (np.arange(w)[None] < border[:, None])).astype(np.uint8)
        return self._accept([left, blob - left])

    def _sever(self, blob: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[np.ndarray] | None:
        cut = blob.copy()
        cv2.line(cut, tuple(map(int, a)), tuple(map(int, b)), 0, 2)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cut, connectivity=4)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 0.4 * self.min_px**2]
        return self._accept([(labels == i).astype(np.uint8) for i in big]) if len(big) > 1 else None

    def _accept(self, parts: list[np.ndarray]) -> list[np.ndarray] | None:
        sizes = [cv2.boundingRect(p)[2:] for p in parts]
        return parts if all(min(s) >= self.min_px for s in sizes) else None

    def _describe(
        self, piece: np.ndarray, origin: tuple[int, int], shape: tuple[int, ...], touching: bool
    ) -> Detection | None:
        contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=origin)
        contour = max(contours, key=cv2.contourArea)[:, 0]
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 0.7 * self.min_px:
            return None
        # The lowest strip of the outline is where the near face meets the belt.
        bottom = y + h - origin[1]
        strip = piece[max(0, bottom - max(4, round(10 * self.ppm))) : bottom]
        columns = strip.sum(axis=0).astype(np.float64)
        u = origin[0] + float((columns * (np.arange(len(columns)) + 0.5)).sum() / columns.sum())
        height = shape[0]
        return Detection(
            contour=contour,
            x_mm=u / self.ppm,
            y_mm=(height - (y + h)) / self.ppm,
            x_min_mm=x / self.ppm,
            x_max_mm=(x + w) / self.ppm,
            y_min_mm=(height - (y + h)) / self.ppm,
            y_max_mm=(height - y) / self.ppm,
            clipped=x <= 1 or x + w >= shape[1] - 1,
            touching=touching,
        )


def _disc(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _seam_edges(patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where one object might end and the next begin, 0..1, along and across the belt.

    Across the belt only a change of hue counts: every box already shows a
    brightness edge there, between its top and its near side.
    """
    log = cv2.LUT(patch, _LOG)
    along = np.abs(cv2.Scharr(log, cv2.CV_32F, 1, 0)).max(axis=2)
    hue = cv2.transform(log, _OPPONENT[1:])
    across = np.abs(cv2.Scharr(hue, cv2.CV_32F, 0, 1)).max(axis=2)
    return np.clip(along / 5.8, 0, 1), np.clip(across / 5.8, 0, 1)
