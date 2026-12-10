"""Find objects on the belt.

The belt is its own reference: a pixel is an object if it does not look like
bare belt *after* the current lighting has been divided out. Working in log
intensity turns a change of light into a simple offset that can be measured on
the visible belt and subtracted, so dimming or a sunbeam is not an object.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from scipy.ndimage import median_filter

from .geometry import BeltGeometry
from .separate import Separator

_LOG = np.log(np.arange(256, dtype=np.float32) + 8.0)
_BRIGHTER, _DARKER, _HUE = 0.18, 0.32, 0.052  # smallest log-contrast that marks an object
_GRAIN_MM = 4.0  # belt grain finer than this is averaged away before looking for objects
_SPECK_MM, _GAP_MM, _SLIT_MM = 15.0, 12.0, 24.0  # dirt to drop, and gaps to bridge, in the mask
_LOW_RES = 4
_IDLE_MM, _COVERED_MM = 300.0, 1000.0  # belt travel after which a patch nobody claims, or any patch, is belt
_JAMMED = 2
_SAME_SIZE = 0.25
_GAMMA = 2.2  # cameras compress brightness; this undoes it
# Splits a log-colour difference into brightness (first row) and hue (the other two).
_OPPONENT = np.array([[1 / 3, 1 / 3, 1 / 3], [2**-0.5, 0, -(2**-0.5)], [6**-0.5, -2 * 6**-0.5, 6**-0.5]])


@dataclass(slots=True)
class Detection:
    """One object's outline in bird's-eye pixels, with its extent in millimetres."""

    contour: np.ndarray  # (N, 2) int
    x_mm: float  # middle of the outline
    y_mm: float
    x_min_mm: float
    x_max_mm: float
    y_min_mm: float
    y_max_mm: float
    clipped: bool  # cut by the start or end of the zone
    touching: bool


class Place(NamedTuple):
    """Where an object is expected, and its usual size, mm."""

    x: float
    y: float
    length: float
    width: float


class ObjectDetector:
    def __init__(
        self, geometry: BeltGeometry, min_object_mm: float, contrast: float, separator: Separator
    ):
        size = geometry.size
        self.ppm = geometry.ppm
        self._unit = geometry.unit
        self._scale = geometry.ppm * geometry.unit  # pixels per millimetre of the reference view
        self._separator = separator
        self.min_px = min_object_mm * geometry.ppm
        self.light_level = 1.0
        self._contrast = contrast
        self._belt: np.ndarray | None = None  # log appearance of bare belt, per pixel
        self._mask = np.zeros((size[1], size[0]), np.uint8)
        # How far the belt has run while each pixel looked like an object, mm: on its own, and at all.
        self._idle = np.zeros((size[1], size[0]), np.float32)
        self._covered = np.zeros_like(self._idle)
        self._start_level: float | None = None

    def segment(self, bird: np.ndarray, dt: float, step_mm: float, known: np.ndarray) -> np.ndarray:
        """Return the object mask. ``known`` marks tracked objects: 1 if they move, 2 if they are jammed."""
        log = cv2.LUT(cv2.GaussianBlur(bird, (5, 5), 0), _LOG)
        if self._belt is None:
            self._belt = _first_guess(log)

        diff = log - self._belt
        bare = cv2.dilate(self._mask, np.ones((17, 17), np.uint8)) == 0
        offset = self._global_light(diff, bare, log)
        diff -= offset
        diff -= self._local_light(diff, bare)

        difference = self._difference(diff, bare)
        self._mask = self._clean(
            (difference > self._contrast).astype(np.uint8), core=difference > 1.6 * self._contrast
        )
        self._learn(log, offset, dt, abs(step_mm), known)
        return self._mask

    def extract(self, mask: np.ndarray, bird: np.ndarray, settled: list[Place]) -> list[Detection]:
        """Turn the mask into one detection per object, separating those that touch."""
        detections: list[Detection] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            blob = np.zeros((h, w), np.uint8)
            cv2.drawContours(blob, [contour], -1, 1, cv2.FILLED, offset=(-x, -y))
            if self._is_single(x, y, w, h, mask.shape[0], settled):
                pieces = [blob]
            else:
                pieces = self._separator.split(blob, bird[y : y + h, x : x + w], (x, y))
            for piece in pieces:
                found = self._describe(piece, (x, y), mask.shape, touching=len(pieces) > 1)
                if found is not None:
                    detections.append(found)
        return detections

    def _is_single(self, x: int, y: int, w: int, h: int, height: int, settled: list[Place]) -> bool:
        """An object already known to be one thing stays one thing, whatever shadow falls across it."""
        left, bottom = x / self.ppm, (height - y - h) / self.ppm
        length, width = w / self.ppm, h / self.ppm
        inside = [s for s in settled if 0 < s.x - left < length and 0 < s.y - bottom < width]
        return len(inside) == 1 and all(
            abs(now / usual - 1) < _SAME_SIZE for now, usual in ((length, inside[0].length), (width, inside[0].width))
        )

    def _difference(self, diff: np.ndarray, bare: np.ndarray) -> np.ndarray:
        """How unlike the belt each pixel is; 1 is the threshold.

        A grubby or badly lit belt is noisier, so it takes more to stand out from it.
        """
        grain = _odd(4 * _GRAIN_MM * self._scale)
        parts = cv2.GaussianBlur(cv2.transform(diff, _OPPONENT), (grain, grain), _GRAIN_MM * self._scale)
        light, hue_a, hue_b = cv2.split(parts)
        hue = cv2.magnitude(hue_a, hue_b)
        sample = bare[::4, ::4]
        noise = hue_noise = 0.0
        if sample.any():
            noise = 1.48 * float(np.median(np.abs(light[::4, ::4][sample])))
            hue_noise = float(np.median(hue[::4, ::4][sample]))
        brighter, darker = max(_BRIGHTER, 4 * noise), max(_DARKER, 5 * noise)
        light = np.maximum(light * (1 / brighter), light * (-1 / darker))
        return cv2.magnitude(light, hue * (1 / max(_HUE, 4 * hue_noise)))

    # -- lighting and background ------------------------------------------------

    def _global_light(self, diff: np.ndarray, bare: np.ndarray, log: np.ndarray) -> np.ndarray:
        sample = bare[::4, ::4]
        if sample.sum() < 200:
            return np.zeros(3, np.float32)
        level = float(np.exp(np.median(log[::4, ::4][sample])) - 8)
        if self._start_level is None:
            self._start_level = max(level, 1.0)
        self.light_level = (level / self._start_level) ** _GAMMA
        return np.median(diff[::4, ::4][sample], axis=0).astype(np.float32)

    def _local_light(self, diff: np.ndarray, bare: np.ndarray) -> np.ndarray:
        """Broad, soft differences are light; interpolate them under the objects too."""
        small = (diff.shape[1] // _LOW_RES, diff.shape[0] // _LOW_RES)
        sigma = 70 * self._scale / _LOW_RES
        value = cv2.resize(diff, small, interpolation=cv2.INTER_AREA)
        usable = cv2.resize(bare.astype(np.float32), small, interpolation=cv2.INTER_AREA)
        usable *= np.abs(value).max(axis=2) < 0.5
        weight = cv2.GaussianBlur(usable, (0, 0), sigma)
        value = cv2.GaussianBlur(value * usable[..., None], (0, 0), sigma) / (weight[..., None] + 0.08)
        return cv2.resize(value, (diff.shape[1], diff.shape[0]), interpolation=cv2.INTER_LINEAR)

    def _clean(self, mask: np.ndarray, core: np.ndarray) -> np.ndarray:
        """Tidy the mask, and drop any patch that is nowhere clearly different from the belt."""
        speck = _disc(_odd(_SPECK_MM * self._scale))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, speck)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disc(_odd(_GAP_MM * self._scale)))
        # A side face the colour of the belt leaves a slit between an object's top and its base.
        slit = np.ones((_odd(_SLIT_MM * self._scale), 1), np.uint8)
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, slit), cv2.MORPH_OPEN, speck)
        out = np.zeros_like(mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.6 * self.min_px**2:
                continue
            x, y, w, h = cv2.boundingRect(c)
            patch = np.zeros((h, w), np.uint8)
            cv2.drawContours(patch, [c], -1, 1, cv2.FILLED, offset=(-x, -y))
            if np.count_nonzero(core[y : y + h, x : x + w] & (patch > 0)) > 0.3 * area:
                out[y : y + h, x : x + w] |= patch
        return out

    def _learn(self, log: np.ndarray, offset: np.ndarray, dt: float, step_mm: float, known: np.ndarray) -> None:
        near = cv2.dilate(self._mask, np.ones((9, 9), np.uint8))
        calm = 0.6 if step_mm > 0.3 else 5.0  # s; a stopped belt would print its stains into the model
        cv2.accumulateWeighted(log, self._belt, 1 - np.exp(-dt / calm), (1 - near) & (known == 0))
        drift = np.r_[(1 - np.exp(-dt / 0.6)) * offset, 0]
        cv2.add(self._belt, drift, dst=self._belt, mask=known)

        # Objects come and go. What stays put while the belt runs on underneath is light, or a mistake.
        clear = near == 0
        for travel, reset in ((self._idle, clear | (known > 0)), (self._covered, clear | (known == _JAMMED))):
            travel += np.float32(step_mm)
            np.copyto(travel, 0, where=reset)
        stale = (self._idle > _IDLE_MM * self._unit) | (self._covered > _COVERED_MM * self._unit)
        if stale.any():
            cv2.accumulateWeighted(log, self._belt, 1 - np.exp(-dt / 0.5), stale.astype(np.uint8))

    def _describe(
        self, piece: np.ndarray, origin: tuple[int, int], shape: tuple[int, ...], touching: bool
    ) -> Detection | None:
        contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=origin)
        contour = max(contours, key=cv2.contourArea)[:, 0]
        x, y, w, h = cv2.boundingRect(contour)
        if min(cv2.minAreaRect(contour)[1]) < 0.9 * self.min_px:
            return None  # a scuff or a streak, too thin to be an object
        left, top = x - origin[0], y - origin[1]
        inside = piece[top : top + h, left : left + w] > 0
        height = shape[0]
        return Detection(
            contour=contour,
            x_mm=(x + _middle(inside)) / self.ppm,
            y_mm=(height - (y + _middle(inside.T))) / self.ppm,
            x_min_mm=x / self.ppm,
            x_max_mm=(x + w) / self.ppm,
            y_min_mm=(height - (y + h)) / self.ppm,
            y_max_mm=(height - y) / self.ppm,
            clipped=x <= 1 or x + w >= shape[1] - 1,
            touching=touching,
        )


def _first_guess(log: np.ndarray) -> np.ndarray:
    """Bare belt, guessed from a single picture that may already have objects on it.

    A row of belt looks much the same all along the line, so its median will do. A row so crowded that the median
    is an object stands out from its neighbours, and borrows their value.
    """
    rows = np.median(log, axis=1)
    broad = median_filter(rows, size=(int(0.6 * len(rows)) | 1, 1), mode="nearest")
    light, *hue = (_OPPONENT @ (rows - broad).T)
    crowded = (np.abs(light) > 0.25) | (np.hypot(*hue) > 0.05)
    rows[crowded] = broad[crowded]
    return np.repeat(rows[:, None].astype(np.float32), log.shape[1], axis=1)


def _middle(inside: np.ndarray) -> float:
    """Middle of a shape from left to right. A median over its rows shrugs off ragged edges and patches of shadow."""
    middles = (inside.argmax(axis=1) + inside.shape[1] - inside[:, ::-1].argmax(axis=1)) / 2
    return float(np.median(middles[inside.any(axis=1)]))


def _odd(size: float) -> int:
    return max(3, int(size) | 1)


def _disc(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))

