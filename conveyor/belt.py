"""Belt speed, measured from the belt itself.

The visible rubber between objects is correlated with the same rubber a few
frames ago. Objects are masked out, so a jammed or slipping object cannot fake
the belt speed, and an empty belt still has one.

One thing can fool it: a weave too fine for the camera aliases, as wagon wheels
do on film, and the belt appears to crawl or stand still. The objects give that
away, because nothing outruns the belt it rides on.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import fft as sfft

_TARGET_SHIFT_PX = 14.0  # displacement at which sub-pixel error becomes negligible
_MAX_LAG = 6
_ROW_STEP = 2
_TRUST = 0.8  # average confidence above which no object can talk the belt out of its reading
_WITNESS_FRAMES = 8
_MIN_CONFIDENCE = 0.12
_MAX_ACCELERATION = 3000.0  # mm/s2, an emergency stop and more
_FLIP_S = 0.5


@dataclass(slots=True)
class _Snapshot:
    t: float
    signal: np.ndarray  # row spectra of the masked texture
    energy: np.ndarray  # row spectra of its square
    mask: np.ndarray  # row spectra of the mask


@dataclass(slots=True)
class BeltEstimate:
    speed_mm_s: float
    confidence: float
    corrected: bool = False  # the reading was wrong until now


class BeltSpeedEstimator:
    def __init__(self, ppm: float, size: tuple[int, int], max_speed_mm_s: float):
        self.ppm = ppm
        self.max_speed = max_speed_mm_s
        self._width = size[0]
        self._nfft = sfft.next_fast_len(size[0] * 2, real=True)
        self._history: deque[_Snapshot] = deque(maxlen=_MAX_LAG + 1)
        self._static: np.ndarray | None = None  # texture fixed to the camera, not the belt
        self._speed = 0.0
        self._var = 1e6
        self._crawl = 0.03 * size[0] / ppm  # mm/s; differences below this mean nothing
        self._trust = 0.5
        self._outrun = 0
        self._aliased = False
        self._agreed = 0
        self._steady_at = 0.0  # when the belt last read much as it did before
        self._jumped_at = -1.0

    def update(
        self,
        gray: np.ndarray,
        free: np.ndarray,
        t: float,
        fallback: float | None = None,
        movers: float | None = None,
    ) -> BeltEstimate:
        """``free`` marks bare belt. ``fallback`` is the speed of known objects, ``movers`` of anything that moves."""
        texture, weight = self._texture(gray, free)
        snap = self._snapshot(texture, weight, t)

        measured, confidence = None, 0.0
        if self._history:
            dt_frame = max(t - self._history[-1].t, 1e-3)
            ref = self._reference(dt_frame)
            measured, confidence = self._correlate(ref, snap)
            if measured is not None and self._is_illusion(
                measured, confidence, movers, t
            ):
                measured, confidence = None, 0.0
            self._filter(measured, confidence, dt_frame, snap.t - ref.t, fallback)
        self._history.append(snap)
        corrected = self._cross_check(confidence, movers)
        self._learn_static(texture, weight)
        return BeltEstimate(self._speed, confidence, corrected)

    def _is_illusion(self, measured: float, confidence: float, movers: float | None, t: float) -> bool:
        """Whether a reading is one that no real belt could give."""
        gap = abs(measured - self._speed)
        if gap < 0.12 * abs(self._speed) + self._crawl:
            if confidence > 0.3 and t - self._jumped_at < _FLIP_S:
                self._aliased = True  # there and back in a blink: from now on, ask the objects
            self._steady_at = t
            return False
        if self._aliased:
            agrees = movers is not None and abs(measured - movers) < 0.12 * abs(movers) + self._crawl
            self._agreed = self._agreed + 1 if agrees else 0
            if self._agreed < _WITNESS_FRAMES:
                return True
            self._aliased, self._agreed = False, 0
        elif confidence > _MIN_CONFIDENCE and gap > _MAX_ACCELERATION * (t - self._steady_at):
            self._jumped_at = t
            return True
        if confidence > _MIN_CONFIDENCE:
            self._jumped_at = -1.0
        return False

    def _cross_check(self, confidence: float, movers: float | None) -> bool:
        self._trust += 0.04 * (confidence - self._trust)
        beaten = movers is not None and movers > 1.3 * abs(self._speed) + self._crawl
        self._outrun = self._outrun + 1 if beaten and self._trust < _TRUST else 0
        if self._outrun < _WITNESS_FRAMES:
            return False
        self._speed, self._var = movers, 400.0
        self._aliased, self._outrun, self._trust = True, 0, 0.0
        return True

    def _texture(self, gray: np.ndarray, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = gray.astype(np.float32)
        detail = cv2.GaussianBlur(g, (5, 5), 1.0) - cv2.blur(g, (21, 21))
        detail = np.clip(detail, -20, 20)[::_ROW_STEP]
        return detail, free[::_ROW_STEP].astype(np.float32)

    def _snapshot(self, texture: np.ndarray, weight: np.ndarray, t: float) -> _Snapshot:
        if self._static is not None:
            texture = texture - self._static
        a = texture * weight
        spectra = [sfft.rfft(m, self._nfft, axis=1) for m in (a, a * a, weight)]
        return _Snapshot(t, *spectra)

    def _learn_static(self, texture: np.ndarray, weight: np.ndarray) -> None:
        """Average the texture while the belt moves: what survives is glare, dirt and compression blocks."""
        if self._static is None:
            self._static = np.zeros_like(texture)
        if abs(self._speed) > 40:
            self._static += 0.02 * weight * (texture - self._static)

    def _reference(self, dt_frame: float) -> _Snapshot:
        per_frame = abs(self._speed) * dt_frame * self.ppm
        lag = int(np.clip(round(_TARGET_SHIFT_PX / max(per_frame, 1e-3)), 1, _MAX_LAG))
        return self._history[-min(lag, len(self._history))]

    def _correlate(self, old: _Snapshot, new: _Snapshot) -> tuple[float | None, float]:
        """Masked normalised cross-correlation over every shift along travel."""

        def xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return sfft.irfft((np.conj(a) * b).sum(axis=0), self._nfft)

        num = xcorr(old.signal, new.signal)
        e_old = xcorr(old.energy, new.mask)
        e_new = xcorr(old.mask, new.energy)
        overlap = xcorr(old.mask, new.mask)

        dt = new.t - old.t
        limit = int(min(self.max_speed * dt * self.ppm, self._width * 0.6)) + 3
        shifts = np.arange(-max(6, limit // 4), limit + 1)
        ncc = num[shifts] / np.sqrt(np.maximum(e_old[shifts] * e_new[shifts], 1e-3))
        ncc[overlap[shifts] < 0.1 * max(overlap.max(), 1.0)] = -1

        # A mild prior towards the current speed settles ties on repetitive belts.
        expected = self._speed * dt * self.ppm
        prior = 1.0 if self._var > 1e5 else 0.85 + 0.15 * np.exp(-((shifts - expected) ** 2) / 200)
        scored = ncc * prior
        i = int(np.argmax(scored))
        if i in (0, len(shifts) - 1):
            return None, 0.0
        rival = np.where(np.abs(shifts - shifts[i]) > 5, ncc, -1).max(initial=-1)
        confidence = float(np.clip(ncc[i] / 0.35, 0, 1) * np.clip((ncc[i] - max(rival, 0)) / 0.2, 0, 1))

        left, mid, right = ncc[i - 1 : i + 2]
        curve = left - 2 * mid + right
        sub = 0.5 * (left - right) / curve if curve < -1e-9 else 0.0
        return float((shifts[i] + sub) / self.ppm / dt), confidence

    def _filter(
        self, measured: float | None, conf: float, dt: float, baseline: float, fallback: float | None
    ) -> None:
        """Scalar Kalman filter with a generous acceleration budget."""
        self._var = min(self._var + (500.0 * dt) ** 2, 1e6)
        sigma = 0.25 / self.ppm / baseline / max(conf, 0.05)
        if measured is None or conf < _MIN_CONFIDENCE:
            if fallback is None:
                return
            measured, sigma = fallback, 25.0
        gate = 5 * np.sqrt(self._var + sigma**2)
        if self._var < 1e5 and abs(measured - self._speed) > gate and conf < 0.6:
            return
        gain = self._var / (self._var + sigma**2)
        self._speed += gain * (measured - self._speed)
        self._var *= 1 - gain
