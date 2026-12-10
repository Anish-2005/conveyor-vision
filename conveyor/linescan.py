"""The unrolled belt: a visual audit trail of the count.

Like a flatbed scanner, the column of belt under the counting line is appended
for every millimetre the belt advances. Stops and speed changes leave no mark,
so one picture shows every object that was counted, in order.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

_SIZE = (1200, 200)


class LineScan:
    def __init__(self, width_mm: float, line_mm: float, ppm: float):
        self._line_px = line_mm * ppm
        self._ppm = ppm
        self._scale = _SIZE[1] / width_mm  # strip pixels per mm
        self._strip = np.full((_SIZE[1], _SIZE[0], 3), 26, np.uint8)
        self._carry = 0.0
        self._total_px = 0
        self._marks: deque[tuple[int, int]] = deque(maxlen=64)  # (total_px, object id)

    def advance(self, bird: np.ndarray, travel_mm: float) -> None:
        self._carry = max(self._carry + travel_mm * self._scale, -4.0)
        n = min(int(self._carry), _SIZE[0] - 1)
        if n < 1:
            return
        self._carry -= n
        self._total_px += n
        x1 = round(self._line_px)
        x0 = max(0, x1 - max(1, round(n / self._scale * self._ppm)))
        self._strip[:, n:] = self._strip[:, :-n].copy()
        self._strip[:, :n] = cv2.resize(bird[:, x0:x1], (n, _SIZE[1]), interpolation=cv2.INTER_LINEAR)

    def mark(self, object_id: int) -> None:
        self._marks.append((self._total_px, object_id))

    def image(self) -> np.ndarray:
        out = self._strip.copy()
        for at, object_id in self._marks:
            x = self._total_px - at
            if x >= _SIZE[0]:
                continue
            cv2.line(out, (x, 0), (x, 7), (255, 255, 255), 2)
            text = str(object_id)
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            x0 = int(np.clip(x - w // 2, 1, _SIZE[0] - w - 2))
            cv2.rectangle(out, (x0 - 4, 8), (x0 + w + 4, 8 + h + 8), (24, 24, 24), -1)
            cv2.putText(out, text, (x0, 8 + h + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return out
