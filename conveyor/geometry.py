"""Camera-to-belt geometry.

Four clicked belt corners give a homography, which turns the off-angle picture
into a top-down view of the belt in real millimetres. Everything downstream
measures in that view, so perspective never reaches the numbers.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Calibration

_REFERENCE_MM = 1200.0


class BeltGeometry:
    def __init__(self, cal: Calibration, frame_size: tuple[int, int], px_per_mm: float):
        self.length_mm = float(cal.length_mm)
        self.width_mm = float(cal.width_mm)
        self.ppm = float(px_per_mm)
        # The distances built into this program suit a view this long. Others are scaled to match,
        # so bolts on a table top and cartons in a factory are treated alike.
        self.unit = self.length_mm / _REFERENCE_MM
        self.size = (round(self.length_mm * self.ppm), round(self.width_mm * self.ppm))

        scale = np.array(frame_size, float) / np.array(cal.image_size, float)
        image = (np.array(cal.image_points, float) * scale).astype(np.float32)
        length, width = self.length_mm, self.width_mm
        belt = np.array([[0, 0], [length, 0], [length, width], [0, width]], np.float32)
        self.belt_to_image = cv2.getPerspectiveTransform(belt, image)

        # Bird's-eye pixels: column grows along travel, the near edge is the bottom row.
        self._bird_to_belt = np.array(
            [[1 / self.ppm, 0, 0], [0, -1 / self.ppm, self.width_mm], [0, 0, 1]]
        )
        self.bird_to_image = self.belt_to_image @ self._bird_to_belt
        self._maps = self._build_maps()
        self.camera = self._locate_camera(frame_size)

    def _build_maps(self) -> tuple[np.ndarray, np.ndarray]:
        w, h = self.size
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        pts = np.stack([u.ravel(), v.ravel()], 1).astype(np.float64)[None]
        src = cv2.perspectiveTransform(pts, self.bird_to_image)[0].astype(np.float32)
        return cv2.convertMaps(
            src[:, 0].reshape(h, w), src[:, 1].reshape(h, w), cv2.CV_16SC2
        )

    def _locate_camera(self, frame_size: tuple[int, int]) -> tuple[float, float, float]:
        """Where the camera is, in belt millimetres (x, y, height), read off the homography alone.

        With square pixels, the belt's two axes must come out perpendicular and
        equally scaled. Only one focal length makes them so.
        """
        centre = np.array([[1, 0, -frame_size[0] / 2], [0, 1, -frame_size[1] / 2], [0, 0, 1]])
        h = centre @ self.belt_to_image
        a, b = h[:, 0], h[:, 1]
        p = np.array([a[:2] @ b[:2], a[:2] @ a[:2] - b[:2] @ b[:2]])
        q = np.array([a[2] * b[2], a[2] ** 2 - b[2] ** 2])
        inverse_f2 = -(p @ q) / (p @ p)
        if inverse_f2 <= 0:  # seen from straight above: perspective says nothing
            return self.length_mm / 2, self.width_mm / 2, 10 * self.length_mm
        k = np.diag([inverse_f2**0.5, inverse_f2**0.5, 1]) @ h
        k /= np.linalg.norm(k[:, 0])
        rotation = np.column_stack([k[:, 0], k[:, 1], np.cross(k[:, 0], k[:, 1])])
        x, y, z = -rotation.T @ k[:, 2]
        return float(x), float(y), abs(float(z))

    def to_birdseye(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def bird_points_to_image(self, pts: np.ndarray) -> np.ndarray:
        out = cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(1, -1, 2), self.bird_to_image)
        return np.rint(out[0]).astype(np.int32)

    def belt_points_to_image(self, pts: np.ndarray) -> np.ndarray:
        out = cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(1, -1, 2), self.belt_to_image)
        return np.rint(out[0]).astype(np.int32)

    def bird_to_mm(self, u: float, v: float) -> tuple[float, float]:
        return u / self.ppm, self.width_mm - v / self.ppm
