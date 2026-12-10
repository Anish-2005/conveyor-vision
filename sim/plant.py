"""The fixed part of the recreation: the CCTV camera and the machinery around the belt.

World frame (mm): X along belt travel, Y across the belt away from the camera, Z up, belt top at z=0.
"""
from __future__ import annotations

import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 25
LENGTH_MM, WIDTH_MM, COUNT_LINE_MM = 1200.0, 400.0, 720.0
FLOOR_Z = -850.0

# ---------------------------------------------------------------- camera
ELEVATION_DEG, YAW_DEG, ROLL_DEG, DISTANCE_MM = 55.0, 7.0, 1.0, 1500.0
AIM = np.array([600.0, 190.0, 0.0])
ZONE_SPAN = 0.85  # fraction of the frame width covered by the calibrated zone
ZONE_CENTRE_PX = np.array([640.0, 392.0])

# Pixel convention follows OpenCV: integer (u, v) is the *centre* of a pixel.
PRINCIPAL = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])


class Camera:
    """Pure pinhole, no lens distortion."""

    def __init__(self, aim: np.ndarray, focal: float):
        el, yaw, roll = np.radians([ELEVATION_DEG, YAW_DEG, ROLL_DEG])
        back = np.array([-np.sin(yaw) * np.cos(el), -np.cos(yaw) * np.cos(el), np.sin(el)])
        self.position = aim + DISTANCE_MM * back
        self.forward = -back
        right = np.cross(self.forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, self.forward)
        self.right = np.cos(roll) * right + np.sin(roll) * up
        self.up = -np.sin(roll) * right + np.cos(roll) * up
        self.focal = focal

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.focal, 0, PRINCIPAL[0]], [0, self.focal, PRINCIPAL[1]], [0, 0, 1.0]])

    def project(self, points_mm: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(points_mm).astype(float) - self.position
        depth = d @ self.forward
        return PRINCIPAL + self.focal * np.stack([d @ self.right, -(d @ self.up)], 1) / depth[:, None]


ZONE_CORNERS = np.array(
    [[0, 0, 0], [LENGTH_MM, 0, 0], [LENGTH_MM, WIDTH_MM, 0], [0, WIDTH_MM, 0]], float
)


def solve_camera() -> Camera:
    """Aim and zoom so the calibrated zone sits where an installer would frame it."""
    aim, focal = AIM.copy(), 1300.0
    for _ in range(60):
        uv = Camera(aim, focal).project(ZONE_CORNERS)
        lo, hi = uv.min(0), uv.max(0)
        focal *= ZONE_SPAN * WIDTH / (hi[0] - lo[0])
        err = (lo + hi) / 2 - ZONE_CENTRE_PX
        aim[:2] += [0.8 * err[0], -0.9 * err[1]]
    return Camera(aim, focal)


CAMERA = solve_camera()
IMAGE_POINTS = [[round(float(u), 2), round(float(v), 2)] for u, v in CAMERA.project(ZONE_CORNERS)]

# ------------------------------------------------- material ids (match tracer.py)
STEEL, FRAME, CABINET, WOOD, CARDBOARD, HAZARD, RUBBER, MOTOR, SLEEVE, GLOVE, WALL, TROUSERS, ESTOP = range(2, 15)


def _box(x0, x1, y0, y1, z0, z1, mat, bevel=2.0) -> list[float]:
    c = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, mat]
    h = [(x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2, bevel]
    return c + h


def static_boxes() -> list[list[float]]:
    far, near = -2500, 4200
    boxes = [
        _box(far, near, -62, -8, -130, 2, FRAME, 4),  # near side frame
        _box(far, near, 408, 462, -130, 2, FRAME, 4),  # far side frame
        _box(far, near, 2, 398, -262, -254, RUBBER),  # return strand
        _box(far, near, 1500, 1560, FLOOR_Z, 400, WALL),
        _box(820, 1330, 960, 1330, FLOOR_Z, -330, CABINET, 6),
        _box(870, 1120, 952, 962, -760, -420, STEEL, 2),  # cabinet door plate
        _box(-420, 260, 900, 1400, FLOOR_Z + 95, FLOOR_Z + 115, WOOD),  # pallet deck
        _box(-420, 260, 910, 980, FLOOR_Z, FLOOR_Z + 95, WOOD),
        _box(-390, -90, 930, 1260, FLOOR_Z + 115, FLOOR_Z + 360, CARDBOARD, 4),
        _box(-70, 230, 920, 1250, FLOOR_Z + 115, FLOOR_Z + 330, CARDBOARD, 4),
        _box(-250, 60, 950, 1260, FLOOR_Z + 362, FLOOR_Z + 560, CARDBOARD, 4),
        _box(560, 600, 1040, 1080, FLOOR_Z, -100, HAZARD),  # bollard
        _box(1010, 1180, -170, -66, -290, -165, MOTOR, 14),  # gear motor under the frame
        _box(1180, 1235, -150, -70, -275, -180, STEEL, 8),
        _box(806, 874, -92, -62, -112, -30, ESTOP, 5),  # emergency-stop box
    ]
    for x in (-140, 560, 1300):  # support legs
        boxes.append(_box(x - 32, x + 32, -56, -14, FLOOR_Z, -130, FRAME, 4))
        boxes.append(_box(x - 32, x + 32, 414, 456, FLOOR_Z, -130, FRAME, 4))
        boxes.append(_box(x - 75, x + 75, -80, 10, FLOOR_Z, FLOOR_Z + 12, STEEL))
    for x in range(-450, 1900, 450):  # guide-rail brackets
        boxes.append(_box(x - 14, x + 14, 424, 436, 0, 36, STEEL))
    return boxes


def _rod(a, b, r, mat) -> list[float]:
    return [*a, r, *b, mat]


def static_capsules() -> list[list[float]]:
    rods = [
        _rod((-2500, -34, 11), (4200, -34, 11), 8, STEEL),  # near guide rail, kept below the zone edge
        _rod((-2500, 424, 40), (4200, 424, 40), 10, STEEL),  # far guide rail
    ]
    for x in range(-300, 1800, 400):  # idler shaft ends and return rollers
        rods.append(_rod((x, -80, -62), (x, -60, -62), 15, STEEL))
    for x in (160, 960):
        rods.append(_rod((x, -2, -290), (x, 402, -290), 28, STEEL))
    return rods


WORKER_X = 640.0


def worker_body() -> list[list[float]]:
    """Legs of the worker who stands on the far side."""
    return [
        _rod((WORKER_X + s * 95, 900, FLOOR_Z + 40), (WORKER_X + s * 80, 860, 60), 85, TROUSERS) for s in (-1, 1)
    ]


def worker_arm(reach: float) -> list[list[float]]:
    """The worker's sleeve and glove; `reach` 0..1 moves them from beside the body out over the belt."""
    shoulder = np.array([WORKER_X, 760.0, 420.0])
    rest, out = np.array([WORKER_X + 40, 640.0, 330.0]), np.array([WORKER_X - 30, 190.0, 150.0])
    hand = rest + (out - rest) * reach
    direction = (hand - shoulder) / np.linalg.norm(hand - shoulder)
    wrist = hand - 75 * direction
    side = np.array([1.0, 0.0, 0.0])
    arm = [_rod(shoulder, wrist, 46, SLEEVE), _rod(wrist, hand, 36, GLOVE)]
    for k in (-1.4, -0.5, 0.5, 1.4):  # fingers
        arm.append(_rod(hand + 14 * k * side, hand + 62 * direction + 13 * k * side + [0, 0, -12], 11, GLOVE))
    return arm
