"""A small CPU ray tracer for the conveyor scene (numba, all cores).

The fixed machinery is traced once, separately for each light, so dimming a lamp later is just a multiplication.
Every frame then only needs the belt texture, the shadows on it, and rays against the few objects in view.
World frame in mm: X along travel, Y across, Z up, belt top at z=0.
"""
from __future__ import annotations

from math import atan2, cos, floor, pi, sin, sqrt

import cv2
import numpy as np
from numba import njit, prange

BELT_W, FLOOR_Z = 400.0, -850.0
JIT = dict(fastmath=True, error_model="numpy", cache=True)

# ------------------------------------------------------------------- lights
LAMP_Z, LAMP_HX, LAMP_HY, LAMP_GAIN = 1950.0, 430.0, 90.0, 0.70
LAMPS = ((50.0, 780.0), (1180.0, 820.0))  # two long fluorescent troughs on the roof
LAMP_TINT, SKY_TINT, SUN_TINT = (0.97, 1.0, 0.94), (0.94, 1.0, 1.02), (1.0, 0.80, 0.52)
SUN_X, SUN_Y, SUN_Z = 0.46, 0.58, 0.672  # direction towards the sun
SUN_GAIN = 1.9


# ------------------------------------------------------------ noise helpers
@njit(inline="always", **JIT)
def hash2(x, y):
    h = ((x * 1597334677) ^ (y * 3812015801)) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x846CA68B) & 0xFFFFFFFF
    h ^= h >> 16
    return (h >> 8) / 16777216.0


@njit(inline="always", **JIT)
def hashk(x, y, k):
    return hash2(x + k * 7919, y + k * 104729)


@njit(**JIT)
def vnoise(x, y):
    ix, iy = int(floor(x)), int(floor(y))
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b, c, d = hash2(ix, iy), hash2(ix + 1, iy), hash2(ix, iy + 1), hash2(ix + 1, iy + 1)
    return (a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy


@njit(**JIT)
def fbm(x, y):
    return (
        vnoise(x, y) * 8 + vnoise(x * 2.03 + 17, y * 2.03 + 17) * 4
        + vnoise(x * 4.1 + 41, y * 4.1 + 41) * 2 + vnoise(x * 8.3 + 5, y * 8.3 + 5)
    ) / 15  # fmt: skip


@njit(inline="always", **JIT)
def step_(a, b, x):
    """smoothstep; a > b gives a falling edge."""
    t = (x - a) / (b - a)
    t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    return t * t * (3 - 2 * t)


@njit(inline="always", **JIT)
def lerp(a, b, t):
    return a + (b - a) * t


# ------------------------------------------------------------- belt texture
@njit(**JIT)
def belt_albedo(x, y):
    """Worn rubber. (x, y) is a point on the belt itself, so the pattern travels rigidly with it."""
    v = 0.80 + 0.40 * fbm(x * 0.0045, y * 0.006)  # broad patches
    v *= 0.86 + 0.28 * vnoise(x * 0.004, y * 0.11)  # wear streaks along travel
    v *= 0.88 + 0.24 * vnoise(x * 0.055 + 9, y * 0.055)  # mottling
    v *= 0.84 + 0.32 * vnoise(x * 0.31 + 3, y * 0.31)  # grain
    v *= 1 + 0.06 * sin(x * 1.45) * sin(y * 1.45)  # fabric weave
    v *= 1 + 0.16 * step_(150.0, 40.0, abs(y - 200.0))  # polished centre
    warm = 0.0
    cx, cy = int(floor(x / 230)), int(floor(y / 230))
    for i in range(cx - 1, cx + 2):  # stains, dusty or oily
        for j in range(cy - 1, cy + 2):
            if hashk(i, j, 1) > 0.5:
                continue
            dx, dy = (x - (i + hashk(i, j, 2)) * 230) * 0.7, y - (j + hashk(i, j, 3)) * 230
            r = lerp(16.0, 62.0, hashk(i, j, 4))
            d = sqrt(dx * dx + dy * dy) / r + 0.7 * (fbm(x * 0.045, y * 0.045) - 0.5)
            m = step_(1.0, 0.6, d)
            if hashk(i, j, 5) < 0.5:
                v *= 1 - 0.30 * m
            else:
                v *= 1 + 0.38 * m
                warm = max(warm, m)
    cx, cy = int(floor(x / 120)), int(floor(y / 120))
    for i in range(cx - 1, cx + 2):  # scratches
        for j in range(cy - 1, cy + 2):
            if hashk(i, j, 11) > 0.5:
                continue
            a, n = (hashk(i, j, 14) - 0.5) * 1.1, lerp(14.0, 60.0, hashk(i, j, 15))
            px, py = x - (i + hashk(i, j, 12)) * 120, y - (j + hashk(i, j, 13)) * 120
            ca, sa = cos(a), sin(a)
            along = min(max(px * ca + py * sa, -n), n)
            d = sqrt((px - along * ca) ** 2 + (py - along * sa) ** 2)
            w = lerp(0.5, 1.3, hashk(i, j, 16))
            worn = 0.4 + 0.6 * vnoise(x * 0.12, y * 0.12)
            v *= 1 + lerp(0.35, 0.9, hashk(i, j, 17)) * step_(w + 0.6, w - 0.3, d) * worn
    cx, cy = int(floor(x / 17)), int(floor(y / 17))
    for i in range(cx - 1, cx + 2):  # grit and chips
        for j in range(cy - 1, cy + 2):
            if hashk(i, j, 21) > 0.11:
                continue
            dx, dy = x - (i + hashk(i, j, 22)) * 17, y - (j + hashk(i, j, 23)) * 17
            m = step_(1.0, 0.4, sqrt(dx * dx + dy * dy) / lerp(1.0, 2.6, hashk(i, j, 24)))
            v *= 1 + m * (1.1 if hashk(i, j, 25) < 0.6 else -0.45)
    s = x + 0.32 * y  # diagonal lace splice every 2300 mm
    d = abs(s - floor(s / 2300 + 0.5) * 2300)
    if d < 26:
        v *= 1 - 0.22 * step_(26.0, 20.0, d)
        if d < 13 and (y / 13) % 1.0 < 0.42:
            v = lerp(v, 2.6, 0.8)
        if d < 1.6:
            v = 0.35
    v *= lerp(0.6, 1.0, step_(0.0, 9.0, min(y, BELT_W - y)))  # frayed edges
    v = max(v, 0.2)
    return 0.060 * v * (1 + 0.08 * warm), 0.069 * v, 0.062 * v * (1 - 0.14 * warm)


@njit(parallel=True, **JIT)
def belt_strip(x0, length_mm, scale):
    """Belt albedo sampled on a grid: rows across the belt, columns along it from x0."""
    out = np.empty((int(BELT_W * scale) + 2, int(length_mm * scale) + 2, 3), np.float32)
    for c in prange(out.shape[1]):
        for r in range(out.shape[0]):
            out[r, c] = belt_albedo(x0 + c / scale, r / scale)
    return out


# ----------------------------------------------------------- intersections
@njit(inline="always", **JIT)
def hit_box(ox, oy, oz, dx, dy, dz, hx, hy, hz):
    ix, iy, iz = 1 / dx, 1 / dy, 1 / dz
    ax, ay, az = abs(ix) * hx, abs(iy) * hy, abs(iz) * hz
    cx, cy, cz = -ox * ix, -oy * iy, -oz * iz
    near = max(max(cx - ax, cy - ay), cz - az)
    far = min(min(cx + ax, cy + ay), cz + az)
    return near if near < far and near > 1e-2 else -1.0


@njit(**JIT)
def hit_cylinder(ox, oy, oz, dx, dy, dz, r, hz):
    a, b, c = dx * dx + dy * dy, ox * dx + oy * dy, ox * ox + oy * oy - r * r
    h, best = b * b - a * c, -1.0
    if h > 0:
        t = (-b - sqrt(h)) / a
        if t > 1e-2 and abs(oz + t * dz) < hz:
            best = t
    t = ((hz if dz < 0 else -hz) - oz) / dz
    qx, qy = ox + t * dx, oy + t * dy
    if t > 1e-2 and qx * qx + qy * qy < r * r and (best < 0 or t < best):
        best = t
    return best


@njit(**JIT)
def hit_rod(ox, oy, oz, dx, dy, dz, rod):
    """Capsule from rod[0:3] to rod[4:7], radius rod[3]."""
    bx, by, bz = rod[4] - rod[0], rod[5] - rod[1], rod[6] - rod[2]
    qx, qy, qz = ox - rod[0], oy - rod[1], oz - rod[2]
    r2 = rod[3] * rod[3]
    bb, bd, bq = bx * bx + by * by + bz * bz, bx * dx + by * dy + bz * dz, bx * qx + by * qy + bz * qz
    dq, qq = dx * qx + dy * qy + dz * qz, qx * qx + qy * qy + qz * qz
    a, b, c = bb - bd * bd, bb * dq - bq * bd, bb * qq - bq * bq - r2 * bb
    h = b * b - a * c
    if h < 0:
        return -1.0
    t = (-b - sqrt(h)) / a
    y = bq + t * bd
    if 0 < y < bb:
        return t if t > 1e-2 else -1.0
    if y > 0:
        qx, qy, qz = ox - rod[4], oy - rod[5], oz - rod[6]
    b, c = dx * qx + dy * qy + dz * qz, qx * qx + qy * qy + qz * qz - r2
    h = b * b - c
    if h < 0:
        return -1.0
    t = -b - sqrt(h)
    return t if t > 1e-2 else -1.0


@njit(**JIT)
def rod_normal(px, py, pz, rod):
    bx, by, bz = rod[4] - rod[0], rod[5] - rod[1], rod[6] - rod[2]
    qx, qy, qz = px - rod[0], py - rod[1], pz - rod[2]
    k = min(max((qx * bx + qy * by + qz * bz) / (bx * bx + by * by + bz * bz), 0.0), 1.0)
    qx, qy, qz = qx - k * bx, qy - k * by, qz - k * bz
    n = sqrt(qx * qx + qy * qy + qz * qz)
    return qx / n, qy / n, qz / n


@njit(**JIT)
def hemisphere(nx, ny, nz, u, v):
    """Cosine-weighted direction around the normal."""
    z, a = 1 - 2 * u, 2 * pi * v
    r = sqrt(max(1 - z * z, 0.0)) * 0.999
    x, y, z = nx + r * cos(a), ny + r * sin(a), nz + z * 0.999
    k = 1 / sqrt(x * x + y * y + z * z + 1e-9)
    return x * k + 1e-7, y * k + 1e-7, z * k + 1e-7


@njit(**JIT)
def sun_mask(px, py, pz, sx, sy):
    """Window-shaped patch of sunlight around (sx, sy) on the belt."""
    dx, dy = px - SUN_X / SUN_Z * pz - sx, py - SUN_Y / SUN_Z * pz - sy
    dx -= 0.35 * dy
    bars = step_(0.02, 0.10, abs((dx / 190) % 1.0 - 0.5))
    return step_(215.0, 185.0, abs(dx)) * step_(330.0, 270.0, abs(dy)) * (0.35 + 0.65 * bars)


@njit(inline="always", **JIT)
def lamp_hit(ox, oy, oz, dx, dy, dz):
    """Which lamp a ray reaches (0, 1) or -1."""
    if dz > 0.02:
        t = (LAMP_Z - oz) / dz
        qx, qy = ox + dx * t, oy + dy * t
        for k in range(2):
            if abs(qx - LAMPS[k][0]) < LAMP_HX and abs(qy - LAMPS[k][1]) < LAMP_HY:
                return k
    return -1


# ------------------------------------------------------- fixed machinery
@njit(**JIT)
def hazard(x, y, pitch):
    s = ((x + y) / pitch) % 1.0
    e = step_(0.0, 0.03, s) * step_(0.53, 0.5, s)
    return lerp(0.03, 0.55, e), lerp(0.03, 0.38, e), lerp(0.03, 0.04, e)


@njit(**JIT)
def floor_albedo(x, y):
    v = (0.62 + 0.76 * fbm(x * 0.0042, y * 0.0042)) * (0.9 + 0.2 * vnoise(x * 0.07, y * 0.07))
    v *= 1 - 0.45 * step_(0.60, 0.74, fbm(x * 0.0065 + 31, y * 0.0065))  # damp and oil
    v *= 1 - 0.3 * step_(0.010, 0.0, abs(fbm(x * 0.0035 + 77, y * 0.0035) - 0.5)) * vnoise(x * 0.01, y * 0.01)
    jx, jy = abs((x / 1400 + 0.3) % 1.0 - 0.5) * 1400, abs((y / 1100 + 0.13) % 1.0 - 0.5) * 1100
    v *= lerp(0.45, 1.0, step_(2.0, 6.0, min(jx, jy)))  # expansion joints
    r, g, b = 0.235 * v, 0.228 * v, 0.212 * v
    if 680 < y < 790:
        w = 0.82 * step_(0.30, 0.55, fbm(x * 0.016 + 12, y * 0.016))
        hr, hg, hb = hazard(x, y, 190.0)
        r, g, b = lerp(r, hr, w), lerp(g, hg, w), lerp(b, hb, w)
    return r, g, b


@njit(**JIT)
def fixed_albedo(mat, px, py, pz, nx, ny, nz):
    """Colour and shininess (0 matt, >0 painted, >=1 bare metal) of the machinery."""
    flat = abs(nz) > 0.7
    u, w = (px, py) if flat else ((py, pz) if abs(nx) > 0.7 else (px, pz))
    grime = fbm(u * 0.02, w * 0.02)
    r, g, b, shine, v = 0.2, 0.2, 0.2, 0.0, 0.75 + 0.45 * grime
    if mat == 2:  # galvanised steel
        v, shine = 0.75 + 0.35 * fbm(u * 0.05, w * 0.4), 1.0
        r, g, b = 0.50, 0.51, 0.52
    elif mat == 3:  # painted frame: scuffs, rust freckles, bolts
        r, g, b, shine = 0.20, 0.245, 0.26, 0.05
        k = 0.55 * step_(0.62, 0.76, fbm(u * 0.05 + 8, w * 0.05))
        r, g, b = lerp(r, 0.17, k), lerp(g, 0.09, k), lerp(b, 0.05, k)
        k = 0.4 * step_(0.72, 0.8, vnoise(u * 0.02, w * 0.35))
        r, g, b = lerp(r, 0.45, k), lerp(g, 0.45, k), lerp(b, 0.45, k)
        bx = px % 225.0 - 112.0
        if flat:
            by = py - 449 if py > 200 else py + 50
        else:
            by = pz + 62 + (34.0 if px % 450.0 > 225.0 else -34.0)
            v *= 0.75 + 0.25 * step_(-130.0, -60.0, pz)
        d = sqrt(bx * bx + by * by)
        if d < 9 and abs(pz) < 130:
            r = g = b = 0.42 if d < 6.5 else 0.06
    elif mat == 4:  # machine cabinet
        r, g, b, shine, v = 0.14, 0.21, 0.19, 0.04, 0.8 + 0.35 * grime
        if not flat and (abs(px % 255.0 - 127.0) < 3 or (pz % 24.0 < 8 and px > 1150 and pz > -620)):
            v *= 0.35
    elif mat == 5:  # pallet
        r, g, b, v = 0.30, 0.21, 0.12, 0.6 + 0.6 * vnoise(u * 0.02, w * 0.25)
        if px % 130.0 < 12:
            v *= 0.35
    elif mat == 6:  # stacked cartons
        r, g, b, v = 0.36, 0.24, 0.135, 0.8 + 0.35 * grime
        if abs(px % 150.0 - 75.0) < 22 and nz > 0.5:
            v *= 1.2
    elif mat == 7:
        r, g, b = hazard(px, pz, 150.0)
    elif mat == 8:
        r = g = b = 0.04
    elif mat == 9:  # gear motor
        r, g, b, shine = 0.07, 0.12, 0.19, 0.05
        if px % 17.0 < 7:
            v *= 0.45  # cooling fins
    elif mat == 10:  # work jacket
        r, g, b, v = 0.045, 0.075, 0.17, 0.65 + 0.7 * fbm(px * 0.03, (py + pz) * 0.055)
    elif mat == 11:  # leather glove
        r, g, b, v = 0.50, 0.42, 0.26, 0.75 + 0.4 * fbm(px * 0.09, py * 0.09)
    elif mat == 13:
        r, g, b = 0.04, 0.05, 0.08
    elif mat == 14:  # emergency stop: yellow box, red button
        r, g, b, shine = 0.58, 0.40, 0.03, 0.05
        if (px - 840) ** 2 + (pz + 71) ** 2 < 400 and ny < -0.5:
            r, g, b = 0.45, 0.02, 0.02
    elif pz < -300:  # wall: green dado below, dirty cream above
        r, g, b = 0.10, 0.16, 0.15
    else:
        r, g, b = 0.34, 0.34, 0.30
    return r * v, g * v, b * v, shine


@njit(**JIT)
def trace_fixed(ox, oy, oz, dx, dy, dz, boxes, rods):
    """Nearest fixed thing: (t, kind, index); kind 0 none, 1 belt, 2 floor, 3 box, 4 rod."""
    best, kind, idx = 1e7, 0, 0
    t = -oz / dz
    y = oy + dy * t
    if t > 1e-2 and 0 < y < BELT_W:
        best, kind = t, 1
    t = (FLOOR_Z - oz) / dz
    if 1e-2 < t < best:
        best, kind = t, 2
    for i in range(len(boxes)):
        b = boxes[i]
        t = hit_box(ox - b[0], oy - b[1], oz - b[2], dx, dy, dz, b[4], b[5], b[6])
        if 0 < t < best:
            best, kind, idx = t, 3, i
    for i in range(len(rods)):
        t = hit_rod(ox, oy, oz, dx, dy, dz, rods[i])
        if 0 < t < best:
            best, kind, idx = t, 4, i
    return best, kind, idx


@njit(parallel=True, **JIT)
def trace_plant(cam, size, boxes, rods, spp):
    """Trace the empty plant once. Layers: 0/1 the lamps, 2 ambient, 3 sun.

    Returns (machinery colour per layer, belt irradiance per layer, belt coverage, hit points for the sun patch).
    """
    W, H = size
    colour = np.zeros((4, H, W, 3), np.float32)
    belt = np.zeros((4, H, W), np.float32)
    cover = np.zeros((H, W), np.float32)
    points = np.zeros((H, W, 3), np.float32)
    ex, ey, ez = cam[0]
    k1 = 1.0 / spp
    for v in prange(H):
        for u in range(W):
            for s in range(spp):
                seed = v * W + u + 7919 * s
                du, dv = u + hash2(seed, 1) - 0.5 - cam[4, 1], v + hash2(seed, 2) - 0.5 - cam[4, 2]
                dx = cam[3, 0] * cam[4, 0] + cam[1, 0] * du - cam[2, 0] * dv
                dy = cam[3, 1] * cam[4, 0] + cam[1, 1] * du - cam[2, 1] * dv
                dz = cam[3, 2] * cam[4, 0] + cam[1, 2] * du - cam[2, 2] * dv
                n = 1 / sqrt(dx * dx + dy * dy + dz * dz)
                dx, dy, dz = dx * n, dy * n, dz * n
                t, kind, i = trace_fixed(ex, ey, ez, dx, dy, dz, boxes, rods)
                px, py, pz = ex + dx * t, ey + dy * t, ez + dz * t
                if s == 0:
                    points[v, u, 0], points[v, u, 1], points[v, u, 2] = px, py, pz
                nx, ny, nz, shine = 0.0, 0.0, 1.0, 0.0
                r, g, b = 1.0, 1.0, 1.0
                if kind == 2:
                    r, g, b = floor_albedo(px, py)
                elif kind == 3:
                    q = boxes[i]
                    lx, ly, lz = px - q[0], py - q[1], pz - q[2]
                    nx = max(abs(lx) - (q[4] - q[7]), 0.0) * (1 if lx > 0 else -1)  # rounded edges
                    ny = max(abs(ly) - (q[5] - q[7]), 0.0) * (1 if ly > 0 else -1)
                    nz = max(abs(lz) - (q[6] - q[7]), 0.0) * (1 if lz > 0 else -1) + 1e-6
                    n = 1 / sqrt(nx * nx + ny * ny + nz * nz)
                    nx, ny, nz = nx * n, ny * n, nz * n
                    r, g, b, shine = fixed_albedo(int(q[3]), px, py, pz, nx, ny, nz)
                elif kind == 4:
                    nx, ny, nz = rod_normal(px, py, pz, rods[i])
                    r, g, b, shine = fixed_albedo(int(rods[i, 7]), px, py, pz, nx, ny, nz)
                px, py, pz = px + nx * 0.3, py + ny * 0.3, pz + nz * 0.3
                diffuse = 0.35 if shine >= 1 else 1.0

                light0, light1, sun = 0.0, 0.0, 0.0
                for k in range(2):
                    lx = LAMPS[k][0] + (2 * hash2(seed, 3 + k) - 1) * LAMP_HX - px
                    ly = LAMPS[k][1] + (2 * hash2(seed, 5 + k) - 1) * LAMP_HY - py
                    lz = LAMP_Z - pz
                    far = sqrt(lx * lx + ly * ly + lz * lz)
                    lx, ly, lz = lx / far, ly / far, lz / far
                    e = (nx * lx + ny * ly + nz * lz) * lz * LAMP_GAIN * (LAMP_Z / far) ** 2
                    if e > 0 and trace_fixed(px, py, pz, lx, ly, lz, boxes, rods)[0] > far:
                        if k == 0:
                            light0 = e
                        else:
                            light1 = e
                e = (nx * SUN_X + ny * SUN_Y + nz * SUN_Z) * SUN_GAIN
                if e > 0 and trace_fixed(px, py, pz, SUN_X, SUN_Y, SUN_Z, boxes, rods)[0] > 1500:
                    sun = e
                hx, hy, hz = hemisphere(nx, ny, nz, hash2(seed, 8), hash2(seed, 9))
                amb = 0.25 + 0.13 * nz
                if trace_fixed(px, py, pz, hx, hy, hz, boxes, rods)[0] < 260:
                    amb *= 0.22

                if kind == 1:
                    cover[v, u] += k1
                    belt[0, v, u] += k1 * light0
                    belt[1, v, u] += k1 * light1
                    belt[2, v, u] += k1 * amb
                    belt[3, v, u] += k1 * sun
                    continue
                alb = (r, g, b)
                for c in range(3):
                    a = k1 * diffuse * alb[c]
                    colour[0, v, u, c] += a * light0 * LAMP_TINT[c]
                    colour[1, v, u, c] += a * light1 * LAMP_TINT[c]
                    colour[2, v, u, c] += a * amb * SKY_TINT[c]
                    colour[3, v, u, c] += a * sun * SUN_TINT[c]
                if shine > 0:  # blurry mirror image of the lamps and the roof
                    cosv = -(dx * nx + dy * ny + dz * nz)
                    jx, jy, jz = hemisphere(nx, ny, nz, hash2(seed, 10), hash2(seed, 11))
                    rx, ry, rz = dx + 2 * cosv * nx, dy + 2 * cosv * ny, dz + 2 * cosv * nz
                    rx, ry, rz = rx + 0.15 * (jx - nx), ry + 0.15 * (jy - ny), rz + 0.15 * (jz - nz)
                    which = lamp_hit(px, py, pz, rx, ry, rz)
                    f = 0.55 + 0.4 * (1 - cosv) ** 5 if shine >= 1 else shine + 0.2 * (1 - cosv) ** 5
                    for c in range(3):
                        tint = alb[c] * 1.6 if shine >= 1 else 1.0
                        if which >= 0:
                            colour[which, v, u, c] += k1 * f * tint * 3.5
                        else:
                            colour[2, v, u, c] += k1 * f * tint * 0.17
    return colour, belt, cover, points


# --------------------------------------------------------- moving objects
# One row per object: x, y, cos, sin, speed, hx, hy, height, shape, material, r, g, b, seed, reach
@njit(**JIT)
def trace_objects(ox, oy, oz, dx, dy, dz, dt, objects, rods, skip):
    """Nearest object or rod along a ray: (t, index); rods follow the objects in the numbering."""
    best, idx = 1e7, -1
    for i in range(len(objects)):
        if i == skip:
            continue
        o = objects[i]
        x, y, z = ox - (o[0] + o[4] * dt), oy - o[1], oz - 0.5 * o[7]
        k = x * dx + y * dy + z * dz
        if x * x + y * y + z * z - k * k > o[14]:  # misses the bounding sphere
            continue
        lx, ly = o[2] * x + o[3] * y, -o[3] * x + o[2] * y
        ux, uy = o[2] * dx + o[3] * dy, -o[3] * dx + o[2] * dy
        if o[8] == 1:
            t = hit_cylinder(lx, ly, z, ux, uy, dz, o[5], 0.5 * o[7])
        else:
            t = hit_box(lx, ly, z, ux, uy, dz, o[5], o[6], 0.5 * o[7])
        if 0 < t < best:
            best, idx = t, i
    for i in range(len(rods)):
        t = hit_rod(ox, oy, oz, dx, dy, dz, rods[i])
        if 0 < t < best:
            best, idx = t, len(objects) + i
    return best, idx


@njit(**JIT)
def object_surface(o, lx, ly, lz, ux, uy, uz):
    """Look of one object at a local point hit by local direction u.

    Returns normal (local), colour, mirror strength, gloss, metal flag, cavity darkening.
    """
    hx, hy, hz, mat, sd = o[5], o[6], 0.5 * o[7], int(o[9]), o[13]
    r, g, b = o[10], o[11], o[12]
    round_ = 5.0 if mat == 22 else 2.5
    if o[8] == 1:
        rad = sqrt(lx * lx + ly * ly) + 1e-6
        q, w = max(rad - (hx - round_), 0.0), max(abs(lz) - (hz - round_), 0.0)
        nx, ny, nz = lx / rad * q, ly / rad * q, w if lz > 0 else -w
    else:
        rad = 0.0
        nx = max(abs(lx) - (hx - round_), 0.0) * (1 if lx > 0 else -1)
        ny = max(abs(ly) - (hy - round_), 0.0) * (1 if ly > 0 else -1)
        nz = max(abs(lz) - (hz - round_), 0.0) * (1 if lz > 0 else -1)
    n = 1 / sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nx, ny, nz = nx * n, ny * n, nz * n
    top = nz > 0.7
    u, w = (lx, ly) if top else ((ly, lz) if abs(nx) > abs(ny) else (lx, lz))
    f0, gloss, metal, cavity, v = 0.0, 0.0, 0.0, 1.0, 1.0

    if mat == 20 or mat == 21:  # cartons
        v = (0.90 + 0.20 * vnoise(u * 0.05 + sd * 13, w * 0.4)) * (0.92 + 0.16 * fbm(u * 0.04 + sd * 7, w * 0.04))
        if top:
            v *= lerp(0.80, 1.0, step_(0.0, 4.0, min(hx - abs(lx), hy - abs(ly))))
            v *= 1 - 0.65 * step_(1.1, 0.5, abs(ly))  # flap seam
        r, g, b = r * v, g * v, b * v
        if abs(ly) < min(0.34 * hy, 23.0) and (top or (abs(nx) > 0.7 and lz > hz - 24)):  # packing tape
            tr, tg, tb = (0.50, 0.36, 0.19) if mat == 20 else (0.62, 0.60, 0.54)
            r, g, b, f0, gloss = lerp(r, tr, 0.6), lerp(g, tg, 0.6), lerp(b, tb, 0.6), 0.05, 0.75
        if mat == 21 and not top and abs(lz) < 0.30 * hz:  # printed band
            r, g, b = lerp(r, 0.10, 0.65), lerp(g, 0.22, 0.65), lerp(b, 0.42, 0.65)
        qx = lx - lerp(-0.35, 0.35, (sd * 3.7) % 1.0) * hx
        qy = ly - (-0.45 if (sd * 5.3) % 1.0 < 0.5 else 0.45) * hy
        sx, sy = min(26.0, hx * 0.42), min(18.0, hy * 0.42)
        if top and abs(qx) < sx and abs(qy) < sy:  # shipping label with a bar code
            k = 1.0
            if -sy + 3 < qy < -2 and abs(qx) < sx - 4:
                k = 0.15 if hash2(int(qx * 0.6 + 50), int(sd * 31)) < 0.5 else 1.0
            elif qy > 2 and (qy / 5) % 1.0 < 0.4 and qx < sx * 0.5:
                k = 0.45
            r, g, b, f0, gloss = 0.70 * k, 0.70 * k, 0.67 * k, 0.03, 0.4
        return nx, ny, nz, r, g, b, f0, gloss, metal, cavity
    if mat == 22:  # moulded plastic, solid or an open tote
        v = 0.92 + 0.14 * fbm(u * 0.05 + sd, w * 0.05)
        v *= 1 - 0.25 * step_(0.62, 0.7, vnoise(u * 0.03 + sd, w * 0.7))
        f0, gloss = 0.045, 0.7
        if o[8] == 2:
            if not top:
                if lz > hz - 10:
                    v *= 1.12
                elif (u / 24) % 1.0 < 0.12:
                    v *= 0.75  # ribs
            ix, iy = hx - 7, hy - 7
            if top and abs(lx) < ix and abs(ly) < iy:  # look down inside
                depth = 2 * hz - 5
                tx = ((ix if ux > 0 else -ix) - lx) / ux
                ty = ((iy if uy > 0 else -iy) - ly) / uy
                tz = -depth / uz
                t = min(tx, min(ty, tz))
                nx, ny, nz = 0.0, 0.0, 1.0
                if t < tz:
                    nz = 0.0
                    if t == tx:
                        nx = -1.0 if ux > 0 else 1.0
                    else:
                        ny = -1.0 if uy > 0 else 1.0
                cavity = lerp(0.85, 0.42, -uz * t / depth)
                v *= 0.9
    elif mat == 23:  # bare steel can
        v = 0.85 + 0.2 * vnoise(atan2(ly, lx) * 60, lz * 0.04)
        if top:
            if abs(rad - hx * 0.86) < 2:
                v *= 0.45
            elif rad < hx * 0.86:
                v *= 0.82 + 0.12 * sin(rad * 1.1)
        elif abs(abs(lz) - hz * 0.55) < 1.6:
            v *= 0.6
        f0, gloss, metal = 0.6, 0.82, 1.0
    elif mat == 24:  # painted can with a paper band
        if not top and abs(lz) < hz * 0.6 and (atan2(ly, lx) * 1.2 + sd) % 1.0 < 0.55:
            r, g, b = lerp(r, 0.62, 0.85), lerp(g, 0.60, 0.85), lerp(b, 0.55, 0.85)
        if top:
            if rad < hx * 0.88:
                r, g, b = 0.45, 0.46, 0.47
            if abs(rad - hx * 0.88) < 1.8:
                v *= 0.35
        f0, gloss = 0.06, 0.75
    else:  # dark mouldings
        v = 0.85 + 0.3 * fbm(u * 0.05 + sd, w * 0.05)
        if top and ((o[8] == 0 and abs(abs(lx) - 0.55 * hx) < 1.2) or (o[8] == 1 and abs(rad - 0.8 * hx) < 1.5)):
            v *= 0.6
        f0, gloss = 0.035, 0.5
    return nx, ny, nz, r * v, g * v, b * v, f0, gloss, metal, cavity


@njit(**JIT)
def shade_object(px, py, pz, dx, dy, dz, dt, i, objects, rods, lamps, sun, seed):
    """Light leaving the point (px, py, pz) of object or rod i towards the camera."""
    n_objects = len(objects)
    if i < n_objects:
        o = objects[i]
        x, y, z = px - (o[0] + o[4] * dt), py - o[1], pz - 0.5 * o[7]
        nx, ny, nz, r, g, b, f0, gloss, metal, cavity = object_surface(
            o, o[2] * x + o[3] * y, -o[3] * x + o[2] * y, z, o[2] * dx + o[3] * dy, -o[3] * dx + o[2] * dy, dz
        )
        nx, ny = o[2] * nx - o[3] * ny, o[3] * nx + o[2] * ny
        skip = i
    else:
        rod = rods[i - n_objects]
        nx, ny, nz = rod_normal(px, py, pz, rod)
        r, g, b, _ = fixed_albedo(int(rod[7]), px, py, pz, nx, ny, nz)
        f0, gloss, metal, cavity, skip = 0.0, 0.0, 0.0, 1.0, -1
    px, py, pz = px + nx * 0.2, py + ny * 0.2, pz + nz * 0.2

    lamp, warm = 0.0, 0.0
    for k in range(2):
        lx = LAMPS[k][0] + (2 * hash2(seed, 3 + k) - 1) * LAMP_HX - px
        ly = LAMPS[k][1] + (2 * hash2(seed, 5 + k) - 1) * LAMP_HY - py
        lz = LAMP_Z - pz
        far = sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / far, ly / far, lz / far
        e = (nx * lx + ny * ly + nz * lz) * lz * LAMP_GAIN * (LAMP_Z / far) ** 2 * lamps[k]
        if e > 0 and trace_objects(px, py, pz, lx, ly, lz, dt, objects, rods, skip)[1] < 0:
            lamp += e
    if sun[2] > 0.01:
        e = (nx * SUN_X + ny * SUN_Y + nz * SUN_Z) * SUN_GAIN * sun[2]
        if e > 0:
            e *= sun_mask(px, py, pz, sun[0], sun[1])
            if e > 0.01 and trace_objects(px, py, pz, SUN_X, SUN_Y, SUN_Z, dt, objects, rods, skip)[1] < 0:
                warm = e
    level = 0.12 + 0.44 * (lamps[0] + lamps[1])
    amb = (0.25 + 0.13 * nz) * level
    if i < n_objects:
        # Shade from the belt is known in closed form; a ray looks for neighbours that stand close.
        amb *= lerp(lerp(0.42, 0.80, step_(0.0, 55.0, pz)), 1.0, max(nz, 0.0))
        hx, hy, hz = hemisphere(nx, ny, nz, hash2(seed, 8), hash2(seed, 9))
        if trace_objects(px, py, pz, hx, hy, abs(hz), dt, objects, rods, skip)[0] < 260:
            amb *= 0.35
    k = cavity * (0.5 if metal else 1.0)
    mirror, env = 0.0, 0.0
    if f0 > 0:
        cosv = min(max(-(dx * nx + dy * ny + dz * nz), 0.0), 1.0)
        jx, jy, jz = hemisphere(nx, ny, nz, hash2(seed, 10), hash2(seed, 11))
        rough = (1 - gloss) * 0.45
        mx, my, mz = nx + (jx - nx) * rough, ny + (jy - ny) * rough, nz + (jz - nz) * rough
        w = 2 * (dx * mx + dy * my + dz * mz) / (mx * mx + my * my + mz * mz)
        rx, ry, rz = dx - w * mx + 1e-7, dy - w * my + 1e-7, dz - w * mz + 1e-7
        mirror = (f0 + (1 - f0) * (1 - cosv) ** 5 * gloss) * cavity
        hit = trace_objects(px, py, pz, rx, ry, rz, dt, objects, rods, skip)[1]
        if hit >= 0:
            env = 0.22 * level
        elif rz < 0:
            on_belt = 0 < py - ry * pz / rz < BELT_W
            env = (0.075 if on_belt else 0.16) * level
        else:
            which = lamp_hit(px, py, pz, rx, ry, rz)
            env = 4.0 * lamps[which] if which >= 0 else (0.40 if metal else 0.17) * level
    glint = env * mirror
    return (
        r * k * (lamp * LAMP_TINT[0] + amb * SKY_TINT[0] + warm * SUN_TINT[0]) + glint * (r * 1.6 if metal else gloss),
        g * k * (lamp * LAMP_TINT[1] + amb * SKY_TINT[1] + warm * SUN_TINT[1]) + glint * (g * 1.6 if metal else gloss),
        b * k * (lamp * LAMP_TINT[2] + amb * SKY_TINT[2] + warm * SUN_TINT[2]) + glint * (b * 1.6 if metal else gloss),
    )


# -------------------------------------------------------------- one frame
@njit(**JIT)
def sample(img, c, x, y):
    """Bilinear lookup of channel c with clamping."""
    h, w = img.shape[0], img.shape[1]
    x, y = min(max(x, 0.0), w - 1.001), min(max(y, 0.0), h - 1.001)
    i, j = int(x), int(y)
    fx, fy = x - i, y - j
    top = img[j, i, c] * (1 - fx) + img[j, i + 1, c] * fx
    return top * (1 - fy) + (img[j + 1, i, c] * (1 - fx) + img[j + 1, i + 1, c] * fx) * fy


@njit(**JIT)
def sample_map(maps, k, x, y):
    h, w = maps.shape[1], maps.shape[2]
    x, y = min(max(x, 0.0), w - 1.001), min(max(y, 0.0), h - 1.001)
    i, j = int(x), int(y)
    fx, fy = x - i, y - j
    top = maps[k, j, i] * (1 - fx) + maps[k, j, i + 1] * fx
    return top * (1 - fy) + (maps[k, j + 1, i] * (1 - fx) + maps[k, j + 1, i + 1] * fx) * fy


TINTS = np.array([LAMP_TINT, LAMP_TINT, SKY_TINT, SUN_TINT])


@njit(**JIT)
def _row(
    v, out, cam, plant, belt_light, cover, points, strip, strip_x0, strip_scale, travel, speed, exposure,
    shade_maps, map_x0, map_y0, map_scale, objects, rods, busy, lamps, sun, frame, spp,
):  # fmt: skip
    W = cover.shape[1]
    level = 0.12 + 0.44 * (lamps[0] + lamps[1])
    ex, ey, ez = cam[0, 0], cam[0, 1], cam[0, 2]
    focal, cu, cv = cam[4, 0], cam[4, 1], cam[4, 2]
    for u in range(W):
        patch = 0.0
        if sun[2] > 0.01:
            patch = sun[2] * sun_mask(points[v, u, 0], points[v, u, 1], points[v, u, 2], sun[0], sun[1])
        for c in range(3):
            out[v, u, c] = (
                plant[0, v, u, c] * lamps[0] + plant[1, v, u, c] * lamps[1]
                + plant[2, v, u, c] * (level + 0.12 * sun[2] * SUN_TINT[c]) + plant[3, v, u, c] * patch
            )  # fmt: skip
        if cover[v, u] > 0:
            tr, tg, tb, wx, wy = 0.0, 0.0, 0.0, 0.0, 0.0
            for s in range(4):  # belt surface, averaged over the pixel and the exposure
                du, dv = u + hash2(s, 91) - 0.5 - cu, v + (s + 0.5) / 4 - 0.5 - cv
                dx = cam[3, 0] * focal + cam[1, 0] * du - cam[2, 0] * dv
                dy = cam[3, 1] * focal + cam[1, 1] * du - cam[2, 1] * dv
                dz = cam[3, 2] * focal + cam[1, 2] * du - cam[2, 2] * dv
                wx, wy = ex - dx * ez / dz, ey - dy * ez / dz
                dt = ((s + 0.5) / 4 - 0.5) * exposure
                sx = (wx - travel - speed * dt - strip_x0) * strip_scale
                sy = wy * strip_scale
                tr += sample(strip, 0, sx, sy)
                tg += sample(strip, 1, sx, sy)
                tb += sample(strip, 2, sx, sy)
            mx, my = (wx - map_x0) * map_scale, (wy - map_y0) * map_scale
            for k in range(4):
                e = belt_light[k, v, u] * (patch if k == 3 else (level if k == 2 else lamps[k])) / 4
                if e > 0:
                    e *= sample_map(shade_maps, k, mx, my)
                    out[v, u, 0] += tr * e * TINTS[k, 0]
                    out[v, u, 1] += tg * e * TINTS[k, 1]
                    out[v, u, 2] += tb * e * TINTS[k, 2]
        if busy[v, u]:
            hits, hr, hg, hb = 0, 0.0, 0.0, 0.0
            for s in range(spp):
                seed = (v * W + u + 1000003 * s) ^ (frame * 2654435)
                du, dv = u + (s + hash2(seed, 1)) / spp - 0.5 - cu, v + hash2(seed, 2) - 0.5 - cv
                dx = cam[3, 0] * focal + cam[1, 0] * du - cam[2, 0] * dv
                dy = cam[3, 1] * focal + cam[1, 1] * du - cam[2, 1] * dv
                dz = cam[3, 2] * focal + cam[1, 2] * du - cam[2, 2] * dv
                n = 1 / sqrt(dx * dx + dy * dy + dz * dz)
                dx, dy, dz = dx * n, dy * n, dz * n
                dt = (hash2(seed, 12) - 0.5) * exposure
                t, i = trace_objects(ex, ey, ez, dx, dy, dz, dt, objects, rods, -1)
                if i >= 0:
                    hits += 1
                    r, g, b = shade_object(
                        ex + dx * t, ey + dy * t, ez + dz * t, dx, dy, dz, dt, i, objects, rods, lamps, sun, seed
                    )
                    hr, hg, hb = hr + r, hg + g, hb + b
            if hits:
                k = 1.0 - hits / spp
                out[v, u, 0] = out[v, u, 0] * k + hr / spp
                out[v, u, 1] = out[v, u, 1] * k + hg / spp
                out[v, u, 2] = out[v, u, 2] * k + hb / spp


@njit(parallel=True, **JIT)
def _rows(out, *args):
    h = out.shape[0]
    for k in prange(h):  # threads get neighbouring k, so spread the busy belt rows between them
        _row((k * 7) % h, out, *args)


def compose(cam, plant, belt_light, cover, *rest):
    """The finished scene in linear light; see _row for the arguments."""
    out = np.empty(cover.shape + (3,), np.float32)
    _rows(out, cam, plant, belt_light, cover, *rest)
    return out


# --------------------------------------------------------- shadows on the belt
MAP_X0, MAP_Y0, MAP_SCALE, MAP_SIZE = -500.0, -40.0, 0.5, (1120, 240)
MAP_ORIGIN = np.array([MAP_X0, MAP_Y0])


def _outline(o: np.ndarray) -> np.ndarray:
    """Footprint of an object as a polygon in mm."""
    if o[8] == 1:
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        return np.stack([o[0] + o[5] * np.cos(a), o[1] + o[5] * np.sin(a)], 1)
    p = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [o[5], o[6]]
    return np.stack([o[0] + o[2] * p[:, 0] - o[3] * p[:, 1], o[1] + o[3] * p[:, 0] + o[2] * p[:, 1]], 1)


def _fill(mask: np.ndarray, pts_mm: np.ndarray) -> None:
    hull = cv2.convexHull(((pts_mm - MAP_ORIGIN) * (MAP_SCALE * 16)).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 255, cv2.LINE_AA, 4)


def belt_shadows(objects: np.ndarray, rods: np.ndarray, sun_on: bool, samples: int = 7) -> np.ndarray:
    """Four maps of the belt plane (lamp, lamp, ambient, sun): 1 where lit, 0 in full shadow."""
    w, h = MAP_SIZE
    maps = np.ones((4, h, w), np.float32)
    outlines = [(_outline(o), o[7]) for o in objects]
    ring = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    circle = np.stack([np.cos(ring), np.sin(ring)], 1)

    def cast(project) -> np.ndarray:
        mask = np.zeros((h, w), np.uint8)
        for pts, height in outlines:
            _fill(mask, np.vstack([pts, project(pts, height)]))
        for r in rods:
            if max(r[2], r[6]) < 0:
                continue
            _fill(mask, np.vstack([project(r[q : q + 2] + circle * r[3], max(r[q + 2], 0.0)) for q in (0, 4)]))
        return mask

    rng = np.random.default_rng(1)
    for k in range(2):
        total = np.zeros((h, w), np.float32)
        for i in range(samples):
            jitter = np.array([(2 * (i + 0.5) / samples - 1) * LAMP_HX, rng.uniform(-LAMP_HY, LAMP_HY)])
            lamp = np.array(LAMPS[k]) + jitter
            cv2.accumulate(cast(lambda pts, z, lamp=lamp: lamp + (pts - lamp) * LAMP_Z / (LAMP_Z - z)), total)
        maps[k] -= cv2.GaussianBlur(total / (255 * samples), (0, 0), 1.5)
    if sun_on:
        slope = np.array([SUN_X, SUN_Y]) / SUN_Z
        maps[3] -= cv2.GaussianBlur(cast(lambda pts, z: pts - slope * z).astype(np.float32) / 255, (0, 0), 0.8)
    foot = np.zeros((h, w), np.uint8)  # ambient: soft contact darkening around each base
    for pts, _ in outlines:
        _fill(foot, pts)
    foot = foot.astype(np.float32) / 255
    for strength, reach_mm in ((0.55, 22), (0.30, 6)):
        maps[2] -= strength * cv2.GaussianBlur(foot, (0, 0), reach_mm * MAP_SCALE)
    return np.clip(maps, 0.0, 1.0)


# ------------------------------------------------------------ CCTV picture
def _curves() -> np.ndarray:
    """Tone curve as a lookup from linear light (0..4) to display (0..255)."""
    c = np.linspace(0, 4, 4096) * 1.28
    c = c * (1 + c / 9) / (1 + c * 0.75)
    return (255 * np.clip(c, 0, 1) ** (1 / 2.2)).astype(np.float32)


TONE = _curves()


@njit(parallel=True, **JIT)
def _tone(linear, table):
    out = np.empty_like(linear)
    for v in prange(linear.shape[0]):
        for u in range(linear.shape[1]):
            for c in range(3):
                out[v, u, c] = table[min(int(max(linear[v, u, c], 0.0) * 1023.75), 4095)]
    return out


@njit(parallel=True, **JIT)
def _finish(soft, wide, grain, ox, oy):
    """Sharpen, fade colour, vignette, add grain, quantise."""
    h, w = soft.shape[0], soft.shape[1]
    out = np.empty((h, w, 3), np.uint8)
    for v in prange(h):
        for u in range(w):
            r = soft[v, u, 0] * 1.35 - wide[v, u, 0] * 0.35
            g = soft[v, u, 1] * 1.35 - wide[v, u, 1] * 0.35
            b = soft[v, u, 2] * 1.35 - wide[v, u, 2] * 0.35
            grey = 0.299 * r + 0.587 * g + 0.114 * b
            x, y = 2 * u / w - 1, 2 * v / h - 1
            k = 0.945 * (1 - 0.13 * (x * x + y * y))
            n = 1.2 - grey / 400
            r = 9 + (grey + 0.84 * (r - grey)) * k + grain[v + oy, u + ox, 0] * n
            g = 9 + (grey + 0.84 * (g - grey)) * k + grain[v + oy, u + ox, 1] * n
            b = 9 + (grey + 0.84 * (b - grey)) * k + grain[v + oy, u + ox, 2] * n
            out[v, u, 0] = np.uint8(min(max(r, 0.0), 255.0))
            out[v, u, 1] = np.uint8(min(max(g, 0.0), 255.0))
            out[v, u, 2] = np.uint8(min(max(b, 0.0), 255.0))
    return out


class Cctv:
    """Soft lens, in-camera sharpening, weak colour, vignette and sensor noise."""

    def __init__(self, width: int, height: int, noise: float):
        rng = np.random.default_rng(3)
        big = (height + 256, width + 256)

        def layer(divisor: int, channels: int) -> np.ndarray:
            n = rng.normal(0, 1, (big[0] // divisor, big[1] // divisor, channels)).astype(np.float32)
            return cv2.resize(n, big[::-1]).reshape(*big, channels)

        grain = 0.8 * layer(1, 1) + 0.6 * layer(2, 1) + 0.5 * layer(3, 3) * [1, 0, 1]
        self.grain, self.rng = (noise * 2.7 * grain).astype(np.float32), rng

    def develop(self, linear: np.ndarray) -> np.ndarray:
        img = _tone(linear, TONE)
        ox, oy = self.rng.integers(0, 256, 2)
        return _finish(cv2.GaussianBlur(img, (0, 0), 0.75), cv2.GaussianBlur(img, (0, 0), 1.75), self.grain, ox, oy)
