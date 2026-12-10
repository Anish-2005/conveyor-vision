"""Scripted belt runs: what the belt, the lights and every object do, second by second.

Everything is deterministic. Positions come from integrating speed on a 1 ms grid, so the ground truth is exact.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .plant import COUNT_LINE_MM, FPS, LENGTH_MM, WIDTH_MM, worker_arm

NOMINAL = 250.0  # mm/s
DT = 1e-3


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ belt
class Belt:
    """Belt speed from key points [(t, mm/s), ...] joined by smooth ramps."""

    def __init__(self, keys: list[tuple[float, float]], duration: float, jitter_mm: float = 0.0):
        self.t = np.arange(-0.2, duration + 0.2, DT)
        kt, kv = np.array(keys, float).T
        i = np.clip(np.searchsorted(kt, self.t, side="right") - 1, 0, len(kt) - 1)
        j = np.minimum(i + 1, len(kt) - 1)
        span = np.where(kt[j] > kt[i], kt[j] - kt[i], 1.0)
        self.v = kv[i] + (kv[j] - kv[i]) * _smooth((self.t - kt[i]) / span)
        travel = np.concatenate([[0], np.cumsum((self.v[1:] + self.v[:-1]) / 2) * DT])
        travel -= np.interp(0.0, self.t, travel)
        # A stopped belt is never perfectly still: motor hum and slack move it a fraction of a millimetre.
        w = 2 * np.pi * self.t
        wobble = 0.6 * np.sin(0.83 * w) + 0.4 * np.sin(1.9 * w + 1.0)
        self.travel = travel + jitter_mm * wobble * _smooth(1 - self.v / 6.0)

    def speed_at(self, t):
        return np.interp(t, self.t, self.v)

    def travel_at(self, t):
        return np.interp(t, self.t, self.travel)


# --------------------------------------------------------------- objects
def _rgb(hex_colour: str) -> tuple[float, float, float]:
    """sRGB hex to linear light, which is what the ray tracer wants."""
    c = np.array([int(hex_colour[k : k + 2], 16) for k in (0, 2, 4)]) / 255
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).round(4).tolist())


BOX, CYLINDER, TOTE = 0, 1, 2


@dataclass(frozen=True)
class Kind:
    shape: int
    material: int  # see tracer.py
    length: tuple[float, float]
    width: tuple[float, float]
    height: tuple[float, float]
    colours: tuple[str, ...]


KINDS = {
    "brown": Kind(BOX, 20, (95, 160), (85, 140), (40, 88), ("b08a5e", "a67f52", "b99468", "9c7448")),
    "white": Kind(BOX, 21, (90, 150), (80, 130), (35, 80), ("d9d8d2", "cfd0cb", "dedcd0")),
    "tote": Kind(TOTE, 22, (115, 160), (95, 130), (50, 80), ("2f5f9e", "a8332c", "3b7d4a", "c99a1e", "7c8084")),
    "block": Kind(BOX, 22, (70, 120), (70, 105), (30, 60), ("c2571f", "2c6f8f", "9b2d2d", "d0a52a", "4d8a55")),
    "can": Kind(CYLINDER, 23, (72, 108), (72, 108), (55, 88), ("b9bcbf",)),
    "drum": Kind(CYLINDER, 24, (72, 112), (72, 112), (50, 85), ("2e5d8c", "b5462f", "d9d6cc", "3f7f57")),
    "dark": Kind(BOX, 25, (80, 140), (75, 120), (35, 75), ("303332", "3a3d3a", "2a2c30", "3b342c")),
    "darkcan": Kind(CYLINDER, 25, (75, 105), (75, 105), (45, 75), ("2c2f31", "383a36")),
}


@dataclass
class Item:
    id: int
    kind: str
    d: float  # distance of the centre behind x=0 at t=0
    y: float
    yaw: float  # degrees
    length: float
    width: float
    height: float
    colour: tuple[float, float, float]
    seed: float
    slips: list[tuple[float, float, float]] = field(default_factory=list)  # (t0, t1, speed factor)

    def track(self, belt: Belt) -> tuple[np.ndarray, np.ndarray]:
        """(x, speed) on the belt's time grid."""
        if not self.slips:
            return belt.travel - self.d, belt.v
        factor = np.ones_like(belt.t)
        for t0, t1, f in self.slips:
            inside = _smooth((belt.t - t0) / 0.15) * (1 - _smooth((belt.t - t1) / 0.25))
            factor += (f - 1) * inside
        v = belt.v * factor
        x = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2) * DT])
        return x - np.interp(0.0, belt.t, x) - self.d, v

    def extent(self) -> tuple[float, float]:
        """Half size along X and Y of the rotated footprint."""
        if KINDS[self.kind].shape == CYLINDER:
            return self.length / 2, self.length / 2
        c, s = abs(np.cos(np.radians(self.yaw))), abs(np.sin(np.radians(self.yaw)))
        return (c * self.length + s * self.width) / 2, (s * self.length + c * self.width) / 2


class Layout:
    """Lays objects on the belt one after the other, newest furthest upstream."""

    def __init__(self, belt: Belt, seed: int, start_mm: float):
        self.belt, self.rng = belt, np.random.default_rng(seed)
        self.cursor = start_mm  # where the next leading edge goes, measured behind x=0
        self.items: list[Item] = []

    def make(self, kind: str, **over) -> Item:
        k, u = KINDS[kind], self.rng.uniform
        size = {n: round(float(u(*getattr(k, n))), 1) for n in ("length", "width", "height")}
        if k.shape == CYLINDER:
            size["width"] = size["length"]
        yaw = 0.0 if k.shape == CYLINDER else round(float(u(-8, 8)), 2)
        colour = _rgb(k.colours[self.rng.integers(len(k.colours))])
        item = Item(0, kind, 0.0, 0.0, yaw, **size, colour=colour, seed=round(float(u(0, 100)), 3))
        for name, value in over.items():
            setattr(item, name, value)
        return item

    def _place(self, item: Item, d: float, y: float) -> Item:
        item.d, item.y = float(d), float(y)
        item.id = len(self.items) + 1
        self.items.append(item)
        self.cursor = max(self.cursor, d + item.extent()[0])
        return item

    def _lane(self, half: float, lane: tuple[float, float] | None) -> float:
        lo, hi = lane or (0.0, WIDTH_MM)
        return float(self.rng.uniform(lo + half + 12, hi - half - 12))

    def gap(self, mm: float) -> Layout:
        self.cursor += mm
        return self

    def one(self, kind: str, y: float | None = None, at: tuple[float, float] | None = None, lane=None, **over) -> Item:
        """One object; at=(t, x) puts its centre at x when the clip reaches t."""
        item = self.make(kind, **over)
        hx, hy = item.extent()
        d = self.belt.travel_at(at[0]) - at[1] if at else self.cursor + hx
        return self._place(item, d, self._lane(hy, lane) if y is None else y)

    def train(self, kinds: list[str], y: float, yaw: float = 0.0, identical: bool = False) -> None:
        """Objects flush nose to tail."""
        self._flush(kinds, y, yaw, identical, axis="length")

    def abreast(self, kinds: list[str], y: float = 200.0, yaw: float = 0.0, identical: bool = False) -> None:
        """Objects flush side by side across the belt."""
        self._flush(kinds, y, yaw, identical, axis="width")

    def _flush(self, kinds, y, yaw, identical, axis):
        items = [self.make(k, yaw=yaw) for k in kinds]
        if identical:
            for it in items[1:]:
                for n in ("length", "width", "height", "colour"):
                    setattr(it, n, getattr(items[0], n))
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        step = np.array([-c, -s]) if axis == "length" else np.array([-s, c])
        sizes = [getattr(it, axis) for it in items]
        along = np.cumsum([0] + [(a + b) / 2 for a, b in zip(sizes, sizes[1:])])
        if axis == "width":
            along = along - (along[0] - sizes[0] / 2 + along[-1] + sizes[-1] / 2) / 2
        lead = self.cursor
        for it, a in zip(items, along):
            off = step * a
            self._place(it, 0.0, y + off[1])
            it.d = -off[0]
        shift = lead - min(it.d - it.extent()[0] for it in items)
        for it in items:
            it.d += shift
        self.cursor = max(it.d + it.extent()[0] for it in items)

    def flow(self, until_mm: float, kinds: list[str], gaps: tuple[float, float], lane=None) -> None:
        """Random singles until the belt position `until_mm`."""
        while True:
            self.gap(float(self.rng.uniform(*gaps)))
            item = self.make(str(self.rng.choice(kinds)))
            hx, hy = item.extent()
            if self.cursor + 2 * hx > until_mm:
                return
            self._place(item, self.cursor + hx, self._lane(hy, lane))


# ---------------------------------------------------------------- scenario
def steady(_t: float) -> dict:
    return {}


@dataclass
class Scenario:
    name: str
    duration: float
    belt: Belt
    items: list[Item]
    # t -> any of: lamps=(left, right) brightness, sun=(x, y, strength), reach=0..1 (worker's arm)
    stage: Callable[[float], dict] = steady
    has_worker: bool = False
    bitrate_k: int = 3600
    noise: float = 1.0  # sensor noise multiplier


ALL = ["brown", "white", "tote", "block", "can", "drum", "dark", "brown", "white"]


def _ramp(t, t0, t1, a=0.0, b=1.0) -> float:
    return float(a + (b - a) * _smooth((t - t0) / (t1 - t0)))


def demo() -> Scenario:
    T = 80.0
    belt = Belt(
        [(0, 250), (18, 250), (21, 90), (26.5, 90), (28.5, 0), (34, 0), (36.5, 320), (49, 320), (50.5, 250), (T, 250)],
        T,
        jitter_mm=0.3,
    )
    lay = Layout(belt, 7, 960)
    lay.one("brown", y=185)
    lay.gap(330).one("can", y=265)
    lay.gap(190).one("white", y=140)
    lay.gap(420).one("tote", y=230)
    lay.gap(230).train(["brown", "brown"], y=190, yaw=2.0, identical=True)
    lay.gap(300).train(["white", "block", "brown"], y=215, yaw=-2.0)
    lay.gap(340).abreast(["brown", "white"], y=200, yaw=1.0)
    lay.gap(180).one("dark", y=180)
    # Full stop at t=28.5 with the second of these four astride the count line.
    for kind, x, y, over in [
        ("drum", 1015, 280, {}),
        ("white", 704, 170, dict(length=132.0, yaw=4.0)),
        ("tote", 455, 235, {}),
        ("brown", 150, 150, {}),
    ]:
        lay.one(kind, y=y, at=(31.0, x), **over)
    # 320 mm/s stretch, where the lights misbehave (t = 41..53).
    lay.flow(belt.travel_at(42) + 60, ["can", "brown", "block", "white"], (330, 640))
    lay.gap(150).train(["block", "block"], y=160, yaw=-1.5, identical=True)
    lay.flow(belt.travel_at(51.5) - 100, ALL, (330, 700))
    # One carton catches on the far guide rail at x=430, t=56, for three seconds.
    stuck = lay.make("white", length=118.0, width=88.0, height=52.0, yaw=6.0)
    lay._place(stuck, belt.travel_at(56.0) - 430, 402 - stuck.extent()[1])
    stuck.slips = [(56.0, 59.0, 0.0)]
    near = (0.0, 2 * (stuck.y - stuck.extent()[1]) - 290)
    lay.flow(stuck.d + 1150, ["brown", "block", "can", "drum"], (130, 300), lane=near)
    lay.gap(160).abreast(["tote", "brown"], y=200)
    lay.gap(220).train(["brown", "white"], y=210, yaw=1.5)
    lay.flow(belt.travel_at(T) + 150, ALL, (520, 900))

    def stage(t):
        k = 1.0
        k -= 0.45 * (_ramp(t, 41.0, 41.6) - _ramp(t, 51.6, 52.6))
        if 43.5 < t < 45.6:  # a ballast on its way out
            k *= 1 - 0.28 * _ramp(t, 43.5, 43.7) * _ramp(t, 45.6, 45.4) * (np.sin(2 * np.pi * 3.1 * t) > 0.25)
        sun = _ramp(t, 46.0, 47.0) * _ramp(t, 51.8, 50.6)
        return {"lamps": (k, k), "sun": (180 + (t - 46.0) * 110, 210, sun)}

    return Scenario("demo", T, belt, lay.items, stage)


def baseline() -> Scenario:
    belt = Belt([(0, NOMINAL)], 30)
    lay = Layout(belt, 11, -600)
    lay.flow(belt.travel_at(30) + 100, ALL, (260, 420))
    return Scenario("baseline", 30, belt, lay.items)


def touching() -> Scenario:
    belt = Belt([(0, NOMINAL)], 30)
    lay = Layout(belt, 23, 150)
    lay.train(["brown", "brown"], y=200, identical=True)
    lay.gap(220).abreast(["brown", "brown"], y=200, identical=True)
    lay.gap(260).train(["white", "white", "white"], y=180, yaw=3, identical=True)
    lay.gap(170).one("can", y=250)
    lay.gap(200).train(["can", "can"], y=160)
    lay.gap(240).train(["brown", "white"], y=230, yaw=-4)
    lay.gap(180).abreast(["tote", "block"], y=190, yaw=2)
    lay.gap(260).train(["brown", "brown", "brown"], y=200, identical=True)
    lay.gap(200).abreast(["white", "white"], y=205, yaw=-3, identical=True)
    lay.gap(240).train(["tote", "dark"], y=170)
    lay.gap(200).train(["block", "drum", "brown"], y=220)
    lay.gap(220).abreast(["drum", "brown"], y=200)
    lay.gap(230).train(["brown", "brown"], y=150, yaw=5, identical=True)
    return Scenario("touching", 30, belt, lay.items)


def uneven() -> Scenario:
    belt = Belt([(0, NOMINAL)], 30)
    lay = Layout(belt, 31, 100)
    for gap in [0, 25, 900, 40, 18, 520, 12, 60, 1150, 30, 22, 35, 780, 15, 340, 50, 20]:
        lay.gap(gap).one(str(lay.rng.choice(ALL)))
    return Scenario("uneven", 30, belt, lay.items)


def stop_go() -> Scenario:
    belt = Belt(
        [(0, 250), (3, 250), (3.8, 0), (6.5, 0), (7.5, 250), (10, 250), (11, 30), (15, 22), (15.6, 0), (17.5, 0),
         (18.2, 40), (20.5, 40), (21.5, 300), (24, 300), (24.5, 0), (26, 0), (27, 250), (30, 250)],
        30,
        jitter_mm=0.3,
    )
    lay = Layout(belt, 41, -750)
    lay.flow(belt.travel_at(30), ALL, (120, 340))
    return Scenario("stop_go", 30, belt, lay.items)


def lighting() -> Scenario:
    belt = Belt([(0, NOMINAL)], 30)
    lay = Layout(belt, 53, -500)
    lay.flow(belt.travel_at(30), ALL, (200, 420))

    def stage(t):
        a = b = 1 - 0.5 * _ramp(t, 4.0, 4.5) * _ramp(t, 8.0, 7.0)
        if 9.0 < t < 13.0:
            a = b = 1 - 0.35 * (0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t))
        if 15.0 < t < 19.0:
            b *= 0.06
        sun = _ramp(t, 20.5, 21.0) * _ramp(t, 28.5, 28.0)
        return {"lamps": (float(a), float(b)), "sun": (1500 - (t - 20.5) * 230, 200, sun)}

    return Scenario("lighting", 30, belt, lay.items, stage)


def slip() -> Scenario:
    belt = Belt([(0, NOMINAL)], 25)
    lay = Layout(belt, 61, 0)
    near = (0.0, 225.0)  # the lane that stays clear of the stuck objects
    lay.one("brown", y=200)
    jam = lay.gap(380).one("white", length=110.0, width=84.0, height=50.0, yaw=5.0, y=352)
    jam.slips = [(5.0, 8.5, 0.0)]
    for kind in ("can", "block", "brown", "drum"):
        lay.gap(130).one(kind, lane=near)
    slow = lay.gap(420).one("block", length=96.0, width=84.0, height=46.0, yaw=-4.0, y=330)
    slow.slips = [(13.0, 17.0, 0.5)]
    for kind in ("brown", "can", "white"):
        lay.gap(140).one(kind, lane=near)
    lay.gap(260)
    lay.flow(belt.travel_at(25), ALL, (220, 420))
    return Scenario("slip", 25, belt, lay.items)


def occlusion() -> Scenario:
    belt = Belt([(0, NOMINAL)], 25)
    lay = Layout(belt, 71, -500)
    lay.flow(belt.travel_at(25), ALL, (220, 420))

    def stage(t):
        reach = sum(_ramp(t, t0, t0 + 0.35) * _ramp(t, t0 + 1.35, t0 + 1.0) for t0 in (4.0, 8.2, 12.5, 15.5, 20.0))
        return {"reach": reach}

    return Scenario("occlusion", 25, belt, lay.items, stage, has_worker=True)


def low_contrast() -> Scenario:
    belt = Belt([(0, NOMINAL)], 25)
    lay = Layout(belt, 83, -500)
    lay.flow(belt.travel_at(25), ["dark", "darkcan", "dark", "darkcan", "dark", "brown"], (240, 440))
    return Scenario("low_contrast", 25, belt, lay.items)


def empty() -> Scenario:
    belt = Belt(
        [(0, 250), (4, 250), (6, 120), (8, 120), (9, 0), (11.5, 0), (12.5, 300), (15, 300), (16, 60), (18, 60), (19, 250)],
        20,
        jitter_mm=0.3,
    )
    return Scenario("empty", 20, belt, [])


def low_quality() -> Scenario:
    belt = Belt([(0, NOMINAL)], 25)
    lay = Layout(belt, 97, -500)
    lay.flow(belt.travel_at(25), ALL, (220, 420))
    return Scenario("low_quality", 25, belt, lay.items, bitrate_k=800, noise=3.0)


SCENARIOS: dict[str, Callable[[], Scenario]] = {
    f.__name__: f
    for f in (demo, baseline, touching, uneven, stop_go, lighting, slip, occlusion, low_contrast, empty, low_quality)
}


# -------------------------------------------------------- per-frame states
def simulate(sc: Scenario) -> tuple[list[dict], list[dict]]:
    """Return (per-frame scene states for the renderer and the truth file, crossings)."""
    tracks = [(it, *it.track(sc.belt)) for it in sc.items]
    grid = sc.belt.t
    crossings = []
    for it, x, _ in tracks:
        hits = np.nonzero((x[:-1] < COUNT_LINE_MM) & (x[1:] >= COUNT_LINE_MM))[0]
        assert len(hits) <= 1, f"{sc.name}: object {it.id} crosses the count line more than once"
        for h in hits:
            t = float(np.interp(COUNT_LINE_MM, x[h : h + 2], grid[h : h + 2]))
            if 0 <= t <= sc.duration:
                crossings.append({"id": it.id, "t": round(t, 4)})
    crossings.sort(key=lambda c: c["t"])

    frames = []
    for i in range(round(sc.duration * FPS)):
        t = i / FPS
        stage = sc.stage(t)
        lamps = stage.get("lamps", (1.0, 1.0))
        visible = []
        for it, x, v in tracks:
            xt = float(np.interp(t, grid, x))
            if -600 <= xt <= LENGTH_MM + 600:
                visible.append((it, xt, float(np.interp(t, grid, v))))
        frames.append(
            {
                "i": i,
                "t": t,
                "belt_speed": float(sc.belt.speed_at(t)),
                "travel": float(sc.belt.travel_at(t)),
                "lamps": lamps,
                "sun": stage.get("sun", (0.0, 0.0, 0.0)),
                "rods": worker_arm(stage.get("reach", 0.0)) if sc.has_worker else [],
                "objects": visible,
            }
        )
    return frames, crossings


def _penetration(a: Item, xa: float, b: Item, xb: float) -> float:
    """How deep two footprints overlap, in mm (negative when apart)."""
    centre = np.array([xb - xa, b.y - a.y])
    round_a, round_b = (KINDS[i.kind].shape == CYLINDER for i in (a, b))
    if round_a and round_b:
        return (a.length + b.length) / 2 - float(np.hypot(*centre))
    if round_a:
        return _penetration(b, xb, a, xa)

    def axes(it):
        c, s = np.cos(np.radians(it.yaw)), np.sin(np.radians(it.yaw))
        return np.array([[c, s], [-s, c]])

    half_a = np.array([a.length, a.width]) / 2
    if round_b:
        local = axes(a) @ centre
        outside = local - np.clip(local, -half_a, half_a)
        return b.length / 2 - float(np.hypot(*outside)) if outside.any() else b.length
    half_b = np.array([b.length, b.width]) / 2
    return min(
        float(half_a @ abs(axes(a) @ n) + half_b @ abs(axes(b) @ n) - abs(centre @ n)) for n in (*axes(a), *axes(b))
    )


def check(sc: Scenario) -> None:
    """Objects stay on the belt and never pass through one another."""
    frames, _ = simulate(sc)
    for it in sc.items:
        hy = it.extent()[1]
        assert hy <= it.y + 6 and it.y + hy <= WIDTH_MM + 6, f"{sc.name}: object {it.id} hangs off the belt"
    for f in frames[:: FPS // 5]:
        objs = [(it, x) for it, x, _ in f["objects"]]
        for k, (a, xa) in enumerate(objs):
            for b, xb in objs[k + 1 :]:
                depth = _penetration(a, xa, b, xb)
                assert depth < 0.5, f"{sc.name}: {a.id} and {b.id} overlap by {depth:.0f} mm at t={f['t']:.2f}"


if __name__ == "__main__":
    for make in SCENARIOS.values():
        sc = make()
        _, crossings = simulate(sc)
        print(f"{sc.name:13s} {sc.duration:5.1f} s  {len(sc.items):3d} objects, {len(crossings):3d} cross the count line")
        check(sc)
