"""Follow objects and count them once each.

The belt's own travel is the prediction: between frames an object should have
moved exactly as far as the belt did. That keeps identities through stops,
restarts and brief occlusions, and makes an object that disobeys (a jam) stand
out by itself.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import Detection, Place
from .types import ObjectMotion

_GATE_MM, _GATE_Y_MM = 55.0, 40.0
_SPEED_WINDOW_S = 0.6
_CONFIRM_HITS = 8
_MIN_EVIDENCE = 0.3  # how clearly an object must lately have been seen on its own to be counted
_EVIDENCE_MM = 250.0  # "lately", in belt travel, so that a stopped belt forgets nothing
_SETTLED_HITS = 14
_CONFIRM_TRAVEL_MM = 40.0  # carried this far by the belt before it is believed
_SUDDEN_TRAVEL_MM = 200.0  # the same, for something that appears in mid-belt instead of riding in
_COAST_S = 2.0
_TALL = 1.12  # the most a tall object's height can exaggerate its speed
_ODD_SIZE = 0.3  # an object does not change size by more than this from one moment to the next
_HELD = (ObjectMotion.JAMMED, ObjectMotion.SLIPPING)


@dataclass
class Track:
    det: Detection
    x: float
    y: float
    born_t: float
    born_x: float
    last_seen: float
    id: int = 0  # given once the object is confirmed
    hits: int = 1
    evidence: float = 0.5  # 1 = always seen on its own, 0 = never
    counted: bool = False
    visible: bool = True
    merged: bool = False  # currently indistinguishable from a neighbour it touches
    size: np.ndarray | None = None  # usual length and width of the outline, mm
    speed: float | None = None
    motion: ObjectMotion = ObjectMotion.MEASURING
    trail: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=40))  # (t, x, belt travel)
    _lag_since: float | None = None
    _ride: list[tuple[float, float]] = field(default_factory=list)  # (belt travel, x) while riding

    def exaggeration(self) -> float:
        """How much faster than it really is this object looks, because its top is nearer the camera than the belt.

        Nothing outruns the belt it rides on, so whatever it seems to gain over a whole ride is height, not speed.
        """
        if len(self._ride) < 8 or self._ride[-1][0] - self._ride[0][0] < 100:
            return 1.0
        travel, x = np.array(self._ride).T
        return float(np.clip(_fit(travel, x)[0], 1.0, _TALL))

    @property
    def confirmed(self) -> bool:
        return self.id > 0


class Tracker:
    def __init__(self, length_mm: float, unit: float, line_mm: float, stop_speed_mm_s: float):
        self.tracks: list[Track] = []
        self._length = length_mm
        self._unit = unit
        self._line = line_mm
        self._stop_speed = stop_speed_mm_s
        self._next_id = 1

    def speed(self, known: bool) -> float | None:
        """What the objects say the belt is doing: the confirmed ones, or anything seen moving steadily."""
        speeds = [
            tr.speed
            for tr in self.tracks
            if tr.visible and tr.speed is not None and (tr.confirmed if known else tr.hits > _CONFIRM_HITS)
        ]
        return float(np.median(speeds)) if speeds else None

    def forget_travel(self) -> None:
        """The belt's reading turned out wrong, so comparisons with it so far are void."""
        for tr in self.tracks:
            tr.trail.clear()

    def settled(self, step_mm: float) -> list[Place]:
        """Where each well-known object should be after the belt moves on, and how big it is."""
        return [
            Place(tr.x + step_mm, tr.y, float(tr.size[0]), float(tr.size[1]))
            for tr in self.tracks
            if tr.confirmed and tr.size is not None and tr.hits > _SETTLED_HITS
        ]

    def update(
        self, detections: list[Detection], t: float, dt: float, travel: float, belt_speed: float
    ) -> list[Track]:
        """Advance one frame; return the objects that crossed the counting line in it."""
        for tr in self.tracks:
            left_behind = tr.speed is not None and (tr.motion in _HELD or tr._lag_since is not None)
            tr.x += (tr.speed if left_behind else belt_speed) * dt
        self._associate(detections, t, travel)

        crossed = []
        for tr in self.tracks:
            alone = tr.last_seen == t and not tr.merged
            tr.evidence += (alone - tr.evidence) * min(1.0, abs(belt_speed) * dt / (_EVIDENCE_MM * self._unit))
            self._measure(tr, t, belt_speed)
            tr.motion = self._classify(tr, t, belt_speed)
            if tr.motion is ObjectMotion.RIDING and tr.last_seen == t and not (tr.merged or tr.det.clipped):
                tr._ride.append((travel, tr.x))
            self._confirm(tr)
            arrived = tr.born_x < self._line <= tr.x
            if arrived and tr.confirmed and not tr.counted and tr.evidence > _MIN_EVIDENCE:
                tr.counted = True
                crossed.append(tr)
        self.tracks = [tr for tr in self.tracks if self._alive(tr, t)]
        return sorted(crossed, key=lambda tr: -tr.x)

    def _associate(self, detections: list[Detection], t: float, travel: float) -> None:
        detections = self._set_aside_merged(detections, t)
        unmatched = set(range(len(detections)))
        if self.tracks and detections:
            u = self._unit
            dx0 = np.array([d.x_mm for d in detections])
            dy0 = np.array([d.y_mm for d in detections])
            predicted = np.array([tr.x for tr in self.tracks])[:, None]
            # An object that has just snagged is where it was, not where the belt would have put it.
            held = np.array([tr.trail[-1][1] if tr.trail else tr.x for tr in self.tracks])[:, None]
            dx = np.minimum(np.abs(predicted - dx0), np.abs(held - dx0) + 5 * u)
            dy = np.abs(np.array([tr.y for tr in self.tracks])[:, None] - dy0)
            known = np.array([tr.confirmed for tr in self.tracks])[:, None]
            cost = np.where((dx > _GATE_MM * u) | (dy > _GATE_Y_MM * u), 1e4, dx + 0.6 * dy - 8 * u * known)
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] < 1e4:
                    self._match(self.tracks[r], detections[c], t, travel)
                    unmatched.discard(int(c))
        for tr in self.tracks:
            tr.visible = tr.last_seen == t
        for c in sorted(unmatched):
            d = detections[c]
            self.tracks.append(
                Track(d, d.x_mm, d.y_mm, born_t=t, born_x=d.x_mm, last_seen=t)
            )

    def _set_aside_merged(self, detections: list[Detection], t: float) -> list[Detection]:
        """Objects known to be separate stay separate when they blur into one blob."""
        single = []
        for tr in self.tracks:
            tr.merged = False
        for d in detections:
            inside = [tr for tr in self.tracks if tr.confirmed and _covers(d, tr, 10 * self._unit)]
            if len(inside) < 2:
                single.append(d)
                continue
            for tr in inside:
                tr.merged, tr.last_seen = True, t
        return single

    @staticmethod
    def _match(tr: Track, d: Detection, t: float, travel: float) -> None:
        tr.last_seen = t
        if not d.clipped:
            size = np.array([d.x_max_mm - d.x_min_mm, d.y_max_mm - d.y_min_mm])
            if tr.size is None:
                tr.size = size
            odd = np.abs(size / tr.size - 1).max() > _ODD_SIZE
            tr.size = tr.size + (0.01 if odd else 0.05) * (size - tr.size)
            if odd and tr.confirmed:  # part of it, or it and something else: no guide to where it is
                tr.merged = True
                return
        tr.det, tr.x, tr.y = d, d.x_mm, 0.7 * tr.y + 0.3 * d.y_mm
        tr.hits += 1
        if d.clipped:
            tr.trail.clear()  # a half-visible object has no reliable position
        tr.trail.append((t, d.x_mm, travel))

    def _confirm(self, tr: Track) -> None:
        """Only something the belt has demonstrably carried is an object."""
        if tr.confirmed or tr.hits < _CONFIRM_HITS or tr.evidence < 0.5 or len(tr.trail) < 5:
            return
        rode_in = tr.born_x < 0.25 * self._length
        needed = _CONFIRM_TRAVEL_MM if rode_in else _SUDDEN_TRAVEL_MM
        (_, x0, travel0), (_, x1, travel1) = tr.trail[0], tr.trail[-1]
        in_step = 0.6 < (x1 - x0) / max(travel1 - travel0, 1.0) < 1.6
        if tr.x - tr.born_x > needed * self._unit and in_step:
            tr.id = self._next_id
            self._next_id += 1

    @staticmethod
    def _measure(tr: Track, t: float, belt_speed: float) -> None:
        """Speed over the last moments, by whichever description fits better: steady, or steady relative to the belt.

        The second keeps a riding object's speed honest while the belt is speeding up or slowing down.
        """
        if tr.merged:
            return
        pts = [p for p in tr.trail if p[0] >= t - _SPEED_WINDOW_S]
        if tr.visible and len(pts) >= 5 and pts[-1][0] - pts[0][0] > 0.25:
            time, x, travel = np.array(pts).T
            alone, alone_error = _fit(time, x)
            slip, slip_error = _fit(time, x - travel)
            tr.speed = (alone if alone_error < slip_error else belt_speed + slip) / tr.exaggeration()
        elif t - tr.last_seen > 0.5:
            tr.speed = None

    def _classify(self, tr: Track, t: float, belt_speed: float) -> ObjectMotion:
        if tr.speed is None:
            return ObjectMotion.MEASURING
        if abs(belt_speed) < self._stop_speed:
            tr._lag_since = None
            return ObjectMotion.STOPPED
        keeping_up = 0.5 if tr.motion is ObjectMotion.JAMMED else 0.75
        if belt_speed < 4 * self._stop_speed or tr.speed > keeping_up * belt_speed:
            tr._lag_since = None
            return ObjectMotion.RIDING
        if tr._lag_since is None:
            tr._lag_since = t
        if t - tr._lag_since < 0.7:  # the belt itself may only just have changed speed
            return tr.motion if tr.motion in _HELD else ObjectMotion.RIDING
        if tr.motion is ObjectMotion.JAMMED or tr.speed < 0.2 * belt_speed:
            return ObjectMotion.JAMMED
        return ObjectMotion.SLIPPING

    def _alive(self, tr: Track, t: float) -> bool:
        unseen = t - tr.last_seen
        beyond = (tr.x - self._length) / self._unit
        if beyond > 20 or (beyond > -60 and unseen > 0.2):
            return False
        if tr.evidence < 0.5 * _MIN_EVIDENCE:
            return False
        return unseen < (_COAST_S if tr.confirmed else 0.25)


def _covers(d: Detection, tr: Track, margin: float) -> bool:
    return d.x_min_mm + margin < tr.x < d.x_max_mm - margin and d.y_min_mm < tr.y < d.y_max_mm


def _fit(time: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Straight-line slope, ignoring stray points, and the typical error left over."""
    for _ in range(2):
        dt, dx = time - time.mean(), x - x.mean()
        slope = float(dt @ dx / (dt @ dt))
        error = np.abs(dx - slope * dt)
        good = error < max(6.0, 3 * float(np.median(error)))
        if good.all() or good.sum() < 5:
            break
        time, x = time[good], x[good]
    return slope, float(error.mean())
