"""Turn raw measurements into what a plant manager wants to be told."""
from __future__ import annotations

from collections import deque

from .track import Track
from .types import BeltState, Event, EventKind, ObjectMotion

_SETTLE_S = 0.6  # ignore the start-up transient


class LineMonitor:
    """Belt state, throughput and the event log."""

    def __init__(self, stop_speed_mm_s: float):
        self._stop_speed = stop_speed_mm_s
        self._speeds: deque[tuple[float, float]] = deque(maxlen=64)
        self._crossings: deque[float] = deque()
        self._since = 0.0  # start of the throughput window after a reset
        self._now = 0.0
        self._slow_since: float | None = None
        self._running_since = 0.0
        self._stopped = False
        self._steady: float | None = None
        self._light: float | None = None
        self._light_changed_at: float | None = None
        self._jammed: set[int] = set()

    def update(
        self, t: float, speed: float, light: float, tracks: list[Track], crossed: list[Track]
    ) -> tuple[BeltState, list[Event]]:
        self._now = t
        events = [self._counted(tr, t) for tr in crossed]
        state = self._belt(t, speed, events)
        self._watch_light(t, light, events)
        self._watch_jams(t, tracks, events)
        return state, events

    def throughput(self, t: float) -> float:
        """Objects per minute over the last 60 s."""
        while self._crossings and self._crossings[0] < t - 60:
            self._crossings.popleft()
        return 60 * len(self._crossings) / min(max(t - self._since, 10), 60)

    def reset(self) -> None:
        self._crossings.clear()
        self._since = self._now

    def _counted(self, tr: Track, t: float) -> Event:
        self._crossings.append(t)
        speed = "" if tr.speed is None else f" at {tr.speed:.0f} mm/s"
        return Event(t, EventKind.COUNT, f"Object {tr.id} counted{speed}", tr.id, tr.speed)

    def _belt(self, t: float, speed: float, events: list[Event]) -> BeltState:
        self._speeds.append((t, speed))
        if abs(speed) >= self._stop_speed:
            self._slow_since = None
        elif self._slow_since is None:
            self._slow_since = t
        if t < _SETTLE_S:
            return BeltState.STARTING_UP

        stopped = self._slow_since is not None and t - self._slow_since > 0.25
        if stopped != self._stopped:
            self._stopped, self._running_since = stopped, t
            kind, text = (
                (EventKind.BELT_STOPPED, "Belt stopped") if stopped else (EventKind.BELT_STARTED, "Belt running again")
            )
            events.append(Event(t, kind, text))
        if stopped:
            return BeltState.STOPPED

        trend = speed - next(v for at, v in self._speeds if at >= t - _SETTLE_S)
        if trend > 25:
            return BeltState.ACCELERATING
        if trend < -25:
            return BeltState.SLOWING
        if abs(trend) < 12 and t - self._running_since > 1.5:
            if self._steady is not None and abs(speed - self._steady) > max(0.12 * self._steady, 15):
                events.append(Event(t, EventKind.BELT_SPEED_CHANGE, f"Belt now at {speed:.0f} mm/s", value=speed))
                self._steady = speed
            elif self._steady is None:
                self._steady = speed
        return BeltState.RUNNING

    def _watch_light(self, t: float, level: float, events: list[Event]) -> None:
        """Report a change of light once it has lasted; a flicker is not worth an entry."""
        if self._light is None or t < _SETTLE_S:
            self._light = level
        change = level / max(self._light, 1e-3) - 1
        if abs(change) < 0.2:
            self._light_changed_at = None
        elif self._light_changed_at is None:
            self._light_changed_at = t
        elif t - self._light_changed_at > 0.7:
            word = "brighter" if change > 0 else "darker"
            events.append(Event(t, EventKind.LIGHT_CHANGE, f"Light {abs(change):.0%} {word}", value=100 * level))
            self._light, self._light_changed_at = level, None

    def _watch_jams(self, t: float, tracks: list[Track], events: list[Event]) -> None:
        jammed = {tr.id for tr in tracks if tr.motion is ObjectMotion.JAMMED}
        for i in sorted(jammed - self._jammed):
            events.append(Event(t, EventKind.JAM, f"Object {i} is stuck while the belt runs", i))
        for i in sorted(self._jammed - jammed):
            events.append(Event(t, EventKind.JAM_CLEARED, f"Object {i} moving again", i))
        self._jammed = jammed
