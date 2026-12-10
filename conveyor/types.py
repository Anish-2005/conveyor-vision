"""Data contracts shared by the vision core, the dashboard and the benchmark.

Belt coordinates are millimetres on the belt surface:
``x`` runs along the direction of travel (0 = upstream edge of the calibrated
zone), ``y`` runs across the belt (0 = edge nearest the camera).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class BeltState(str, Enum):
    STARTING_UP = "STARTING_UP"  # not enough evidence yet
    RUNNING = "RUNNING"
    ACCELERATING = "ACCELERATING"
    SLOWING = "SLOWING"
    STOPPED = "STOPPED"


class ObjectMotion(str, Enum):
    MEASURING = "MEASURING"  # too new for a trustworthy speed
    RIDING = "RIDING"  # moving with the belt
    SLIPPING = "SLIPPING"  # belt moves, object lags behind it
    JAMMED = "JAMMED"  # belt moves, object does not
    STOPPED = "STOPPED"  # belt and object both at rest


class EventKind(str, Enum):
    COUNT = "COUNT"
    BELT_STOPPED = "BELT_STOPPED"
    BELT_STARTED = "BELT_STARTED"
    BELT_SPEED_CHANGE = "BELT_SPEED_CHANGE"
    JAM = "JAM"
    JAM_CLEARED = "JAM_CLEARED"
    LIGHT_CHANGE = "LIGHT_CHANGE"


@dataclass(slots=True)
class Event:
    t: float  # seconds since the start of the stream
    kind: EventKind
    message: str
    object_id: int | None = None
    value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": round(self.t, 3),
            "kind": self.kind.value,
            "message": self.message,
            "object_id": self.object_id,
            "value": None if self.value is None else round(self.value, 1),
        }


@dataclass(slots=True)
class ObjectState:
    id: int
    x_mm: float  # footprint centre
    y_mm: float
    length_mm: float  # along travel
    width_mm: float  # across belt (apparent)
    speed_mm_s: float | None  # None until measurable
    motion: ObjectMotion
    counted: bool
    touching: bool  # shares a blob with a neighbour
    age_s: float
    polygon_px: np.ndarray  # (N, 2) int outline in camera pixels
    visible: bool = True  # False while coasting through an occlusion

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "x_mm": round(self.x_mm, 1),
            "y_mm": round(self.y_mm, 1),
            "length_mm": round(self.length_mm, 1),
            "width_mm": round(self.width_mm, 1),
            "speed_mm_s": None if self.speed_mm_s is None else round(self.speed_mm_s, 1),
            "motion": self.motion.value,
            "counted": self.counted,
            "touching": self.touching,
            "age_s": round(self.age_s, 2),
            "visible": self.visible,
        }


@dataclass(slots=True)
class FrameResult:
    index: int
    t: float  # capture time, seconds since stream start
    count: int
    belt_speed_mm_s: float
    belt_confidence: float  # 0..1
    belt_state: BeltState
    belt_travel_mm: float  # odometer
    objects: list[ObjectState]
    throughput_per_min: float  # counted over the trailing 60 s window
    mean_object_speed_mm_s: float | None
    light_level: float  # 1.0 = light at start-up
    process_ms: float
    events: list[Event] = field(default_factory=list)  # new in this frame only

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "t": round(self.t, 3),
            "count": self.count,
            "belt_speed_mm_s": round(self.belt_speed_mm_s, 1),
            "belt_confidence": round(self.belt_confidence, 3),
            "belt_state": self.belt_state.value,
            "belt_travel_mm": round(self.belt_travel_mm, 1),
            "objects": [o.to_dict() for o in self.objects],
            "throughput_per_min": round(self.throughput_per_min, 1),
            "mean_object_speed_mm_s": None
            if self.mean_object_speed_mm_s is None
            else round(self.mean_object_speed_mm_s, 1),
            "light_level": round(self.light_level, 3),
            "process_ms": round(self.process_ms, 2),
            "events": [e.to_dict() for e in self.events],
        }
