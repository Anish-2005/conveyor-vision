"""What the plant manager relies on, checked end to end on small rendered scenes."""
from __future__ import annotations

import json

import numpy as np
import pytest

from conveyor.belt import BeltSpeedEstimator
from conveyor.overlay import draw_overlay
from conveyor.pipeline import Pipeline
from conveyor.types import BeltState, EventKind, ObjectMotion

from .scene import (
    BLUE,
    GREEN,
    LINE,
    ORANGE,
    WHITE,
    Box,
    clock,
    config,
    events,
    render,
    watch,
)

UNEVEN = [
    Box(-200, 130, colour=BLUE),
    Box(-420, 260, colour=ORANGE, length=160),
    Box(-680, 200, colour=WHITE, length=80, width=80),
    Box(-1130, 300, colour=GREEN),
    Box(-1380, 120, colour=ORANGE, length=100, width=160),
]


def settled_speed(results, after: float = 1.5) -> float:
    return float(np.median([r.belt_speed_mm_s for r in results if r.t >= after]))


def test_counts_unevenly_spaced_objects():
    results = watch(lambda t: 350 * t, clock(6.6), UNEVEN)
    assert results[-1].count == len(UNEVEN)
    assert [e.t for e in events(results, EventKind.COUNT)] == [
        r.t for before, r in zip(results, results[1:]) if r.count > before.count
    ]


def test_object_resting_on_the_line_is_counted_once():
    arrive = 3.0

    def travel(t):  # 300 mm/s to the line, four seconds shaking on it, then on again
        if t < arrive:
            return 300 * t
        if t < arrive + 4:
            return 900 + 3 * np.sin(2 * np.pi * 3 * (t - arrive))
        return 900 + 300 * (t - arrive - 4)

    results = watch(travel, clock(9), [Box(LINE - 900)])
    assert results[-1].count == 1
    assert len(events(results, EventKind.COUNT)) == 1


@pytest.mark.parametrize("first, second", [
    pytest.param(Box(-200, colour=BLUE), Box(-320, colour=ORANGE), id="nose to tail"),
    pytest.param(Box(-200, 140, colour=BLUE), Box(-200, 260, colour=ORANGE), id="side by side"),
])
def test_touching_objects_count_as_two(first, second):
    assert watch(lambda t: 300 * t, clock(4.5), [first, second])[-1].count == 2


def test_sudden_dimming_does_not_change_the_count():
    results = watch(lambda t: 350 * t, clock(6.6), UNEVEN, light=lambda t: 1.0 if t < 3 else 0.6)
    assert results[-1].count == len(UNEVEN)
    assert results[-1].light_level < 0.8


@pytest.mark.parametrize("speed", [100, 250, 500])
def test_belt_speed_on_an_empty_belt(speed):
    results = watch(lambda t: speed * t, clock(3.5))
    assert settled_speed(results) == pytest.approx(speed, rel=0.03)
    assert results[-1].count == 0


def test_stopped_belt_reads_zero():
    results = watch(lambda t: 250 * min(t, 2), clock(5), [Box(-100)])
    rest = [r for r in results if r.t >= 3.5]
    assert all(r.belt_state is BeltState.STOPPED for r in rest)
    assert max(abs(r.belt_speed_mm_s) for r in rest) < 1
    assert len(events(results, EventKind.BELT_STOPPED)) == 1


def test_speed_comes_from_timestamps_not_frame_count():
    gaps = np.random.default_rng(3).choice([0.03, 0.04, 0.05, 0.12], size=70)
    assert settled_speed(watch(lambda t: 250 * t, np.cumsum(gaps))) == pytest.approx(250, rel=0.03)


def test_object_speed_matches_the_belt():
    results = watch(lambda t: 250 * t, clock(4.5), [Box(-200)])
    speeds = [o.speed_mm_s for r in results for o in r.objects
              if o.speed_mm_s is not None and 200 < o.x_mm < 1000]
    assert np.median(speeds) == pytest.approx(250, rel=0.03)


def test_held_object_is_jammed_while_the_belt_runs():
    results = watch(lambda t: 300 * t, clock(6), [Box(-200, held_at=500)])
    late = [r for r in results if r.t >= 5]
    assert all(o.motion is ObjectMotion.JAMMED for r in late for o in r.objects)
    assert all(len(r.objects) == 1 for r in late)
    assert len(events(results, EventKind.JAM)) == 1
    assert settled_speed(late) == pytest.approx(300, rel=0.03)
    assert results[-1].count == 0


def test_outputs_for_the_dashboard():
    pipeline = Pipeline(config())
    for t, frame in render(lambda t: 400 * t, clock(3), [Box(-200)]):
        result = pipeline.process(frame, t)
    assert result.count == 1
    json.dumps(result.to_dict())
    assert draw_overlay(frame, result, pipeline).shape == frame.shape
    assert pipeline.linescan_image().shape == (200, 1200, 3)
    assert pipeline.birdseye_image().ndim == 3
    pipeline.reset_count()
    assert pipeline.process(frame, t + 0.04).count == 0


def test_a_table_top_works_like_a_factory():
    """The same view, said to be ten times smaller, gives the same count and a tenth of the speed."""
    small = config()
    small.calibration.length_mm /= 10
    small.calibration.width_mm /= 10
    small.count_line_mm /= 10
    small.min_object_mm /= 10
    small.stop_speed_mm_s /= 10
    small.px_per_mm *= 10
    pipeline = Pipeline(small)
    results = [pipeline.process(frame, t) for t, frame in render(lambda t: 350 * t, clock(6.6), UNEVEN)]
    assert results[-1].count == len(UNEVEN)
    assert settled_speed(results) == pytest.approx(35, rel=0.03)


def test_objects_correct_a_belt_the_camera_cannot_read():
    """A weave that aliases shows no true motion; nothing outruns the belt, so the objects settle it."""
    rng = np.random.default_rng(1)
    belt = BeltSpeedEstimator(ppm=0.6, size=(720, 240), max_speed_mm_s=1500)
    bare = np.ones((240, 720), bool)
    for i in range(40):
        noise = rng.integers(40, 80, (240, 720)).astype(np.uint8)
        estimate = belt.update(noise, bare, i / 25, movers=240.0)
    assert estimate.speed_mm_s == pytest.approx(240, rel=0.1)
