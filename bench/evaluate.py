"""Score the pipeline against footage whose ground truth is known exactly.

    python -m bench.evaluate                  all scenarios; rewrites bench/results.json and docs/benchmark.md
    python -m bench.evaluate --plot           also redraws docs/belt_speed.png
    python -m bench.evaluate --scenario demo  just print one scenario
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from conveyor.config import Config, load_config
from conveyor.pipeline import Pipeline
from conveyor.realtime import keep_pace
from conveyor.sources import open_source
from conveyor.types import BeltState, EventKind, FrameResult

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
RESULTS = ROOT / "bench" / "results.json"
REPORT = ROOT / "docs" / "benchmark.md"
PLOT = ROOT / "docs" / "belt_speed.png"

NOMINAL_SPEED = 250.0  # mm/s, the speed errors are quoted against
WARM_UP_S = 1.5  # belt speed is not scored before this
GRACE_S = 0.5  # either side of a real stop or start
COUNT_TOLERANCE_S = 1.0
OBJECT_TOLERANCE_MM = 80.0
MOVING = {BeltState.RUNNING, BeltState.ACCELERATING, BeltState.SLOWING}


@dataclass
class Score:
    scenario: str
    seconds: float
    truth: int
    count: int
    missed: int
    false: int
    double: int
    state_wrong_s: float
    belt_errors: np.ndarray = field(repr=False)  # absolute, mm/s, one per scored frame
    object_errors: np.ndarray = field(repr=False)  # absolute, mm/s, one per object per frame

    def to_dict(self) -> dict:
        belt, objects = _mean(self.belt_errors), _mean(self.object_errors)
        return {
            "scenario": self.scenario,
            "seconds": round(self.seconds, 1),
            "truth": self.truth,
            "count": self.count,
            "count_error": self.count - self.truth,
            "missed": self.missed,
            "false": self.false,
            "double": self.double,
            "belt_mae_mm_s": belt,
            "belt_mae_pct": _pct(belt),
            "state_wrong_s": round(self.state_wrong_s, 2),
            "object_mae_mm_s": objects,
            "object_mae_pct": _pct(objects),
        }


def _mean(errors: np.ndarray) -> float | None:
    return round(float(errors.mean()), 2) if errors.size else None


def _pct(error: float | None) -> float | None:
    return None if error is None else round(100 * error / NOMINAL_SPEED, 2)


def pair_up(cost: np.ndarray, limit: float) -> list[tuple[int, int]]:
    """One-to-one (row, column) pairs: as many within ``limit`` as possible, closest first."""
    if cost.size == 0:
        return []
    rows, cols = linear_sum_assignment(np.where(cost <= limit, cost, 1e6))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] <= limit]


def score_crossings(events: list[float], truth: list[float]) -> tuple[int, int, int]:
    """(missed, false, double): how the count events differ from the real crossings.

    A leftover event beside a real crossing is a double count; anywhere else it is false.
    """
    gaps = np.abs(np.subtract.outer(np.array(events), np.array(truth)))
    pairs = pair_up(gaps, COUNT_TOLERANCE_S)
    spare = set(range(len(events))) - {e for e, _ in pairs}
    double = sum(bool((gaps[e] <= COUNT_TOLERANCE_S).any()) for e in spare)
    return len(truth) - len(pairs), len(spare) - double, double


def score_belt(
    results: list[FrameResult], frames: list[dict], stop_speed: float
) -> tuple[np.ndarray, np.ndarray]:
    """(absolute speed errors while moving, per-frame flag: moving/stopped reported wrongly)."""
    t = np.array([f["t"] for f in frames])
    true = np.array([f["belt_speed_mm_s"] for f in frames])
    measured = np.array([r.belt_speed_mm_s for r in results])
    moving = true > stop_speed
    warm = t >= WARM_UP_S
    errors = np.abs(measured - true)[moving & warm]

    flips = t[1:][moving[1:] != moving[:-1]]
    settled = ~(np.abs(np.subtract.outer(t, flips)) < GRACE_S).any(axis=1)
    reported = np.array([r.belt_state in MOVING for r in results])
    undecided = np.array([r.belt_state is BeltState.STARTING_UP for r in results])
    return errors, ((reported != moving) | undecided) & warm & settled


def score_objects(results: list[FrameResult], frames: list[dict], length_mm: float) -> np.ndarray:
    """Absolute speed errors of every measured object that is wholly inside the zone."""
    errors = []
    for result, frame in zip(results, frames):
        seen = [o for o in result.objects if o.visible]
        real = frame["objects"]
        if not seen or not real:
            continue
        gaps = np.hypot(
            np.subtract.outer([o.x_mm for o in seen], [o["x"] for o in real]),
            np.subtract.outer([o.y_mm for o in seen], [o["y"] for o in real]),
        )
        for s, r in pair_up(gaps, OBJECT_TOLERANCE_MM):
            if seen[s].speed_mm_s is not None and _inside(real[r], length_mm):
                errors.append(abs(seen[s].speed_mm_s - real[r]["speed_mm_s"]))
    return np.array(errors)


def _inside(obj: dict, length_mm: float) -> bool:
    yaw = np.radians(obj["yaw_deg"])
    reach = (abs(obj["length"] * np.cos(yaw)) + abs(obj["width"] * np.sin(yaw))) / 2
    return reach <= obj["x"] <= length_mm - reach


def load_truth(scenario: str) -> dict:
    return json.loads((SAMPLES / f"{scenario}.truth.json").read_text(encoding="utf-8"))


def scenario_config() -> Config:
    return load_config(ROOT / "configs" / "demo.yaml")


def run(scenario: str) -> tuple[list[FrameResult], list[float]]:
    """Every frame's result, and the wall time in ms each took."""
    pipeline = Pipeline(scenario_config())
    results, elapsed = [], []
    with open_source(str(SAMPLES / f"{scenario}.mp4"), realtime=False) as source:
        for _, t, frame in source:
            start = time.perf_counter()
            results.append(pipeline.process(frame, t))
            elapsed.append(1000 * (time.perf_counter() - start))
    return results, elapsed


def evaluate(scenario: str) -> Score:
    truth, cfg = load_truth(scenario), scenario_config()
    results, _ = run(scenario)
    frames = truth["frames"]
    if len(results) != len(frames):
        raise ValueError(f"{scenario}: {len(results)} frames decoded, truth has {len(frames)}")
    counted = [e.t for r in results for e in r.events if e.kind is EventKind.COUNT]
    missed, false, double = score_crossings(counted, [c["t"] for c in truth["crossings"]])
    belt_errors, wrong = score_belt(results, frames, cfg.stop_speed_mm_s)
    return Score(
        scenario=scenario,
        seconds=len(frames) / truth["fps"],
        truth=truth["total_objects_crossed"],
        count=results[-1].count,
        missed=missed,
        false=false,
        double=double,
        state_wrong_s=wrong.sum() / truth["fps"],
        belt_errors=belt_errors,
        object_errors=score_objects(results, frames, cfg.calibration.length_mm),
    )


def pooled(scores: list[Score]) -> Score:
    totals = {
        name: sum(getattr(s, name) for s in scores)
        for name in ("seconds", "truth", "count", "missed", "false", "double", "state_wrong_s")
    }
    return Score(
        scenario="overall",
        belt_errors=np.concatenate([s.belt_errors for s in scores]),
        object_errors=np.concatenate([s.object_errors for s in scores]),
        **totals,
    )


def measure_speed(scenario: str) -> dict:
    """Processing time with nothing else running, as it would be on site."""
    _, elapsed = run(scenario)
    fps = load_truth(scenario)["fps"]
    p50, p95 = np.percentile(elapsed, [50, 95])
    achievable = 1000 / np.mean(elapsed)
    return {
        "process_ms_p50": round(float(p50), 1),
        "process_ms_p95": round(float(p95), 1),
        "achievable_fps": round(float(achievable), 1),
        "fps_headroom": round(float(achievable / fps), 1),
        "machine": machine(),
    }


def machine() -> str:
    cpu = platform.processor()
    try:
        if sys.platform == "win32":
            import winreg

            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
        elif sys.platform == "linux":
            lines = Path("/proc/cpuinfo").read_text().splitlines()
            cpu = next(line for line in lines if line.startswith("model name")).split(":")[1]
    except (OSError, StopIteration):
        pass
    return f"{cpu.strip()}, {platform.system()} {platform.release()}, Python {platform.python_version()}"


HEADER = [
    "scenario", "counted / true", "missed", "false", "double",
    "belt speed error", "wrong moving/stopped", "object speed error",
]


def table_row(score: dict) -> list[str]:
    def speed(kind: str) -> str:
        if score[f"{kind}_mae_mm_s"] is None:
            return "-"
        return f"{score[f'{kind}_mae_mm_s']:.1f} mm/s ({score[f'{kind}_mae_pct']:.1f}%)"

    return [
        score["scenario"],
        f"{score['count']} / {score['truth']}",
        str(score["missed"]),
        str(score["false"]),
        str(score["double"]),
        speed("belt"),
        f"{score['state_wrong_s']:.1f} s of {score['seconds']:.0f} s",
        speed("object"),
    ]


def text_table(scores: list[dict]) -> str:
    rows = [HEADER, *map(table_row, scores)]
    widths = [max(map(len, column)) for column in zip(*rows)]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    rule = "-" * max(map(len, lines))
    return "\n".join([lines[0], rule, *lines[1:-1], rule, lines[-1]])


def speed_line(timing: dict) -> str:
    return (
        f"{timing['process_ms_p50']} ms per frame (median), {timing['process_ms_p95']} ms (95th "
        f"percentile): {timing['achievable_fps']} fps, {timing['fps_headroom']}x real time"
    )


def markdown_report(scores: list[dict], timing: dict | None) -> str:
    rows = [table_row(s) for s in scores]
    rows[-1] = [f"**{cell}**" for cell in rows[-1]]
    table = ["| " + " | ".join(row) + " |" for row in [HEADER, *rows]]
    table.insert(1, "|---" + "|--:" * (len(HEADER) - 1) + "|")
    parts = [
        "# Benchmark",
        "Generated by `python -m bench.evaluate --plot`; do not edit by hand.",
        "**The footage is rendered, not filmed.** That is what makes the truth exact: every "
        "object's position and speed is known in every frame. It tests the method; it does not "
        "replace a trial on the real camera.",
        "\n".join(table),
    ]
    if timing:
        parts.append(f"**Processing:** {speed_line(timing)}, at 1280x720 on {timing['machine']}.")
    parts.append("![Belt speed, measured against truth](belt_speed.png)")
    parts.append(
        "How to read it:\n\n"
        f"- **Missed, false, double** come from matching each count to a real crossing within "
        f"{COUNT_TOLERANCE_S:g} s, so errors that cancel in the total still show.\n"
        f"- **Speed errors** are mean absolute errors; percentages are of the nominal "
        f"{NOMINAL_SPEED:g} mm/s. Belt speed is scored while the belt moves, after the first "
        f"{WARM_UP_S:g} s; object speed for every measured object wholly inside the zone.\n"
        f"- **Wrong moving/stopped** is time spent reporting the wrong one, outside "
        f"{GRACE_S:g} s of a real change."
    )
    return "\n\n".join(parts) + "\n"


def draw_plot(scenario: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    truth = load_truth(scenario)
    results, _ = run(scenario)
    counted = []
    for result in results:
        speeds = {o.id: o.speed_mm_s for o in result.objects}
        for event in result.events:
            if event.kind is EventKind.COUNT and speeds.get(event.object_id) is not None:
                counted.append((event.t, speeds[event.object_id]))

    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
    t = [f["t"] for f in truth["frames"]]
    ax.plot(t, [f["belt_speed_mm_s"] for f in truth["frames"]], color="#c9c9c9", lw=6,
            solid_capstyle="round", label="Belt, true speed")
    ax.plot([r.t for r in results], [r.belt_speed_mm_s for r in results], color="#257de0", lw=1.8,
            label="Belt, measured")
    ax.scatter(*zip(*counted) if counted else ([], []), s=46, color="#f47230", edgecolor="white",
               linewidth=1.2, zorder=3, label="Each object, measured as it was counted")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(bottom=-8)
    ax.set_xlabel("seconds", color=muted)
    ax.set_title("Belt and object speed in the demo clip, mm/s", loc="left", color=ink,
                 fontsize=13, fontweight="bold", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False,
              labelcolor=muted, handlelength=1.6, columnspacing=1.8)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=muted)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(PLOT, facecolor="white")


def main(argv: list[str] | None = None) -> int:
    available = sorted(p.name.removesuffix(".truth.json") for p in SAMPLES.glob("*.truth.json"))
    parser = argparse.ArgumentParser(prog="bench.evaluate", description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", nargs="+", choices=available, metavar="NAME",
                        help=f"print only these, write nothing ({', '.join(available)})")
    parser.add_argument("--plot", action="store_true", help=f"draw {PLOT.relative_to(ROOT)}")
    args = parser.parse_args(argv)
    if not available:
        print(f"no scenarios in {SAMPLES}", file=sys.stderr)
        return 2
    scenarios = args.scenario or available

    workers = min(len(scenarios), max(1, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=keep_pace) as pool:
        scores = list(pool.map(evaluate, scenarios))
    rows = [s.to_dict() for s in [*scores, pooled(scores)]]
    print(text_table(rows))

    # Alone, after the pool has gone: contention would distort the timing.
    keep_pace()
    timing = measure_speed("demo") if "demo" in scenarios else None
    if timing:
        print(f"\n{speed_line(timing)}\n{timing['machine']}")
    if args.plot:
        draw_plot("demo")
    if not args.scenario:
        RESULTS.write_text(
            json.dumps({"scenarios": rows[:-1], "overall": rows[-1], "timing": timing}, indent=2) + "\n",
            encoding="utf-8",
        )
        REPORT.write_text(markdown_report(rows, timing), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
