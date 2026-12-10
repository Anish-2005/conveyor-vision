"""Render the scripted scenarios to CCTV-looking clips with exact ground truth.

    python -m sim.render demo            one scenario
    python -m sim.render --all           every scenario
    python -m sim.render demo --preview  fast, low sample count
    python -m sim.render demo --still 12.5 --out frame.png
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import imageio_ffmpeg
import numba
import numpy as np
import yaml

from . import tracer
from .plant import (
    CAMERA,
    COUNT_LINE_MM,
    FPS,
    HEIGHT,
    IMAGE_POINTS,
    LENGTH_MM,
    PRINCIPAL,
    WIDTH,
    WIDTH_MM,
    static_boxes,
    static_capsules,
    worker_body,
)
from .scenarios import KINDS, SCENARIOS, Scenario, check, simulate

ROOT = Path(__file__).parent.parent
SAMPLES = ROOT / "samples"
EXPOSURE_S = 0.012
FULL, PREVIEW = 6, 3  # samples per pixel
CLIP_CLOCK = datetime(2026, 12, 10, 14, 2, 7)


# ------------------------------------------------------------------ renderer
class Renderer:
    """One clip: traces the empty plant and the belt strip up front, then composes frames."""

    STRIP_SCALE = 1.25  # belt texture, pixels per mm

    def __init__(self, sc: Scenario, spp: int):
        self.spp = spp
        self.cam = np.array(
            [CAMERA.position, CAMERA.right, CAMERA.up, CAMERA.forward, [CAMERA.focal, *PRINCIPAL]], dtype=np.float64
        )
        rods = static_capsules() + (worker_body() if sc.has_worker else [])
        self.plant = tracer.trace_plant(
            self.cam, (WIDTH, HEIGHT), np.array(static_boxes(), float), np.array(rods, float), 24
        )
        travel = float(sc.belt.travel.max())
        self.strip_x0 = -travel - 900
        self.strip = tracer.belt_strip(self.strip_x0, travel + 3000, self.STRIP_SCALE)
        self.cctv = tracer.Cctv(WIDTH, HEIGHT, sc.noise)

    def frame(self, f: dict) -> np.ndarray:
        """RGB picture of one simulated frame."""
        objects = np.zeros((len(f["objects"]), 15))
        for row, (it, x, v) in zip(objects, f["objects"]):
            k, a = KINDS[it.kind], np.radians(it.yaw)
            half = np.array([it.length, it.width, it.height]) / 2
            row[:] = [x, it.y, np.cos(a), np.sin(a), v, half[0], half[1], it.height, k.shape, k.material,
                      *it.colour, it.seed, float(half @ half)]  # fmt: skip
        rods = np.array(f["rods"], float).reshape(-1, 8)
        sun = np.array(f["sun"], float)
        linear = tracer.compose(
            self.cam, *self.plant, self.strip, self.strip_x0, self.STRIP_SCALE, f["travel"], f["belt_speed"], EXPOSURE_S,
            tracer.belt_shadows(objects, rods, sun[2] > 0.01), tracer.MAP_X0, tracer.MAP_Y0, tracer.MAP_SCALE,
            objects, rods, self._busy(objects, rods), np.array(f["lamps"], float), sun, f["i"], self.spp,
        )  # fmt: skip
        return self.cctv.develop(linear)

    @staticmethod
    def _busy(objects: np.ndarray, rods: np.ndarray) -> np.ndarray:
        """Mask of pixels that could show a moving object."""
        mask = np.zeros((HEIGHT, WIDTH), np.uint8)

        def mark(points):
            hull = cv2.convexHull(CAMERA.project(np.array(points)).astype(np.float32))
            cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 1)

        for o in objects:
            r = float(np.hypot(o[5], o[6])) + 6
            mark([(o[0] + sx * r, o[1] + sy * r, z) for sx in (-1, 1) for sy in (-1, 1) for z in (0, o[7] + 4)])
        for r in rods:
            ends = np.array([r[:3], r[4:7]])
            mark([e + r[3] * np.array(s) for e in ends for s in np.ndindex(2, 2, 2) for s in [np.array(s) * 2 - 1]])
        return cv2.dilate(mask, np.ones((5, 5), np.uint8))


# ------------------------------------------------------- recorder's caption
class Stamp:
    """Burned-in caption: small bitmap-style white text with a dark outline."""

    def __init__(self):
        from PIL import ImageFont

        self.font = ImageFont.load_default()
        for name in ("lucon.ttf", "consola.ttf"):
            try:
                self.font = ImageFont.truetype(name, 11)
                break
            except OSError:
                pass

    def draw(self, rgb: np.ndarray, frame: int, x: int = 22, y: int = 18) -> None:
        from PIL import Image, ImageDraw

        text = f"CAM 03  LINE 1  {CLIP_CLOCK + timedelta(seconds=frame / FPS):%d-%m-%Y %H:%M:%S}"
        mask = Image.new("L", (int(self.font.getlength(text)) + 6, 17), 0)
        ImageDraw.Draw(mask).text((3, 2), text, 255, font=self.font)
        m = cv2.resize((np.asarray(mask) > 110).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        patch = rgb[y : y + m.shape[0], x : x + m.shape[1]]
        patch[cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0] = 12
        patch[m > 0] = 236


# ------------------------------------------------------------------- output
def replace(tmp: Path, final: Path) -> None:
    """Atomic rename; retries while a reader still has the old file open."""
    for _ in range(240):
        try:
            return os.replace(tmp, final)
        except PermissionError:
            time.sleep(0.5)
    raise PermissionError(f"{final} stayed locked")


def truth(sc: Scenario, frames: list[dict], crossings: list[dict]) -> dict:
    out = []
    for f in frames:
        objects = [
            {
                "id": it.id, "x": round(x, 3), "y": round(it.y, 3), "z_height": it.height, "length": it.length,
                "width": it.width, "yaw_deg": it.yaw, "speed_mm_s": round(v, 3),
            }
            for it, x, v in f["objects"]
            if -200 <= x <= LENGTH_MM + 200
        ]  # fmt: skip
        out.append(
            {
                "i": f["i"], "t": round(f["t"], 4), "belt_speed_mm_s": round(f["belt_speed"], 3),
                "belt_travel_mm": round(f["travel"], 3), "light": round(float(np.mean(f["lamps"])), 4),
                "objects": objects,
            }
        )  # fmt: skip
    return {
        "scenario": sc.name, "fps": FPS, "width": WIDTH, "height": HEIGHT,
        "zone": {"length_mm": LENGTH_MM, "width_mm": WIDTH_MM}, "count_line_mm": COUNT_LINE_MM,
        "total_objects_crossed": len(crossings),
        "camera": {"position_mm": CAMERA.position.round(3).tolist(), "K": CAMERA.K.round(4).tolist()},
        "image_points": IMAGE_POINTS, "crossings": crossings, "frames": out,
    }  # fmt: skip


def write_config() -> None:
    """Only what belongs to this camera; everything else keeps the system's defaults."""
    data = {
        "name": "Line 1",
        "source": "samples/demo.mp4",
        "count_line_mm": COUNT_LINE_MM,
        "min_object_mm": 50,
        "calibration": {
            "image_points": IMAGE_POINTS, "length_mm": LENGTH_MM, "width_mm": WIDTH_MM, "image_size": [WIDTH, HEIGHT],
        },
    }  # fmt: skip
    final = ROOT / "configs" / "demo.yaml"
    final.parent.mkdir(exist_ok=True)
    tmp = final.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None), encoding="utf-8")
    replace(tmp, final)


def encoder(path: Path, bitrate_k: int) -> subprocess.Popen:
    return subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-threads", "4",
         "-b:v", f"{bitrate_k}k", "-maxrate", f"{bitrate_k * 5 // 4}k", "-bufsize", f"{bitrate_k * 2}k",
         "-g", "50", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE,
    )  # fmt: skip


def render_clip(sc: Scenario, spp: int) -> None:
    check(sc)
    frames, crossings = simulate(sc)
    SAMPLES.mkdir(exist_ok=True)
    tmp, tmp_truth = SAMPLES / f".{sc.name}.tmp.mp4", SAMPLES / f".{sc.name}.truth.tmp"
    start = time.time()
    renderer, stamp = Renderer(sc, spp), Stamp()
    enc = encoder(tmp, sc.bitrate_k)
    for f in frames:
        rgb = renderer.frame(f)
        stamp.draw(rgb, f["i"])
        enc.stdin.write(rgb)
        if f["i"] % 200 == 199:
            print(f"  {sc.name} {f['i'] + 1}/{len(frames)}  {f['i'] / (time.time() - start):.1f} fps", flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")
    tmp_truth.write_text(json.dumps(truth(sc, frames, crossings), separators=(",", ":")), encoding="utf-8")
    replace(tmp, SAMPLES / f"{sc.name}.mp4")
    replace(tmp_truth, SAMPLES / f"{sc.name}.truth.json")
    size = (SAMPLES / f"{sc.name}.mp4").stat().st_size / 1e6
    took = time.time() - start
    print(f"{sc.name}: {len(frames)} frames in {took:.0f} s, {size:.1f} MB, {len(crossings)} crossings", flush=True)


def render_stills(sc: Scenario, times: list[float], out: Path, spp: int) -> None:
    frames, _ = simulate(sc)
    renderer = Renderer(sc, spp)
    for t in times:
        f = frames[min(round(t * FPS), len(frames) - 1)]
        rgb = renderer.frame(f)
        Stamp().draw(rgb, f["i"])
        path = out.with_name(f"{out.stem}_{sc.name}_{f['i']:05d}.png")
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"  {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", nargs="*", help=" ".join(SCENARIOS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--preview", action="store_true", help="fewer samples per pixel")
    ap.add_argument("--still", type=float, nargs="+", metavar="T", help="render PNG stills at these times instead")
    ap.add_argument("--threads", type=int, default=max(1, numba.config.NUMBA_DEFAULT_NUM_THREADS - 3))
    ap.add_argument("--out", type=Path, default=Path("still.png"))
    args = ap.parse_args()
    names = list(SCENARIOS) if args.all else args.scenario
    if not names or set(names) - set(SCENARIOS):
        ap.error(f"choose from: {', '.join(SCENARIOS)} (or use --all)")
    spp = PREVIEW if args.preview else FULL
    numba.set_num_threads(args.threads)
    if not args.still:
        write_config()
    for name in names:
        if args.still:
            render_stills(SCENARIOS[name](), args.still, args.out, spp)
        else:
            render_clip(SCENARIOS[name](), spp)


if __name__ == "__main__":
    main()
