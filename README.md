# Conveyor Vision

One CCTV camera, slightly off-angle, watching a conveyor belt. Three numbers for the plant manager, live:

1. **Objects passed**
2. **Speed of each object**
3. **Speed of the belt itself**

![The live dashboard](docs/dashboard.png)

No GPU, no training data and no markers on the belt. It runs on an ordinary plant PC.

## Run it

```bash
pip install -e ".[demo]"
python -m conveyor run --source samples/demo.mp4
```

Open <http://127.0.0.1:8000>.

**On your own camera or phone video**, mark the belt once, then run:

```bash
python -m conveyor calibrate --source rtsp://camera/stream --length-mm 1200 --width-mm 400 --out configs/line2.yaml
python -m conveyor run --config configs/line2.yaml --source rtsp://camera/stream
```

`--source` takes a video file, a webcam number (`0`) or an RTSP/HTTP address. For calibration, click the four corners of
any stretch of belt whose length and width you have measured with a tape.

## How it works

```
camera ─► top-down view ─► belt speed ─┐
           (mm, no          (from the  ├─► follow objects ─► count at the line ─► dashboard
          perspective)       rubber)   │    (belt = odometer)
                └──────► find objects ─┘
```

| Step | What it does | Code |
|---|---|---|
| Flatten | Four clicked points turn the angled picture into a top-down view in millimetres | [geometry.py](conveyor/geometry.py) |
| Belt speed | Correlates the rubber's own texture between frames, with objects masked out | [belt.py](conveyor/belt.py) |
| Find objects | Anything that does not look like belt once the current lighting is divided out | [detect.py](conveyor/detect.py) |
| Follow and count | Predicts each object from the belt's travel; counts it once as it crosses the line | [track.py](conveyor/track.py) |
| Audit | Builds the "unrolled belt": one undistorted picture of everything that was counted | [linescan.py](conveyor/linescan.py) |

Two ideas carry most of the weight:

- **The belt is measured, not inferred from objects.** That is why an empty belt still shows a speed, and why a jammed
  object stands out: the belt says 250 mm/s, the object says 0.
- **The belt is the odometer.** In belt coordinates a riding object does not move at all, so following it through a
  slow-down, a full stop or a passing hand is easy.

## What really happens on a line

| Problem | How it is handled |
|---|---|
| Objects touching | A single box or can casts a convex outline, so a notch means two. Flush neighbours are split at the seam between them |
| Uneven spacing | Nothing assumes a rhythm; every object is tracked on its own |
| Belt slows or stops | The belt model only learns where there is no object, so a parked object never fades into the background, and one resting on the line is counted once |
| Changing light | Visible belt acts as the light meter: dimming, flicker and sunbeams are divided out before detection |
| Object jams or slips | Its speed is compared with the belt's, and an alert is raised |
| Off-angle view of tall objects | Position is taken where the object meets the belt, the one part of the outline perspective does not shift |
| Camera drops frames | Speeds use capture time, never frame counts |

## Results

See [docs/benchmark.md](docs/benchmark.md). The test footage is a rendered recreation of the line, so the true count and
speeds are known exactly for every frame. Reproduce it with `python -m sim.render --all` and `python -m bench.evaluate`.

## Limits

- The speed is only as accurate as the tape measure used for calibration: 1 % wrong there is 1 % wrong here.
- A belt with no visible texture at all gives nothing to correlate. The system then falls back to the objects' speed and
  shows low confidence.
- Objects stacked on top of each other look like one object from a single camera.
- Not yet tested on a real factory line. The rendered footage is realistic, but it is not a substitute for that.

## Layout

```
conveyor/   the system: vision core, dashboard, calibration
sim/        renders the test footage and its exact ground truth
bench/      measures accuracy against that ground truth
tests/      end-to-end tests on small scenes, independent of sim/
tools/      records the live dashboard to video
```
