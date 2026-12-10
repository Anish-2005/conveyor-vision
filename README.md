# Conveyor Vision

One CCTV camera, slightly off-angle, watching a conveyor belt. Three numbers for the plant manager, live:

1. **Objects passed**
2. **Speed of each object**
3. **Speed of the belt itself**

![The live dashboard](docs/dashboard.jpg)

▶ **[Watch it run](docs/demo.mp4)** (80 seconds, recorded live)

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
| Separate | Splits objects that touch, at notches in the outline and seams between them | [separate.py](conveyor/separate.py) |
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
| Tall objects look too fast | Their tops are nearer the camera. Nothing outruns the belt it rides on, so each object's own ride calibrates the effect away |
| Dirt and stains on the belt | Detection adapts to how grubby the belt is, and only counts what the belt has demonstrably carried in |
| Weave too fine for the camera | When the belt reading is physically impossible, the objects on it decide instead |
| Camera drops frames | Speeds use capture time, never frame counts |

## Results

Eleven clips, six minutes, 179 objects, each clip built around one difficulty:

| | |
|---|---|
| Demo clip (all difficulties in one) | **36 of 36** counted, none missed, none extra |
| All eleven clips | **173 of 179** found, 6 missed, 5 counted that should not have been |
| Belt speed | within **0.8 %** on average |
| Speed of each object | within **1.6 %** on average |
| Processing | **21 ms** a frame on a laptop: 44 fps, against 25 from the camera |

![Belt speed, measured against truth](docs/belt_speed.png)

Most misses are in one clip where *every* object touches another, including identical boxes side by side. Full table:
[docs/benchmark.md](docs/benchmark.md).

**The test footage is rendered, not filmed**: a recreation of the line in which the true count and speeds are known
exactly for every frame. The system was tuned on three of the clips (`demo`, `touching`, `uneven`); the other eight were
only used to check it. Reproduce with `python -m sim.render --all` and `python -m bench.evaluate`.

### On a real belt

Two clips of steel bolts on a real conveyor, counted by eye first and then by the system:

| Clip | By eye | System |
|---|--:|--:|
| `bolt-detection.mp4`, 30 s | 6 | **6** |
| `bolt-multi-size-detection.mp4`, 98 s | 17 | **17** |

▶ **[Watch the 30-second test](docs/real-belt.mp4)**. Footage by Intel, from
[intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); outlines and numbers added.

It was worth doing. The first try found 1 bolt of 6: the belt's weave is too fine for the camera and aliases, as wagon
wheels do on film, so the belt seemed to stand still. Two rules fixed it: nothing outruns the belt it rides on, and no
real belt changes speed in an instant. These clips do not say how big the belt is, so the speeds shown are estimates.
They are easy in other ways: one object at a time, seen from straight above.

## Limits

- The speed is only as accurate as the tape measure used for calibration: 1 % wrong there is 1 % wrong here.
- A belt with no visible texture at all gives nothing to correlate. The system then falls back to the objects' speed and
  shows low confidence.
- Objects stacked on top of each other look like one object from a single camera. So do identical boxes lying exactly
  flush side by side.
- A patch of light that happens to travel along at the speed of the belt can be mistaken for an object.
- Tested on two short clips of a real belt, not yet on a working factory line.

## Layout

```
conveyor/   the system: vision core, dashboard, calibration
sim/        renders the test footage and its exact ground truth
bench/      measures accuracy against that ground truth
tests/      end-to-end tests on small scenes, independent of sim/
tools/      records the live dashboard to video
```
