# Simulated CCTV footage

The clips in `samples/` are **rendered, not filmed**. They recreate a belt seen by one slightly off-angle CCTV camera,
so that every number the system reports can be checked against exact ground truth, frame by frame.

    python -m sim.render demo                        # one scenario
    python -m sim.render --all                       # all of them
    python -m sim.render demo --preview              # quicker, rougher
    python -m sim.render demo --still 31 --out x.png # look at single frames

| file | what it does |
|---|---|
| `plant.py` | camera, machinery, calibration points |
| `scenarios.py` | what the belt, lights and objects do; the exact positions |
| `tracer.py` | ray tracer (numba, CPU) and the CCTV look: noise, soft lens, weak colour |
| `render.py` | writes `samples/*.mp4`, `samples/*.truth.json` and `configs/demo.yaml` |

`truth.json` holds, for every frame, the belt speed and travel plus the position and speed of each object at
mid-exposure, and the moment each object's centre crosses the count line. Needs `numba` on top of the main requirements;
the main system does not need this folder to run.

What it does not model: lens distortion, rolling shutter, objects falling over or rolling, and dirt on the lens.
