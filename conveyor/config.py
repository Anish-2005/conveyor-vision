"""Configuration: one YAML file per camera."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Calibration:
    """Four belt points in the image and the real rectangle they mark.

    Order: (x=0,y=0) upstream-near, (x=L,y=0) downstream-near,
    (x=L,y=W) downstream-far, (x=0,y=W) upstream-far.
    """

    image_points: list[list[float]]
    length_mm: float
    width_mm: float
    image_size: list[int]  # [width, height] the points were clicked on


@dataclass
class Config:
    calibration: Calibration
    source: str = ""
    name: str = "Line 1"
    count_line_mm: float | None = None  # default: 60 % of the zone length
    px_per_mm: float = 0.75  # bird's-eye resolution
    min_object_mm: float = 30.0  # smallest side that counts as an object
    max_speed_mm_s: float = 1500.0
    stop_speed_mm_s: float = 8.0  # below this the belt is "stopped"
    object_contrast: float = 1.0  # detection sensitivity multiplier (lower = more sensitive)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def line_mm(self) -> float:
        if self.count_line_mm is not None:
            return self.count_line_mm
        return 0.6 * self.calibration.length_mm


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cal = Calibration(**raw.pop("calibration"))
    known = set(Config.__dataclass_fields__) - {"calibration", "extra"}
    kwargs = {k: raw.pop(k) for k in list(raw) if k in known}
    return Config(calibration=cal, extra=raw, **kwargs)


def save_config(cfg: Config, path: str | Path) -> None:
    data = asdict(cfg)
    extra = data.pop("extra")
    data.update(extra)
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
