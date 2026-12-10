import cv2
import numpy as np
import pytest

from conveyor import calibrate
from conveyor.config import load_config

POINTS = "40,150 280,160 250,60 60,50"


def run(clip, out, *extra):
    return calibrate.main([
        "--source", str(clip), "--length-mm", "1200", "--width-mm", "400", "--out", str(out), *extra,
    ])


def test_headless(clip, tmp_path):
    out = tmp_path / "configs" / "cam.yaml"
    assert run(clip, out, "--points", POINTS, "--count-line-mm", "700") == 0
    config = load_config(out)
    assert config.calibration.image_points == [[40, 150], [280, 160], [250, 60], [60, 50]]
    assert config.calibration.image_size == [320, 180]
    assert (config.calibration.length_mm, config.calibration.width_mm) == (1200, 400)
    assert config.line_mm == 700
    assert config.source == str(clip)


def test_recalibrating_keeps_other_settings(clip, tmp_path):
    out = tmp_path / "cam.yaml"
    run(clip, out, "--points", POINTS)
    out.write_text(out.read_text().replace("min_object_mm: 30.0", "min_object_mm: 55.0"))
    run(clip, out, "--points", "41,150 280,160 250,60 60,50")
    config = load_config(out)
    assert config.min_object_mm == 55
    assert config.calibration.image_points[0] == [41, 150]


@pytest.mark.parametrize("points, reason", [
    ("40,150 250,60 280,160 60,50", "crosses itself"),
    ("40,150 160,155 280,160 60,50", "in a line"),
    ("40,150 280,160 60,50 100,120", "inside the others"),
    ("40,150 42,151 250,60 60,50", "on top of each other"),
    ("40,150 280,160", "exactly four"),
    ("here there", "expected"),
])
def test_bad_points_are_explained(clip, tmp_path, capsys, points, reason):
    with pytest.raises(SystemExit):
        run(clip, tmp_path / "cam.yaml", "--points", points)
    assert reason in capsys.readouterr().err


def test_missing_source(tmp_path, capsys):
    assert run("nowhere.mp4", tmp_path / "cam.yaml", "--points", POINTS) == 2
    assert "nowhere.mp4" in capsys.readouterr().err


def test_clicking_dragging_and_undoing():
    picker = calibrate.Picker(np.zeros((720, 1280, 3), np.uint8), 1200, 400, 720)
    assert picker.scale == 0.75

    def click(x, y, to=None):
        picker.on_mouse(cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
        if to:
            picker.on_mouse(cv2.EVENT_MOUSEMOVE, *to, 0, None)
        picker.on_mouse(cv2.EVENT_LBUTTONUP, *(to or (x, y)), 0, None)

    for at in [(150, 420), (810, 420), (600, 150), (300, 150)]:
        click(*at)
        assert picker.draw().shape == (540 + calibrate.PREVIEW_HEIGHT, 960, 3)
    assert picker.problem is None

    click(600, 150, to=(660, 165))
    np.testing.assert_allclose(picker.points[2], [880, 220])
    click(660, 165, to=(160, 300))
    assert picker.problem
    picker.draw()
