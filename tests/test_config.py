from conveyor.config import Calibration, Config, load_config, save_config


def test_round_trip(tmp_path):
    path = tmp_path / "camera.yaml"
    config = Config(
        Calibration([[1, 2], [30, 4], [28, 20], [3, 19.5]], 1200, 400, [1280, 720]),
        source="rtsp://camera/1",
        count_line_mm=700,
        extra={"note": "kept"},
    )
    save_config(config, path)
    assert load_config(path) == config


def test_count_line_defaults_to_sixty_percent():
    calibration = Calibration([[0, 0], [1, 0], [1, 1], [0, 1]], 1000, 400, [640, 480])
    assert Config(calibration).line_mm == 600
