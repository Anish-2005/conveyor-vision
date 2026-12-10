import itertools
import threading
import time

import cv2
import numpy as np
import pytest

from conveyor import sources
from conveyor.sources import LiveSource, open_source

from .conftest import CLIP_FPS, CLIP_FRAMES, CLIP_SIZE


def test_file_yields_every_frame_with_its_time(clip):
    with open_source(str(clip), realtime=False) as source:
        assert (source.fps, source.size, source.is_live) == (CLIP_FPS, CLIP_SIZE, False)
        frames = list(source)
    assert [i for i, _, _ in frames] == list(range(CLIP_FRAMES))
    assert [t for _, t, _ in frames] == pytest.approx([i / CLIP_FPS for i in range(CLIP_FRAMES)])
    assert frames[-1][2].mean() > frames[0][2].mean() + 100


def test_paced_file_plays_at_its_own_speed(clip):
    start = time.perf_counter()
    with open_source(str(clip)) as source:
        assert len(list(source)) == CLIP_FRAMES
    # A busy machine may take longer; it must never play faster than it was filmed.
    assert time.perf_counter() - start > 0.9 * (CLIP_FRAMES - 1) / CLIP_FPS


def test_looped_file_keeps_time_moving_forward(clip):
    with open_source(str(clip), realtime=False, loop=True) as source:
        frames = list(itertools.islice(source, 2 * CLIP_FRAMES + 3))
    times = [t for _, t, _ in frames]
    assert np.all(np.diff(times) > 0)
    np.testing.assert_array_equal(frames[0][2], frames[CLIP_FRAMES][2])


def test_closing_ends_the_stream(clip):
    source = open_source(str(clip), realtime=False, loop=True)
    stream = iter(source)
    next(stream)
    source.close()
    assert list(stream) == []


def test_missing_file_is_reported():
    with pytest.raises(FileNotFoundError, match="nowhere.mp4"):
        open_source("nowhere.mp4")


class FakeCamera:
    """Delivers ten frames 10 ms apart, then loses the link. Every second open fails."""

    opened = 0

    def __init__(self, *_):
        FakeCamera.opened += 1
        self.left = 10 if FakeCamera.opened % 2 else 0

    def isOpened(self):
        return self.left > 0

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48}.get(prop, 0)

    def grab(self):
        time.sleep(0.01)
        self.left -= 1
        return self.left >= 0

    def retrieve(self):
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        self.left = 0


@pytest.fixture
def camera(monkeypatch):
    FakeCamera.opened = 0
    monkeypatch.setattr(sources.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(sources, "BACKOFF_S", (0.01, 0.05))
    with LiveSource("rtsp://user:secret@camera/1") as source:
        yield source


def test_live_source_reconnects(camera):
    assert (camera.is_live, camera.fps, camera.size) == (True, sources.DEFAULT_FPS, (64, 48))
    frames = list(itertools.islice(camera, 25))
    assert FakeCamera.opened >= 5
    assert np.all(np.diff([i for i, _, _ in frames]) > 0)
    assert np.all(np.diff([t for _, t, _ in frames]) > 0)


def test_slow_consumer_gets_the_newest_frame(camera):
    stream = iter(camera)
    first, _, _ = next(stream)
    time.sleep(0.2)
    second, t, _ = next(stream)
    assert second - first > 5
    assert time.perf_counter() - camera._start - t < 0.1


def test_closing_wakes_a_waiting_consumer(camera):
    consumer = threading.Thread(target=lambda: list(camera))
    consumer.start()
    camera.close()
    consumer.join(timeout=1)
    assert not consumer.is_alive()


def test_credentials_stay_out_of_the_log(camera):
    assert "secret" not in camera._name


def test_unevenly_spaced_frames_keep_their_own_times(clip, monkeypatch):
    """Phones record at a varying rate; counting frames would give the wrong speeds."""
    stamps = [0, 33, 100, 133, 250]

    class Phone:
        def __init__(self):
            self.frame = -1

        def isOpened(self):  # noqa: N802
            return True

        def read(self):
            self.frame += 1
            return self.frame < len(stamps), np.zeros((4, 4, 3), np.uint8)

        def get(self, prop):
            return stamps[self.frame] if prop == cv2.CAP_PROP_POS_MSEC else 25

        def release(self):
            pass

    monkeypatch.setattr(sources.cv2, "VideoCapture", lambda path: Phone())
    with open_source(str(clip), realtime=False) as source:
        assert [t for _, t, _ in source] == pytest.approx([s / 1000 for s in stamps])
