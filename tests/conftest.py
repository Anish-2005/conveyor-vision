import cv2
import numpy as np
import pytest

CLIP_FRAMES, CLIP_FPS, CLIP_SIZE = 12, 20, (320, 180)


@pytest.fixture(scope="session")
def clip(tmp_path_factory):
    """A short video whose frames get steadily brighter."""
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), CLIP_FPS, CLIP_SIZE)
    for i in range(CLIP_FRAMES):
        writer.write(np.full((CLIP_SIZE[1], CLIP_SIZE[0], 3), 20 + 15 * i, np.uint8))
    writer.release()
    return path
