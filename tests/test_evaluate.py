import pytest

pytest.importorskip("conveyor.pipeline")

from bench.evaluate import score_crossings  # noqa: E402


@pytest.mark.parametrize("events, missed, false, double", [
    ([1.1, 4.9, 8.0], 0, 0, 0),
    ([1.1, 8.0], 1, 0, 0),
    ([1.1, 1.3, 5.0, 8.0], 0, 0, 1),
    ([1.1, 3.0, 5.0, 8.0], 0, 1, 0),
    ([3.0, 5.0, 8.0], 1, 1, 0),  # the total is right, the counts are not
    ([], 3, 0, 0),
])
def test_score_crossings(events, missed, false, double):
    assert score_crossings(events, [1.0, 5.0, 8.0]) == (missed, false, double)


def test_two_objects_crossing_together_need_two_counts():
    assert score_crossings([2.0, 2.0], [2.0, 2.0]) == (0, 0, 0)
    assert score_crossings([2.0], [2.0, 2.0]) == (1, 0, 0)
