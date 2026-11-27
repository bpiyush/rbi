import pytest

from rbi.common import ceil_frames
from rbi.geometry import bbox_area
from rbi.prepare import crop_boxes


def test_crop_includes_all_people_and_all_times():
    tight, crop = crop_boxes(
        [[[100, 100, 200, 300], [400, 100, 500, 300]], [], [[150, 150, 550, 350]]], 1000, 1000
    )
    assert tight[0] < 100 and tight[2] > 550
    assert crop[0] <= tight[0] and crop[3] >= tight[3]
    assert bbox_area(tight) / bbox_area(crop) == pytest.approx(0.65)


def test_clamping_and_missing_detections():
    _, crop = crop_boxes([[], [[0, 0, 100, 100]], []], 100, 100)
    assert crop == [0, 0, 100, 100]
    with pytest.raises(ValueError, match="No person"):
        crop_boxes([[], []], 100, 100)


@pytest.mark.parametrize("frames,expected", [(1, 1), (8, 9), (9, 9), (75, 81), (81, 81), (82, 89)])
def test_frame_padding(frames, expected):
    assert ceil_frames(frames) == expected


def test_empty_video_rejected():
    with pytest.raises(ValueError):
        ceil_frames(0)


def test_explicit_truncation_does_not_leak_future_frames_into_padding():
    from rbi.common import pad_reference_frames

    actual = pad_reference_frames(list(range(25)), count=17, source_cap=10)
    assert actual == list(range(10)) + [9] * 7
    assert pad_reference_frames([1, 2], 9) == [1] + [2] * 8
