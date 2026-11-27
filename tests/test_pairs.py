from pathlib import Path

import pytest

from rbi.cache import validate_pairs


def test_absolute_paths_cannot_escape_caption_cache(tmp_path):
    with pytest.raises(ValueError, match="relative"):
        validate_pairs([{"media_path": str(tmp_path / "rgb.mp4"), "reference_path": "jkp.mp4"}], tmp_path)


def test_relative_traversal_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="stay within"):
        validate_pairs([{"media_path": "../rgb.mp4", "reference_path": "jkp.mp4"}], tmp_path)


def test_misaligned_frame_counts_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "rbi.cache.probe",
        lambda p: {
            "width": 480,
            "height": 832,
            "fps": "30",
            "frames": 65 if Path(p).name == "rgb.mp4" else 64,
        },
    )
    with pytest.raises(ValueError, match="alignment"):
        validate_pairs([{"media_path": "rgb.mp4", "reference_path": "jkp.mp4"}], tmp_path)
