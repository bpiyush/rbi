"""Small dependency-free helpers shared by release commands."""

from __future__ import annotations

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

PROMPT = (
    "Observe the provided body keypoints and imagine a person(s) naturally "
    "performing the depicted movement. Full body visible, bright lightning, static camera."
)
BUCKETS = (33, 49, 65, 81, 97, 121)
ROOT = Path(__file__).resolve().parents[2]


def ceil_frames(count: int) -> int:
    if count < 1:
        raise ValueError("Video must contain at least one frame")
    return ((count - 1 + 7) // 8) * 8 + 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def probe(path: Path) -> dict:
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(path),
            ],
            text=True,
        )
    )["streams"][0]
    result = {k: int(data[k]) for k in ("width", "height")}
    result.update(frames=int(data["nb_read_frames"]), fps=str(Fraction(data["avg_frame_rate"])))
    if result["frames"] < 1 or Fraction(result["fps"]) <= 0:
        raise ValueError(f"Empty video or invalid frame rate: {path}")
    return result


def backend_script(name: str) -> Path:
    path = ROOT / "vendor/ltx/ltx-trainer/scripts" / name
    if not path.is_file():
        raise FileNotFoundError("Run from an editable repository installation; see README.md")
    return path


def pad_reference_frames(frames, count: int, source_cap: int | None = None):
    """Repeat the retained final frame, never condition on frames beyond an explicit cap."""
    if count < 1 or (source_cap is not None and source_cap < 1):
        raise ValueError("Frame counts must be positive")
    frames = list(frames[:source_cap]) if source_cap is not None else list(frames)
    if not frames:
        raise ValueError("No reference frames decoded")
    return frames[:count] + [frames[-1]] * max(0, count - len(frames))
