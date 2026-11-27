"""Export NTU split CSVs to the video JSONL format used by MLLM evaluation and SFT."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

SYSTEM = "You are a helpful and harmless assistant expert in analyzing videos."


def export(split, video_dir, output, suffix="_rgb", limit=None):
    rows = list(csv.DictReader(split.open()))
    labels = {}
    for row in rows:
        labels[row.get("class_id", row.get("action_id"))] = row.get("class_name", row.get("action"))
    choices = [labels[key] for key in sorted(labels)]
    prompt = (
        f"<video> Watch the video carefully and identify the human action being performed. "
        f"Select the single best matching action from the following {len(choices)} choices:\n\n"
        + "\n".join(choices)
    )
    records = []
    for row in rows[:limit]:
        stem = row["video_id"] if "video_id" in row else row["id"] + suffix
        if Path(stem).name != stem:
            raise ValueError(f"Video ID contains a directory: {stem}")
        path = video_dir / f"{stem}.mp4"
        if not path.is_file():
            raise FileNotFoundError(path)
        label = row.get("class_name", row.get("action"))
        records.append(
            {
                "id": stem,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": label},
                ],
                "videos": [str(path.resolve())],
            }
        )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in records))
    return len(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", required=True, type=Path)
    p.add_argument("--video-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--suffix", default="_rgb", help="Suffix for benchmark CSV IDs; ignored for training video_id"
    )
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    print(f"Wrote {export(args.split, args.video_dir, args.output, args.suffix, args.limit)} samples")


if __name__ == "__main__":
    main()
