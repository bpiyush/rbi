"""Encode paired RGB/JKP videos and captions into the LTX-2 training cache."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from .common import BUCKETS, backend_script, probe, sha256, write_json


def validate_pairs(rows, root=Path(".")):
    if not rows:
        raise ValueError("Dataset is empty")
    names = set()
    for row in rows:
        a, b = root / row["media_path"], root / row["reference_path"]
        if Path(row["media_path"]).is_absolute() or Path(row["reference_path"]).is_absolute():
            raise ValueError("Manifest paths must be relative to dataset.json")
        if not a.resolve().is_relative_to(root.resolve()) or not b.resolve().is_relative_to(root.resolve()):
            raise ValueError("Manifest paths must stay within the dataset directory")
        # The trainer preserves relative path structure; duplicate full paths would overwrite caches.
        if str(a.resolve()) in names:
            raise ValueError(f"Duplicate RGB path: {a}")
        names.add(str(a.resolve()))
        ma, mb = probe(a), probe(b)
        if ma != mb:
            raise ValueError(f"RGB/JKP alignment mismatch: {a}: {ma}; {b}: {mb}")
        if (ma["width"], ma["height"]) != (480, 832) or ma["frames"] < 33:
            raise ValueError(f"Expected 480×832 and ≥33 frames: {a}: {ma}")
        if Fraction(ma["fps"]) != 30:
            raise ValueError(f"NTU recipe requires 30 fps: {a}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", type=Path, default=Path("checkpoints/models.json"))
    p.add_argument("--decode", action="store_true", help="Also decode RGB and reference latents for review")
    p.add_argument("--smoke", action="store_true", help="33-frame bucket only; not the paper training recipe")
    args = p.parse_args()
    rows = json.loads(args.dataset.read_text())
    validate_pairs(rows, args.dataset.resolve().parent)
    models = json.loads(args.models.read_text())
    buckets = (33,) if args.smoke else BUCKETS
    cmd = [
        sys.executable,
        str(backend_script("process_dataset.py")),
        str(args.dataset.resolve()),
        "--output-dir",
        str(args.output.resolve()),
        "--model-path",
        models["inference"],
        "--text-encoder-path",
        models["gemma"],
        "--caption-column",
        "caption",
        "--video-column",
        "media_path",
        "--reference-column",
        "reference_path",
        "--reference-downscale-factor",
        "1",
        "--resolution-buckets",
        ";".join(f"480x832x{n}" for n in buckets),
        "--batch-size",
        "1",
        "--device",
        "cuda",
    ]
    if args.decode:
        cmd.append("--decode")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "recipe.json",
        {
            "dataset_sha256": sha256(args.dataset),
            "models": models,
            "buckets_width_height_frames": [[480, 832, n] for n in buckets],
            "command": cmd,
        },
    )
    subprocess.run(cmd, check=True)
    # Check all three components were written before declaring the stage successful.
    counts = {
        part: len(list((args.output / part).rglob("*.pt")))
        for part in ("latents", "reference_latents", "conditions")
    }
    if any(count != len(rows) for count in counts.values()):
        raise RuntimeError(f"Incomplete or stale cache: expected {len(rows)} each, found {counts}")
    write_json(args.output / "validation.json", {"expected": len(rows), "counts": counts})


if __name__ == "__main__":
    main()
