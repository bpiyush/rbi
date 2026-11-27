"""Generate RGB from a keypoint video using the paper's stage-one pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .api import generate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", type=Path, default=Path("checkpoints/models.json"))
    p.add_argument("--width", type=int, default=480, help="Actual output width; multiple of 32")
    p.add_argument("--height", type=int, default=832, help="Actual output height; multiple of 32")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-frames", type=int, help="Explicitly truncate input; default: use every frame")
    p.add_argument("--offload", choices=["none", "cpu", "disk"], default="none")
    p.add_argument(
        "--no-vae-tiling",
        dest="vae_tiling",
        action="store_false",
        default=True,
        help="Disable the paper recipe’s tiled VAE decoder",
    )
    args = p.parse_args()
    try:
        output = generate(
            args.input,
            output=args.output,
            models=args.models,
            width=args.width,
            height=args.height,
            seed=args.seed,
            max_frames=args.max_frames,
            offload=args.offload,
            vae_tiling=args.vae_tiling,
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        p.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
