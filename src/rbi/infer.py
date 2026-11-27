"""Generate RGB from a keypoint video using the paper's stage-one pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import time
from fractions import Fraction
from pathlib import Path

from .common import PROMPT, ceil_frames, probe, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", type=Path, default=Path("checkpoints/models.json"))
    p.add_argument("--width", type=int, default=256, help="Actual output width; multiple of 32")
    p.add_argument("--height", type=int, default=416, help="Actual output height; multiple of 32")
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
    if args.width < 32 or args.height < 32 or args.width % 32 or args.height % 32:
        p.error("Output dimensions must be positive multiples of 32")
    if args.output.exists():
        p.error("Output already exists; choose a new output path")
    if args.max_frames is not None and args.max_frames < 1:
        p.error("--max-frames must be positive")
    meta = probe(args.input)
    frames = min(meta["frames"], args.max_frames or meta["frames"])
    padded = ceil_frames(frames)
    models = json.loads(args.models.read_text())
    for key in ("inference", "gemma", "adapter"):
        if not Path(models[key]).exists():
            p.error(f"Missing {key}: {models[key]}; run python -m rbi.download")
    import av
    import torch
    from ltx_core.model.video_vae import TilingConfig
    from ltx_pipelines.utils.types import OffloadMode

    from .pipeline import PoseICLoraVideoOnlyPipeline

    if not torch.cuda.is_available():
        p.error("CUDA GPU required for this release recipe")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.monotonic()
    pipeline = PoseICLoraVideoOnlyPipeline(
        distilled_checkpoint_path=models["inference"],
        gemma_root=models["gemma"],
        lora_path=models["adapter"],
        offload_mode=OffloadMode(args.offload),
    )
    chunks = pipeline(
        args.input,
        PROMPT,
        args.seed,
        height=args.height * 2,
        width=args.width * 2,
        num_frames=padded,
        reference_frame_cap=frames,
        frame_rate=float(Fraction(meta["fps"])),
        tiling_config=TilingConfig.default() if args.vae_tiling else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.stem + ".partial.mp4")
    # Preserve fractional frame rates and discard only the repeated padding tail.
    written = 0
    try:
        with av.open(str(temp), "w") as container:
            stream = container.add_stream("libx264", rate=Fraction(meta["fps"]))
            stream.width, stream.height = args.width, args.height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18"}
            for chunk in chunks:
                for array in chunk.cpu().numpy():
                    if written >= frames:
                        break
                    for packet in stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")):
                        container.mux(packet)
                    written += 1
            for packet in stream.encode():
                container.mux(packet)
        if written != frames:
            raise RuntimeError(f"Decoder produced {written} frames, expected {frames}")
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    write_json(
        args.output.with_suffix(".json"),
        {
            "input": str(args.input.resolve()),
            "input_sha256": sha256(args.input),
            "input_metadata": meta,
            "output_metadata": probe(args.output),
            "seed": args.seed,
            "prompt": PROMPT,
            "padded_frames": padded,
            "stage": 1,
            "audio": False,
            "models": models,
            "adapter_sha256": sha256(Path(models["adapter"])),
            "offload": args.offload,
            "vae_tiling": args.vae_tiling,
            "seconds": time.monotonic() - start,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        },
    )
    print(args.output)


if __name__ == "__main__":
    main()
