"""Public Python API for stage-one JKP-to-RGB generation."""

from __future__ import annotations

import json
import logging
import time
from fractions import Fraction
from pathlib import Path

from .common import PROMPT, ceil_frames, probe, sha256, write_json


def generate(
    input_video: str | Path,
    *,
    output: str | Path,
    models: str | Path = "checkpoints/models.json",
    width: int = 256,
    height: int = 416,
    seed: int = 42,
    max_frames: int | None = None,
    offload: str = "none",
    vae_tiling: bool = True,
) -> Path:
    """Generate and save RGB video; return its path and write metadata beside it.

    Run ``python -m rbi.download`` once to create the local model manifest.
    Width/height describe the saved output, not the internal two-stage canvas.
    Each call loads the pipeline; use rbi.pipeline directly to reuse model blocks.
    """
    input_video, output = Path(input_video), Path(output)
    if offload not in ("none", "cpu", "disk"):
        raise ValueError("offload must be 'none', 'cpu', or 'disk'")
    if width < 32 or height < 32 or width % 32 or height % 32:
        raise ValueError("Output dimensions must be positive multiples of 32")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    meta = probe(input_video)
    frames = min(meta["frames"], max_frames or meta["frames"])
    padded = ceil_frames(frames)
    model_paths = json.loads(Path(models).read_text())
    for key in ("inference", "gemma", "adapter"):
        if not Path(model_paths[key]).exists():
            raise FileNotFoundError(f"Missing {key}: {model_paths[key]}; run python -m rbi.download")
    import av
    import torch
    from ltx_core.model.video_vae import TilingConfig
    from ltx_pipelines.utils.types import OffloadMode

    from .pipeline import PoseICLoraVideoOnlyPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this release recipe")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.monotonic()
    pipeline = PoseICLoraVideoOnlyPipeline(
        distilled_checkpoint_path=model_paths["inference"],
        gemma_root=model_paths["gemma"],
        lora_path=model_paths["adapter"],
        offload_mode=OffloadMode(offload),
    )
    chunks = pipeline(
        input_video,
        PROMPT,
        seed,
        height=height * 2,
        width=width * 2,
        num_frames=padded,
        reference_frame_cap=frames,
        frame_rate=float(Fraction(meta["fps"])),
        tiling_config=TilingConfig.default() if vae_tiling else None,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem + ".partial.mp4")
    # Preserve fractional frame rates and discard only the repeated padding tail.
    written = 0
    try:
        with av.open(str(temp), "w") as container:
            stream = container.add_stream("libx264", rate=Fraction(meta["fps"]))
            stream.width, stream.height = width, height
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
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    write_json(
        output.with_suffix(".json"),
        {
            "input": str(input_video.resolve()),
            "input_sha256": sha256(input_video),
            "input_metadata": meta,
            "output_metadata": probe(output),
            "seed": seed,
            "prompt": PROMPT,
            "padded_frames": padded,
            "stage": 1,
            "audio": False,
            "models": model_paths,
            "adapter_sha256": sha256(Path(model_paths["adapter"])),
            "offload": offload,
            "vae_tiling": vae_tiling,
            "seconds": time.monotonic() - start,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_cuda_gib": torch.cuda.max_memory_allocated() / 2**30,
        },
    )
    return output
