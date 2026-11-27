# Inference

The release implementation is `src/rbi/pipeline.py`, extracted from the audited Civo LTX-2 fork at `ddd887cd0eb8f6bb6a171c552a8da408ec311082`. It contains only the video-only, stage-one IC-LoRA path used for the released examples. The unused spatial upsampler and second-stage transformer are omitted.

`configs/models.json` records the published adapter checksum and pinned Hugging Face revisions. `rbi.download` writes a separate, ignored `checkpoints/models.json` with resolved local paths. Both kinds of manifest are JSON, but serve different purposes.

## Existing model files

Create a local path manifest with absolute paths:

```json
{
  "inference": "/path/to/ltx-2-19b-distilled.safetensors",
  "training": "/path/to/ltx-2-19b-dev.safetensors",
  "gemma": "/path/to/gemma-3-12b-it-qat-q4_0-unquantized",
  "adapter": "/path/to/rbi-ntu14k-step3000.safetensors",
  "dwpose": "/path/to/DWPose"
}
```

Only `inference`, `gemma`, and `adapter` are needed for generation. Pass `--models path/to/models.json`. The supplied adapter may also be a newly trained checkpoint, with the same rank/architecture and reference metadata.

To verify the published adapter while reusing large local base models:

```bash
python -m rbi.download --reuse-models checkpoints/models.json --output checkpoints/published
python -m rbi.infer input.mp4 --models checkpoints/published/models.json --output outputs/check.mp4
```

Reused base/Gemma paths are marked as reused in the manifest. Their file contents are not automatically asserted to match the pinned Hub revisions. The adapter is always SHA-256 verified against the audited step-3000 file.

## Geometry and time

The CLI dimensions refer to the **actual saved output**. The original two-stage API internally halves its requested width and height in stage one; the wrapper compensates for this explicitly. The release defaults to **480 × 832 (width × height)**, matching the NTU training canvas. Internally it requests 960 × 1664 so that stage one actually produces 480 × 832. Earlier evaluation runs and release smoke tests used 256 × 416; those measurements should not be confused with the full-resolution default.

The pose conditioner uses LTX's resize-and-center-crop. A different input aspect ratio may lose content near an edge. NTU's prepared input and default inference output are both 480 × 832. Use an appropriate landscape output size for a landscape multi-person input, and review the crop before interpreting the output.

The model needs `8k+1` frames. The wrapper repeats the last input frame to the next valid length and removes the repeated tail when writing the MP4. This preserves input duration and fractional frame rates. `--max-frames` explicitly truncates long clips; it is never implicitly set to 81.

VAE decoder tiling is enabled by default, matching the original evaluation pipeline. `--no-vae-tiling` changes that setting. Inference does not use the second upsampling stage or audio. The fixed training prompt is preserved verbatim, including “bright lightning”.

## Memory and reproducibility

The tested configuration is BF16, one H200 NVL, no offload. `--offload cpu` and `--offload disk` expose backend options but were not validated as low-memory recipes in this release. Larger canvases and longer clips increase memory. The reported allocation does not include every CUDA/driver allocation or CPU RAM.

For the checked 81-frame example, the extracted pipeline and the original Civo pipeline produced identical uint8 decoded pixels under the same seed, prompt, base files, adapter, and tiled decoder. This is a regression check on one configuration, not a guarantee of bitwise agreement across GPU types or library versions.

## Python API

The CLI and public API use the same generation function:

```python
from rbi import generate

output = generate(
    "assets/novel-motion/input.mp4",
    output="outputs/example.mp4",
    models="checkpoints/models.json",
    width=640,
    height=352,
    max_frames=81,
    seed=42,
)
```

The result is a `pathlib.Path` pointing to the MP4. A sibling JSON file records the input hash, model paths, adapter hash, frame counts, settings, and GPU measurements. Omit `max_frames` to retain the full input duration. `offload="none"` and `vae_tiling=True` match the validated recipe; see the limitations above before changing them. Each invocation loads the model and refuses to overwrite an existing output.
