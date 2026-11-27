# Latents and training

The release recipe follows the saved configuration of the NTU14K step-3000 experiment. It does not start from the public pose-control adapter: the rank-64 LoRA is initialized on the 19B dev base and trained on paired body-keypoint/RGB videos.

## Latent cache

`rbi.cache` invokes the included LTX preprocessing scripts. It first checks paired dimensions, frame counts, and frame rates. Paths must be relative to `dataset.json` and stay inside its directory. The production cache uses the **distilled** model VAE/text projection, the Gemma encoder, and the fixed prompt in `rbi.common.PROMPT`.

Buckets are written as **width × height × frames**:

```text
480×832×33, 480×832×49, 480×832×65,
480×832×81, 480×832×97, 480×832×121
```

The backend chooses the longest compatible bucket no longer than the source clip and takes the leading frames. RGB and reference use the same bucket selection and center-resize/crop transform. This differs from inference's repeated-tail padding: training truncates to a bucket, inference preserves duration.

The cache contains `latents/`, `reference_latents/`, and `conditions/` with matching relative `.pt` filenames. `--decode` adds RGB and JKP VAE reconstructions for visual review. `--smoke` restricts caching to 33 frames; it is only for the short test. Caption embeddings are cached per clip even though this recipe uses the same caption for every clip.

Keep each data/configuration version in a separate output cache. The backend can skip existing files when resuming an identical interrupted run; it cannot safely infer that arbitrary edited input videos still match old latents. Do not reuse a cache after replacing data or model files.

## Fine-tuning

The YAML preserves rank/alpha 64, zero LoRA dropout, attention and feed-forward target modules, AdamW, learning rate 0.0002, linear scheduling, 3,000 steps, BF16, gradient checkpointing, batch size 1, accumulation 4, gradient clipping at 1, and shifted-logit-normal timestep sampling. First-frame conditioning probability is zero and reference downscale factor is one.

The release wrapper defaults to one GPU. For a multi-GPU run, prepare a resolved configuration then use the included backend script:

```bash
python -m rbi.train --latents outputs/ntu14k/latents \
  --output outputs/distributed-run --write-config-only
accelerate launch --num_processes 4 \
  vendor/ltx/ltx-trainer/scripts/train.py \
  outputs/distributed-run/resolved-config.yaml
```

Configure Accelerate/FSDP for your hardware before launching. Multi-GPU execution is exposed by the backend but was not exercised by the release smoke tests. Effective batch size changes with GPU count; matching that is part of reproducing a full run.

The original run generated validation videos every 250 steps with 30 dev-model inference steps, guidance 4, STG block 29 / scale 1 / mode `stg_v`, seed 42, 480×832×81, 30 fps, and no audio. Its reference clips were NTU IDs `S001C001P001R001A007_rgb`, `S001C001P001R001A026_rgb`, and `S001C001P001R002A059_rgb`. The release wrapper disables these extra generations and WandB by default. This changes monitoring, not the optimization recipe.

## Checkpoints and resume

The final adapter is written as `checkpoints/lora_weights_step_03000.safetensors` with `reference_downscale_factor=1`. For a custom adapter, point the local model manifest's `adapter` entry at that file.

The original configuration saves only minimal optimizer state. That is **not an exact optimizer resume**. For a new run that must resume exactly, set `checkpoints.save_training_state: full` before starting. To resume through the backend, set `model.load_checkpoint` to the adapter and retain its matching training-state file; use the resolved YAML with `vendor/ltx/ltx-trainer/scripts/train.py`. The release wrapper itself requires a new, empty output directory.

A release patch deduplicates checkpoint paths before retention cleanup. Without it, the interval save and final save at the same step could delete the final adapter when keeping only one checkpoint. The regression test and actual three-step run exercise this case.

The supplied NTU14K checkpoint was not retrained for this release. The smoke test verifies encoding, a forward/backward optimization path, saving, and reloading; it is not a reproduction of full training quality or benchmark scores.
