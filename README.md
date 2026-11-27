# Recognition-by-Imagination

**A Generative Approach to Form-from-Motion**

Piyush Bagad · Makarand Tapaswi · Andrew Zisserman

[Project page](https://bpiyush.github.io/johansson/) · [Model](https://huggingface.co/bpiyush/RBI-LTX2-19B)

Turn Johansson keypoint videos into imagined RGB videos using an LTX-2 IC-LoRA adapter. This repository contains inference, the NTU RGB → keypoints → latents → fine-tuning pipeline, and the exact training split lists.

## Install

Linux, an NVIDIA CUDA GPU, Python 3.10, and FFmpeg are required for the model pipelines. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and make `ffmpeg` and `ffprobe` available on your PATH, then run from this repository:

```bash
uv sync --frozen --python 3.10 --extra gpu --extra dev
source .venv/bin/activate
```

The three LTX packages are included under `vendor/ltx` at the audited source revision. You do not need the original research repositories. The lockfile pins dependencies; the release commands are under `src/rbi`.

Tests were run on a **single NVIDIA H200 NVL** through Civo Slurm. Small stage-one inference examples used about 37 GiB peak allocated GPU memory; the three-step training smoke test used about 48 GiB. These are measured examples, not guaranteed minimum requirements for every clip. Full-length training buckets can require more memory. CPU inference and Mac model execution are not supported by this recipe.

## Generate RGB from keypoints

Download the adapter, distilled LTX-2 base, and Gemma text encoder. These are large model downloads; accept Gemma's terms and run `hf auth login` if access requires it.

```bash
python -m rbi.download
python scripts/download_example.py
python -m rbi.infer examples/two-people.mp4 --width 416 --height 256 \
  --max-frames 81 --output outputs/two-people.mp4
```

The example command uses a landscape canvas and an explicit 81-frame cap. For your own NTU inputs, `python -m rbi.infer keypoints.mp4 --output outputs/generated.mp4` uses the defaults below.

The default output is **256 × 416 at the input frame rate**, using seed 42, the distilled eight-step schedule, and stage one only. There is no audio. Every input frame is used; the model's temporary repeated-frame padding is removed from the saved video. Settings, hashes, dimensions, time, and GPU memory are saved beside each output in JSON.

```bash
# Explicitly limit a long clip for a first test.
python -m rbi.infer path/to/keypoints.mp4 \
  --max-frames 81 --output outputs/short.mp4

# Optional larger canvas; dimensions are the actual output size, multiples of 32.
python -m rbi.infer path/to/keypoints.mp4 \
  --width 480 --height 832 --output outputs/larger.mp4
```

The larger canvas is an option, not the paper's stage-one setting. The conditioner resizes and center-crops to the requested aspect ratio. See [the inference details](docs/inference.md) before changing geometry, precision, tiling, or offloading.

If the base weights already exist, reuse their paths through a model manifest; [the documentation](docs/inference.md) shows its format. `rbi.download --reuse-models checkpoints/models.json --output checkpoints/downloaded` still downloads and checksum-verifies the published adapter.

## Prepare training data

Obtain NTU RGB videos through the dataset's own access process. Keep the original filenames, for example `S001C001P001R001A006_rgb.mp4`. Original RGB videos are not included here.

```bash
python -m rbi.download --pose-only

# Start with three samples and inspect their crops/keypoints.
python -m rbi.prepare \
  --rgb-dir /path/to/NTU60/rgb \
  --split configs/splits/ntu-train14k.csv \
  --limit 3 --output review/preprocessing

python scripts/build_review.py
python scripts/review_server.py
# Open http://localhost:8010/review/
```

For each video, this writes a crop overlay, cropped RGB, letterboxed RGB, white body-keypoint video, and metadata. The fixed crop covers all detected people throughout the clip; the training canvas is **width 480 × height 832**. DWPose runs after cropping and letterboxing, with radius-6 white body dots and no faces, hands, bones, or temporal tracking. Frame count, rate, and alignment are checked. See [preprocessing](docs/preprocessing.md).

To prepare the full split, omit `--limit` and choose a new output directory such as `outputs/ntu14k`. Existing sample directories are never overwritten. Sharding and resumption are described in the preprocessing guide.

## Cache latents and fine-tune

```bash
# Adds the dev base used for training.
python -m rbi.download --training

# A small end-to-end check, including decoded latent reconstructions.
python -m rbi.cache review/preprocessing/dataset.json \
  --output review/latents --decode --smoke
python -m rbi.train --latents review/latents \
  --output review/training-smoke --smoke
```

`--smoke` uses 33-frame clips and three optimizer steps. It checks the pipeline and produces a loadable adapter; it is not a useful trained model.

For the complete recipe, prepare the full split and run:

```bash
python -m rbi.cache outputs/ntu14k/dataset.json --output outputs/ntu14k/latents
python -m rbi.train --latents outputs/ntu14k/latents --output outputs/ntu14k-run
```

The training configuration is [configs/train-ntu14k.yaml](configs/train-ntu14k.yaml): rank/alpha 64, 3,000 steps, batch size 1, gradient accumulation 4, learning rate 0.0002. **Training uses the 19B dev model; inference and the production latent cache use the 19B distilled model.** Automatic validation generation and WandB are disabled in the release wrapper. See [training details](docs/training-recipe.md) for temporal buckets, multi-GPU launch, and the original validation settings.

NTU14K is appropriate for NTU525 seen-action evaluation. **Do not report its NTU250 results as unseen-action generalization.** That protocol uses the separate NTU7K split/checkpoint.

## Recognition and MLLM data

A small Qwen3-VL recognition command and JSONL exporter support evaluation on JKP or generated RGB. A portable version of the original ms-swift SFT launch recipe is also included separately. See [recognition](docs/recognition.md) for commands and the differences from the paper’s full model sweep.

## Review and verification

See [the validation report](docs/VALIDATION.md) for the tests actually run, hardware, comparison with the original code, and remaining limits. Generated review media and private dataset paths are excluded from Git. Lightweight checks:

```bash
python -m pytest -q
```

## Attribution

Built with [LTX-2](https://github.com/Lightricks/LTX-2). Its code and derivatives, including the adapter, are subject to the [LTX-2 Community License](LICENSE), including its use restrictions. DWPose derives from [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) under Apache-2.0. The extracted JohanssonBench utilities retain their MIT notice. See [NOTICE](NOTICE) and [licenses](licenses). Dataset and third-party model terms remain separate.
