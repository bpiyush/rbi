<h1 align="center"><strong>RECOGNITION-BY-IMAGINATION:<br>A GENERATIVE APPROACH TO FORM-FROM-MOTION</strong></h1>

<p align="center">
  <a href="https://bpiyush.github.io/johansson/"><img src="https://img.shields.io/badge/%F0%9F%8C%90-Project_Page-blue?style=plastic" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/bpiyush/johanssonbench"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-yellow?style=plastic" alt="Dataset"></a>
  <a href="https://huggingface.co/bpiyush/RBI-LTX2-19B"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Model-yellow?style=plastic" alt="Model"></a>
  <a href="https://github.com/bpiyush/rbi"><img src="https://img.shields.io/badge/%F0%9F%92%BB-GitHub-black?style=plastic" alt="GitHub"></a>
</p>

<p align="center">Piyush Bagad · Makarand Tapaswi · Andrew Zisserman<br>University of Oxford · IIIT Hyderabad</p>

## Table of Contents

- [Inference](#inference)
  - [Setup](#setup)
  - [Python API](#python-api)
  - [Command line](#command-line)
- [Training](#training)
  - [Dataset and splits](#dataset-and-splits)
  - [Convert RGB videos to keypoints](#1-convert-rgb-videos-to-keypoints)
  - [Prepare latents](#2-prepare-latents)
  - [Fine-tune LTX-2](#3-fine-tune-ltx-2)
  - [Validation and attribution](#validation-and-attribution)
- [Citation](#citation)
- [📙 Related Work](#related-work)

## Inference

| Input: Johansson keypoints | Generated RGB |
|:---:|:---:|
| [![Keypoint input for novel motion](assets/novel-motion/input.gif)](assets/novel-motion/input.mp4) | [![Generated RGB for novel motion](assets/novel-motion/generated.gif)](assets/novel-motion/generated.mp4) |

*Novel motion — example 5 of 11 in “Qualitative Results: Johansson’s Keypoints” from the [project page](https://bpiyush.github.io/johansson/#qualitative-keypoints). Click either preview for the full MP4. Both original videos are included in [assets/novel-motion](assets/novel-motion/).*

Can a model recognize an action from motion alone? Johansson's point-light displays reduce people to a handful of moving keypoints: their movement reveals the action even when individual frames offer little information about form. As shown on the [project page](https://bpiyush.github.io/johansson/), modern discriminative multimodal language models struggle with these signals.

**Recognition-by-Imagination (RBI)** first generates a realistic RGB video from the keypoint motion, then uses a standard multimodal language model to recognize the action. The generator imagines plausible people and surroundings; it does not recover the original appearance. This repository provides the **LTX-2 IC-LoRA generator**, its training pipeline, and a small [recognition example](docs/recognition.md). The model also exhibits generalization to multiple people and other motion stimuli; see the project page for qualitative results.

### Setup

Use Linux, an NVIDIA CUDA GPU, Python 3.10, and FFmpeg (`ffmpeg` and `ffprobe` on your PATH). Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/bpiyush/rbi.git
cd rbi
uv sync --frozen --python 3.10 --extra gpu --extra dev
source .venv/bin/activate
python -m rbi.download
```

The download command fetches the released adapter, distilled LTX-2 base, and Gemma text encoder, and writes `checkpoints/models.json`. Accept Gemma's terms and run `hf auth login` if prompted for access. These are large model downloads. The LTX source packages are included in `vendor/ltx`; the original research repositories are not needed.

### Python API

```python
from rbi import generate

video = generate(
    "assets/novel-motion/input.mp4",
    output="outputs/novel-motion-python.mp4",
    width=640,
    height=352,
    max_frames=81,
)
print(video)
```

`generate` returns the saved video's path and writes a JSON record of the settings beside it. This landscape example uses 640 × 352 to preserve its aspect ratio and processes the first 81 frames; omit `max_frames` to process the full clip. Each call loads the model. You can also pass `models="path/to/models.json"` and `seed=42`.

### Command line

```bash
python -m rbi.infer assets/novel-motion/input.mp4 \
  --width 640 --height 352 --max-frames 81 \
  --output outputs/novel-motion-cli.mp4
```

For a prepared NTU keypoint video, use the default portrait canvas:

```bash
python -m rbi.infer path/to/keypoints.mp4 --output outputs/generated.mp4
```

The default output is **480 × 832 (width × height), matching the NTU training canvas**; other defaults are the input frame rate, seed 42, the distilled eight-step schedule, and stage one only, without audio. Width and height specify the actual output size and must be multiples of 32. Every input frame is used unless explicitly capped; temporary repeated-frame padding is removed from the output. The conditioner resizes and center-crops to the requested aspect ratio.

Earlier small inference checks at 256 × 416 or 416 × 256 used about **37 GiB** peak allocated GPU memory on a single H200 NVL; this is not a measurement for the 480 × 832 default. Longer clips and larger canvases require more memory; CPU and Mac inference are not supported by this recipe. See [inference details](docs/inference.md) for existing model files, geometry, tiling, and offloading.

## Training

### Dataset and splits

[JohanssonBench on Hugging Face](https://huggingface.co/datasets/bpiyush/johanssonbench) contains one combined evaluation CSV and two separate training CSVs. The same files are included in [configs/splits](configs/splits/).

| CSV | Contents | Rows |
|---|---|---:|
| [johanssonbench-eval.csv](configs/splits/johanssonbench-eval.csv) | NTU525 + NTU250 + UTD861 evaluation | 1,636 |
| [ntu-train14k.csv](configs/splits/ntu-train14k.csv) | NTU14K training | 14,082 |
| [ntu-train7k.csv](configs/splits/ntu-train7k.csv) | NTU7K training | 7,363 |

The evaluation CSV retains the original sample IDs, labels, and subset identifiers. **Use NTU14K for NTU525 seen-action evaluation; use NTU7K for NTU250 unseen-action evaluation.** NTU14K includes NTU250's action classes, so it does not support that unseen-action claim. See the [dataset card](docs/DATASET_CARD.md) for the schema and loading examples.

Obtain NTU RGB videos through the dataset's own access process and keep their original filenames, such as `S001C001P001R001A006_rgb.mp4`. The CSV release contains split metadata, not the source videos.

### 1. Convert RGB videos to keypoints

```bash
python -m rbi.download --pose-only

# Inspect three samples before processing the full split.
python -m rbi.prepare \
  --rgb-dir /path/to/NTU60/rgb \
  --split configs/splits/ntu-train14k.csv \
  --limit 3 --output review/preprocessing

python scripts/build_review.py
python scripts/review_server.py
# Open http://localhost:8010/review/
```

Each sample includes a crop overlay, cropped RGB, letterboxed RGB, white body-keypoint video, and metadata. The fixed crop covers all detected people throughout the clip; the training canvas is **480 × 832**. DWPose runs after cropping and letterboxing, using radius-6 white body dots without faces, hands, bones, or temporal tracking. Frame count, rate, and alignment are checked. See [preprocessing](docs/preprocessing.md) for the exact crop, sharding, and resumption rules.

To prepare the full split, omit `--limit` and choose a new output directory, for example `outputs/ntu14k`. Existing sample directories are never overwritten.

### 2. Prepare latents

```bash
python -m rbi.download --training

# Small check with decoded latent reconstructions for inspection.
python -m rbi.cache review/preprocessing/dataset.json \
  --output review/latents --decode --smoke

# After preparing the full split:
python -m rbi.cache outputs/ntu14k/dataset.json \
  --output outputs/ntu14k/latents
```

### 3. Fine-tune LTX-2

```bash
# Three-step smoke test before starting a full run.
python -m rbi.train --latents review/latents \
  --output review/training-smoke --smoke

# Full NTU14K training: 3,000 optimizer steps.
python -m rbi.train --latents outputs/ntu14k/latents \
  --output outputs/ntu14k-run
```

The [training configuration](configs/train-ntu14k.yaml) uses rank/alpha 64, batch size 1, gradient accumulation 4, and learning rate 0.0002. **Training uses the 19B dev model; inference and the production latent cache use the 19B distilled model.** The smoke test uses 33-frame clips and three optimizer steps; it checks the pipeline rather than producing a useful model. It used about 48 GiB peak allocated GPU memory on an H200 NVL. Full training buckets can require more memory.

See [training details](docs/training-recipe.md) for temporal buckets, checkpoint resumption, multi-GPU launch, and the original validation settings. Automatic validation generation and WandB are disabled in the release wrapper.

### Validation and attribution

The [validation report](docs/VALIDATION.md) records the checks run on Civo, comparisons with the original code, and their limits. Run lightweight checks with `python -m pytest -q`.

Built with [LTX-2](https://github.com/Lightricks/LTX-2). Its code and derivatives, including the adapter, are subject to the [LTX-2 Community License](LICENSE), including its use restrictions. DWPose derives from [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) under Apache-2.0. The extracted JohanssonBench utilities retain their MIT notice. See [NOTICE](NOTICE) and [licenses](licenses). Dataset and third-party model terms remain separate.

## Citation

If you find this work useful, please consider citing:

```bibtex
@misc{BagadRBI2026,
  author = {Piyush Bagad and Makarand Tapaswi and Andrew Zisserman},
  title  = {Recognition-by-Imagination: A Generative Approach to Form-from-Motion},
  year   = {2026},
  url    = {https://bpiyush.github.io/johansson/}
}
```

<a id="related-work"></a>

## 📙 Related Work

Please also consider checking out the following papers:

- **Kadambi et al. — [Evaluating point-light biological motion in multimodal large language models](https://arxiv.org/abs/2509.23517)** (2025). Contemporary work introducing ActPLD and studying MLLMs' action understanding from Johansson-style point-light displays, including single-person and social interactions.
- **Upadhyay et al. — [Time Blindness: Why Video-Language Models Can't See What Humans Can?](https://arxiv.org/abs/2505.24867)** (CVPR 2026). Introduces SpookyBench to study recognition from purely temporal cues in noise-like videos. We use SpookyBench stimuli in our qualitative demonstrations. [Project page](https://timeblindness.github.io/).
