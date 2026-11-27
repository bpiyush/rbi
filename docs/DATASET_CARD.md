---
pretty_name: JohanssonBench
language:
  - en
task_categories:
  - video-classification
tags:
  - form-from-motion
  - point-light-displays
  - action-recognition
  - recognition-by-imagination
size_categories:
  - 10K<n<100K
configs:
  - config_name: evaluation
    default: true
    data_files:
      - split: test
        path: johanssonbench-eval.csv
  - config_name: ntu14k
    data_files:
      - split: train
        path: ntu-train14k.csv
  - config_name: ntu7k
    data_files:
      - split: train
        path: ntu-train7k.csv
---

# JohanssonBench

Evaluation and training split metadata for **Recognition-by-Imagination: A Generative Approach to Form-from-Motion**, by Piyush Bagad, Makarand Tapaswi, and Andrew Zisserman.

<p align="center">
  <a href="https://bpiyush.github.io/johansson/"><img src="https://img.shields.io/badge/%F0%9F%8C%90-Project_Page-blue?style=plastic" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/bpiyush/johanssonbench"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-yellow?style=plastic" alt="Dataset"></a>
  <a href="https://huggingface.co/bpiyush/RBI-LTX2-19B"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Model-yellow?style=plastic" alt="Model"></a>
  <a href="https://github.com/bpiyush/rbi"><img src="https://img.shields.io/badge/%F0%9F%92%BB-GitHub-black?style=plastic" alt="GitHub"></a>
</p>

JohanssonBench evaluates action recognition from moving body keypoints without the original RGB appearance. This release contains **three CSV files**: one combined evaluation manifest and two separate training manifests. It does not include RGB videos, keypoint videos, generated videos, or model weights.

## Files and evaluation protocols

| File | Subset | Rows | Purpose |
|---|---|---:|---|
| `johanssonbench-eval.csv` | NTU525 (`val_525`) | 525 | Seen-action evaluation using NTU14K training |
| Same file | NTU250 (`val_novel_actions_250`) | 250 | Unseen-action evaluation using NTU7K training |
| Same file | UTD861 (`val_861`) | 861 | Cross-dataset evaluation on UTD-MHAD |
| `ntu-train14k.csv` | NTU14K | 14,082 | Training for seen-action evaluation |
| `ntu-train7k.csv` | NTU7K | 7,363 | Training with NTU250 action classes held out |

The evaluation file has **1,636 rows**. The authoritative UTD split contains 861 samples; all are retained. NTU14K and NTU7K are conventional rounded names. Training counts describe the source manifests; duration filtering during latent preparation can reduce the number of usable clips. For example, the audited NTU14K cache retains 14,063 clips after excluding 19 clips shorter than 33 frames.

No evaluation video IDs overlap either training manifest. NTU7K is a subset of NTU14K and excludes all NTU250 action classes. **NTU14K includes NTU250 action classes:** do not use an NTU14K-trained checkpoint to claim unseen-action generalization on NTU250. Action IDs are dataset-specific; do not equate NTU and UTD action numbers.

## Evaluation schema

Original identifiers, labels, ordering, and subset names are preserved from the benchmark manifest.

| Column | Meaning | Example |
|---|---|---|
| `sample_uid` | Dataset/subset/original sample ID | `NTU/val_525/S001C001P003R001A006` |
| `dataset` | Source dataset (`NTU` or `UTD`) | `NTU` |
| `split` | Benchmark subset; all rows belong to evaluation | `val_525` |
| `id` | Flattened ID used as the prepared video filename stem | `NTU__val_525__S001C001P003R001A006` |
| `action` | Action label | `pickup` |
| `action_id` | Source action identifier | `A006` |

The final component of `sample_uid` recovers the original sample stem. NTU RGB files are named `<stem>_rgb.mp4`; UTD-MHAD RGB files are named `<stem>_color.avi`. Prepared benchmark videos use `<id>.mp4`. The CSV does not contain local filesystem paths or downloadable video URLs.

## Training schema

The training CSVs are byte-for-byte copies of the released source split lists and can be passed directly to `python -m rbi.prepare --split ...`.

| Column | Meaning |
|---|---|
| `video_id` | NTU RGB filename stem, including `_rgb` |
| `subj_id` | Original NTU clip stem (legacy column name; not a person ID) |
| `performer_id` | Performer identifier, e.g. `P001` |
| `class_id` | NTU action identifier, e.g. `A006` |
| `class_name` | Action label |
| `split` | `train` |

## Download and use

Download just the manifests with `huggingface_hub`:

```python
from huggingface_hub import hf_hub_download

for filename in (
    "johanssonbench-eval.csv",
    "ntu-train14k.csv",
    "ntu-train7k.csv",
):
    hf_hub_download(
        repo_id="bpiyush/johanssonbench",
        repo_type="dataset",
        filename=filename,
        local_dir="data/johanssonbench",
    )
```

Or install the optional `datasets` package and load the named configurations:

```python
from datasets import load_dataset

evaluation = load_dataset("bpiyush/johanssonbench", "evaluation", split="test")
ntu525 = evaluation.filter(lambda row: row["split"] == "val_525")
ntu250 = evaluation.filter(lambda row: row["split"] == "val_novel_actions_250")
utd861 = evaluation.filter(lambda row: row["split"] == "val_861")
train14k = load_dataset("bpiyush/johanssonbench", "ntu14k", split="train")
train7k = load_dataset("bpiyush/johanssonbench", "ntu7k", split="train")
```

## Source data and attribution

Obtain source videos from [NTU RGB+D](https://rose1.ntu.edu.sg/dataset/actionRecognition/) and [UTD-MHAD](https://personal.utdallas.edu/~kehtar/UTD-MHAD.html), following their access conditions and citation requirements. This metadata release does not grant additional rights to their videos. See the [RBI preprocessing guide](https://github.com/bpiyush/rbi/blob/main/docs/preprocessing.md) for NTU RGB cropping and conversion to white body-keypoint videos.

The release preserves the existing benchmark annotations; it does not relabel, resample, or silently remove evaluation examples. This benchmark focuses on motion-based action recognition and does not establish general video understanding performance.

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
