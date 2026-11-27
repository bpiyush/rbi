---
language: en
license: other
license_name: ltx-2-community
license_link: LICENSE
base_model:
- Lightricks/LTX-2
library_name: ltx-2
tags:
- video-to-video
- lora
- form-from-motion
- action-recognition
- recognition-by-imagination
---
# Recognition-by-Imagination: LTX-2 19B, NTU14K

Piyush Bagad · Makarand Tapaswi · Andrew Zisserman

<p align="center">
  <a href="https://bpiyush.github.io/johansson/"><img src="https://img.shields.io/badge/%F0%9F%8C%90-Project_Page-blue?style=plastic" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/bpiyush/johanssonbench"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-yellow?style=plastic" alt="Dataset"></a>
  <a href="https://huggingface.co/bpiyush/RBI-LTX2-19B"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Model-yellow?style=plastic" alt="Model"></a>
  <a href="https://github.com/bpiyush/rbi"><img src="https://img.shields.io/badge/%F0%9F%92%BB-GitHub-black?style=plastic" alt="GitHub"></a>
</p>

This repository contains the step-3000 IC-LoRA adapter for **Recognition-by-Imagination: A Generative Approach to Form-from-Motion**. It converts Johansson body-keypoint videos into generated RGB video. The RGB output is an imagined realization of the motion, not a reconstruction of the original person's appearance or surroundings.

## Checkpoint

| Setting | Value |
| --- | --- |
| File | `rbi-ntu14k-step3000.safetensors` |
| Training base | `Lightricks/LTX-2`, `ltx-2-19b-dev.safetensors` |
| Inference base | `Lightricks/LTX-2`, `ltx-2-19b-distilled.safetensors` |
| Training data | NTU14K split, 14,082 selected NTU RGB+keypoint pairs before preprocessing filters |
| Rank / alpha | 64 / 64 |
| Step | 3,000 |
| Adapter metadata | `reference_downscale_factor=1` |
| Precision | bfloat16 |
| Bytes | 654443424 |
| SHA-256 | `6a48d52fac77e12aec18efc34bd97f8f111f547e80253bd629998281006de279` |

The adapter is not a complete base model. Inference also needs the distilled LTX-2 base and [Gemma 3 12B QAT unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized). Access to Gemma may require accepting its terms.

## Inference recipe

Use the [RBI code release](https://github.com/bpiyush/rbi)'s `python -m rbi.download` and `python -m rbi.infer` commands. `training-config.yaml` and `models.json` document the exact recipe and upstream model revisions.

The paper configuration uses the distilled eight-step schedule, seed 42, stage one only, no audio, reference strength 1, and the following fixed prompt (spelling retained from training):

> Observe the provided body keypoints and imagine a person(s) naturally performing the depicted movement. Full body visible, bright lightning, static camera.

The release API and CLI default to **480 × 832 (width × height)**, matching the NTU training canvas. These are actual saved output dimensions: the wrapper compensates for the original two-stage API halving its requested dimensions in stage one. Earlier evaluation examples and release smoke tests used smaller 256 × 416 outputs; their memory measurements do not describe the new full-resolution default. The conditioner resizes and center-crops the input to that canvas. Temporal length is padded by repeating the final frame to the next `8k+1`; the release trims that padding from the saved video. VAE decoding uses the default tiled configuration.

The optional second upsampling stage is not part of this release recipe. This adapter was trained on the dev base; using distilled weights at inference is intentional.

## Training and evaluation scope

RGB is cropped using a fixed union of all detected people over the entire video, then letterboxed to width 480 × height 832 before DWPose extraction. Body keypoints are white dots of radius 6; faces, hands, bones, colors, and temporal tracking are disabled. Latents use the distilled base VAE and temporal buckets 33, 49, 65, 81, 97, 121. Fine-tuning uses the dev transformer, learning rate 0.0002, batch size 1, accumulation 4, shifted-logit-normal timestep sampling, and 3,000 optimizer steps.

Use this NTU14K adapter for the NTU525 seen-action protocol. **It is not the held-out-action checkpoint for NTU250**: NTU14K includes those action classes. The novel-action protocol requires the separate NTU7K training split/checkpoint. No quantitative benchmark claims are added by the release smoke tests.

## License and attribution

Built with LTX-2 by Lightricks. The adapter is an LTX-2 derivative and is distributed under the complete **LTX-2 Community License**, including all use restrictions and policies; see `LICENSE`. The base model, text encoder, and datasets retain their respective terms. No original NTU RGB videos or Gemma weights are included here.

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
