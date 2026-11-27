# RBI release checklist

## Scope

A standalone repository for Recognition-by-Imagination: NTU RGB preprocessing to Johansson keypoints, LTX2 latent preparation, LoRA fine-tuning, checkpoint download and inference, and a minimal recognition/evaluation interface. Preserve the reference model's behavior; exclude unrelated experiments and machine-specific launch scripts.

## Execution plan

- [x] Audit exact source commits, local modifications, checkpoint metadata, training configuration, preprocessing, splits, dependencies, and licenses.
- [x] Package inference with an explicit, verified base model, text encoder, adapter, prompt, geometry, and timestep schedule.
- [x] Upload the adapter and model card to Hugging Face; verify its checksum and a fresh download.
- [x] Package RGB/person-crop/letterbox/DWPose/JKP preprocessing with portable paths.
- [x] Produce review examples: original RGB, crop overlay, cropped RGB, JKP, and aligned pairs; verify timing and coordinates.
- [x] Package latent and text embedding preparation; generate a small cache and decoded reconstruction for review.
- [x] Package the reference LoRA training recipe; perform a short GPU smoke test with held-out evaluation clips excluded from training.
- [x] Provide a minimal recognition/evaluation entry point and data schema.
- [x] Test release commands independently of the original research checkout; document actual hardware and limitations.
- [x] Finalize README, third-party notices, model card, pinned dependencies, and artifact manifest.

## Review evidence

Each completed stage must identify its exact command, configuration, inputs, outputs, and validation. Do not label examples as reproduced until the released path has actually run. Raw NTU RGB data remains local; the public repository documents how authorized users supply it.

## Outcome

The LTX inference, preprocessing, latent-cache, and training paths ran on Civo. A fresh Hub adapter download was verified through inference, and the reference/refactored decoded pixels matched in the parity check. Review artifacts are available locally at http://localhost:8010/review/. See `VALIDATION.md` for measured checks and limits.

The optional MLLM SFT launcher remains an extracted source recipe, not a newly validated full training run. No full 3,000-step retraining or complete benchmark sweep was performed. The source repository remains local for review; only the explicitly requested Hugging Face adapter was published.
