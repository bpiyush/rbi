# Release validation

Validation date: 27 November 2026. All LTX model execution took place on **Civo through Slurm**, on one NVIDIA H200 NVL (143,771 MiB reported by `nvidia-smi`). The Mac was used for editing, lightweight tests, and local media review.

## Completed model checks

| Stage | Evidence |
| --- | --- |
| Isolated install | Fresh `uv sync --extra gpu --extra dev` environment; Python 3.10.20, PyTorch 2.9.1+cu128, Transformers 4.57.6. Included LTX source packages, no dependency on the original research checkout for the release runs. |
| Production crop + DWPose | Three training clips: NTU `S001C001P001R001A006_rgb`, `…A007_rgb`, `…A008_rgb`. Saved crop overlays, fixed crops, 480×832 RGB/JKP, and metadata. Preserved 75, 86, 71 frames respectively, at 30 fps. |
| Preprocessing comparison | First clip compared with saved production crop/RGB/JKP. Maximum crop-coordinate difference 0.0204 pixels before rounding; identical integer bounds. Pixel-level differences are documented in `preprocessing.md`. |
| Stage-one inference | All three clips generated at 256×416 with seed 42 and the production adapter; output frame counts match the inputs after padding removal. About 36.66 GiB peak allocated GPU memory. |
| Original/refactored parity | Identical uint8 decoded pixels for an 81-frame, 256×416 example with the same prompt, seed, files, and tiled decoder. Maximum absolute difference: 0. Original pipeline imported only for this comparison. |
| Model publication | Adapter uploaded directly from Civo to `bpiyush/RBI-LTX2-19B`; 654,443,424 bytes; SHA-256 `6a48d52fac77e12aec18efc34bd97f8f111f547e80253bd629998281006de279`. |
| Upstream asset hashes | Both 19B base files, both DWPose ONNX files, and all five Gemma weight shards were SHA-256 checked against their pinned Hugging Face revisions; all matched. |
| Fresh adapter download | Downloaded anonymously from the published Hub revision and hash-verified. Its inference output MP4 had the same SHA-256 as inference using the original experiment adapter. Large local base/Gemma weights were reused. |
| Latent smoke cache | Three RGB latents, three reference latents, three text embeddings; decoded RGB and reference reconstructions saved. 33-frame bucket. |
| Production latent buckets | Three examples cached with all six buckets enabled; selected 65, 81, and 65 frames. RGB and reference reconstructions saved at 480×832. |
| Explicit frame cap | A 10-frame cap produces exactly 10 frames, with temporary padding to 17; reference padding repeats the retained final frame, never later source frames. Parity with the original full-clip pipeline was rechecked after this fix. |
| Public quick-start | Downloaded the published two-person input, verified its checksum, and generated 81 frames at 416×256 / 25 fps with the downloaded adapter. |
| Recognition interface | Qwen3-VL-2B ran on Civo with 16 sampled frames and produced a scored prediction. It misclassified this single JKP example; this is an execution check, not an accuracy claim. |
| Training smoke | Three optimizer steps, rank 64, real paired latents; finite reported loss 1.0133, approximately 47.77 GiB peak allocated GPU memory. Saved step-3 adapter and training state. |
| Checkpoint reload | The saved step-3 smoke adapter was loaded into the release inference pipeline and generated a 33-frame sample. |
| Regression checks | Geometry/missing detections, `8k+1` padding, NTU split overlap, novel-action separation, checkpoint retention, strict recognition scoring, and paired-cache path/alignment checks and explicit truncation without future-frame conditioning (17 tests). Browser review: 27 videos loaded and played, no JavaScript errors, and HTTP byte-range seeking returned 206. |

## Important fixes found by running the release

- Removed unused LTX TensorRT/xformers extras from workspace resolution; those optional extras conflicted with the tested NumPy version even when not requested.
- Kept trainer-facing video paths relative to the dataset manifest. Absolute caption paths in the original preprocessing helper could place embeddings outside the cache.
- Retained the historical DWPose extraction implementation, excluding later tracking changes.
- Defaulted to the paper's tiled VAE decoder and made actual stage-one output size explicit.
- Fixed duplicate checkpoint-path retention: saving the final step both periodically and at shutdown no longer deletes the final adapter with `keep_last_n=1`.
- Bounded ONNX Runtime CPU threads for scheduler cpusets.

## Evidence on disk

The ignored `review/` directory contains media, per-stage JSON, logs, and the browser review page. Civo also retains the latent tensors and smoke checkpoint. They are intentionally excluded from Git. `docs/vendor-manifest.json` records the source revisions and file hashes of copied backend code.

The original/reference audit inputs and scripts are in ignored `.audit/`; they are not required to run the release commands. This is a local code release preparation, not a newly published GitHub repository.

## Limits

The full 14K dataset was not reprocessed or retrained for 3,000 steps, and full benchmark numbers were not rerun. Large canvases, all long-clip memory limits, multi-GPU training, and low-memory offload modes were not validated. The checks establish a working portable inference/training path and small-example agreement, not full experimental replication. Review the qualitative artifacts before choosing which ones to publish.

## README and Python API update

The public `from rbi import generate` function shares its implementation with the CLI. The inference, video encoding, and metadata statements were checked against the previously validated CLI using normalized Python ASTs and are unchanged. All 24 lightweight tests pass, including API argument checks, output preservation, CLI option forwarding, and the combined evaluation manifest's identifiers and labels. An additional end-to-end API regression run has been submitted to the Civo H200 queue; its result is not yet included in this report.

The README media are the original input and generated MP4s copied from the project page, with animated GIF previews. Their provenance and checksums are recorded in `assets/novel-motion/README.md`; they are not claimed to be newly generated by the short README command.

The dataset release preserves 525 NTU seen-action, 250 NTU unseen-action, and 861 UTD evaluation rows. Its NTU rows match the original individual split CSVs in order, IDs, and labels. The separate NTU14K/NTU7K manifests contain 14,082/7,363 unique clips, neither overlaps evaluation clip IDs, and NTU7K excludes NTU250 action classes. `python scripts/publish_dataset.py --check-only` repeats the release checks without uploading.

The inference defaults were subsequently changed to 480 × 832 to match the NTU training canvas. Earlier GPU checks in this report used the smaller dimensions recorded above. The current README shows project-page example 5/11, “Novel motion”, at its native 640 × 352; its commands explicitly select that landscape size. Checks of the 480 × 832 default and the new 640 × 352 README command are queued on Civo; GPU validation at those sizes is still pending.
