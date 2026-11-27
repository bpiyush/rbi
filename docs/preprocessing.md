# NTU preprocessing

The release uses the **detector-guided production path**, not the older skeleton-guided cropping example in JohanssonBench's README.

1. Decode every RGB frame with Decord. Faster R-CNN ResNet50 FPN v2 (Torchvision COCO weights) detects all people with score ≥0.7.
2. Take each frame's union of person boxes and add 8% width/height padding. Union those boxes over time, expand around the center until the union occupies 65% of its area, and clamp to the original image boundaries. Missing detections do not change this global union; clips with no detections fail explicitly.
3. Round the final bounds once and apply the **same crop to every frame**. Pad odd crop dimensions on the bottom/right to allow H.264 encoding.
4. Use FFmpeg `scale=480:832:force_original_aspect_ratio=decrease,pad=480:832:(ow-iw)/2:(oh-ih)/2:color=black,format=yuv420p`, H.264 CRF 18. This is a portrait canvas: width 480, height 832, despite the historical folder name `832x480`.
5. Run DWPose on the resulting RGB, drawing radius-6 white body dots, without face/hand points, bones, colors, smoothing, or tracking. Preserve frame count and frame rate.

The DWPose source was extracted from JohanssonBench commit `05ef1a35fb6c4c8e2d393cfa58f50b15cf610bbb`, before the production extraction in June 2026. Later tracking changes are deliberately excluded. The only release-specific change in the vendored pose estimator bounds ONNX Runtime CPU threads for Slurm cpusets.

The downloader pins `yzd-v/DWPose` and fetches `yolox_l.onnx` and `dw-ll_ucoco_384.onnx`. The Faster R-CNN weights are downloaded by Torchvision on first use. ONNX CUDA providers are required when `--device cuda` is selected.

## Output layout

```text
prepared/
  dataset.json
  preparation.json
  S001C001P001R001A006_rgb/
    crop-overlay.mp4   # original frame with detections and the fixed crop
    crop.mp4
    rgb.mp4            # aligned 480×832 target
    jkp.mp4            # aligned 480×832 reference
    metadata.json      # hashes, floating/integer bounds, counts, drawing settings
```

`dataset.json` uses relative media paths so it can move with its videos. RGB and JKP have identical frame counts, rates, and dimensions. Clips shorter than 33 frames are recorded as rejected for latent caching.

## Resume and partition a large run

Use `--resume` with the same split and output directory to reuse completed samples. The source, RGB, and JKP hashes must match the saved metadata; changed or incomplete samples fail rather than silently mixing data versions. A directory left incomplete by an interrupted encode should be moved aside before retrying that sample.

`--start-index N --limit K` selects contiguous rows for a review batch or shard. Use a distinct output directory per shard. Each shard produces its own manifest; do not run concurrent writers against the same output directory. A full unsharded run omits both options.

For a first review use three clips. Check the overlay over the entire action, especially limbs at the boundaries, then compare RGB and keypoints at several timestamps. The local review page includes synchronized restart/play controls. It does not constitute automatic approval of every full-dataset crop.

## Comparison with stored production data

For `S001C001P001R001A006_rgb`, floating crop bounds differed by at most 0.0204 pixels from the saved production metadata; integer crop bounds matched. All 75 frames and the 30 fps rate were preserved. The RGB mean absolute pixel difference was 0.652/255 and JKP difference 0.344/255, with white-dot mask IoU 0.764. These are close but **not pixel-identical preprocessing outputs**; decoder/encoder and detector runtime versions can move small dots by a pixel. The original raw RGB and reference files remain local review material.

The released CSVs preserve the source split rows and order; line endings are normalized to LF.
