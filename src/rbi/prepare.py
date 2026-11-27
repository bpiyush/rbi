"""NTU RGB → one fixed person crop → 480×832 letterbox → white DWPose keypoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .common import BUCKETS, PROMPT, probe, sha256, write_json
from .geometry import compute_global_spacetime_crop, crop_frame, points_to_bbox
from .video import VideoWriter, letterbox


def crop_boxes(detections, width, height):
    boxes = []
    for frame in detections:
        if frame:
            points = [point for box in frame for point in ((box[0], box[1]), (box[2], box[3]))]
            boxes.append(points_to_bbox(points, padding_ratio=0.08))
    if not boxes:
        raise ValueError("No person detected in any frame; refusing to silently use an uncropped video")
    # Forward/back filling missing detections cannot change this union over the entire clip.
    return compute_global_spacetime_crop(boxes, width, height, target_occupancy=0.65)


def prepare_one(source, output, detector, pose_detector, batch_size):
    import cv2
    import decord

    meta = probe(source)
    reader = decord.VideoReader(str(source), num_threads=1)
    detections = []
    for start in range(0, len(reader), batch_size):
        batch = [reader[i].asnumpy() for i in range(start, min(start + batch_size, len(reader)))]
        detections.extend([[d.box for d in row] for row in detector.detect_persons_batch(batch)])
    tight, crop = crop_boxes(detections, meta["width"], meta["height"])
    integer_crop = [round(v) for v in crop]
    x1, y1, x2, y2 = integer_crop
    sample = output / source.stem
    if sample.exists():
        raise FileExistsError(f"Sample output exists: {sample}; choose a new output directory")
    sample.mkdir(parents=True)
    with (
        VideoWriter(sample / "crop.mp4", x2 - x1, y2 - y1, meta["fps"]) as writer,
        VideoWriter(sample / "crop-overlay.mp4", meta["width"], meta["height"], meta["fps"]) as overlay,
    ):
        for i in range(len(reader)):
            frame = cv2.cvtColor(reader[i].asnumpy(), cv2.COLOR_RGB2BGR)
            writer.write(crop_frame(frame, crop))
            for box in detections[i]:
                bx1, by1, bx2, by2 = map(round, box)
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 200, 0), 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
            overlay.write(frame)
    letterbox(sample / "crop.mp4", sample / "rgb.mp4")
    cap = cv2.VideoCapture(str(sample / "rgb.mp4"))
    try:
        with VideoWriter(sample / "jkp.mp4", 480, 832, meta["fps"]) as writer:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                pose = pose_detector(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                writer.write(cv2.cvtColor(pose, cv2.COLOR_RGB2BGR))
    finally:
        cap.release()
    rgb, jkp = probe(sample / "rgb.mp4"), probe(sample / "jkp.mp4")
    if rgb != jkp or rgb["frames"] != meta["frames"] or rgb["fps"] != meta["fps"]:
        raise RuntimeError(f"Frame/rate/geometry alignment failed: {meta}, {rgb}, {jkp}")
    record = {
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "source_metadata": meta,
        "tight_union_bbox": tight,
        "global_spacetime_crop_bbox": crop,
        "integer_crop_xyxy": integer_crop,
        "detection_threshold": 0.7,
        "padding_ratio": 0.08,
        "target_occupancy": 0.65,
        "person_counts": [len(d) for d in detections],
        "output_metadata": rgb,
        "keypoint_radius": 6,
        "face": False,
        "hands": False,
        "bones": False,
        "tracking": False,
        "rgb_sha256": sha256(sample / "rgb.mp4"),
        "jkp_sha256": sha256(sample / "jkp.mp4"),
    }
    write_json(sample / "metadata.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb-dir", required=True, type=Path)
    p.add_argument(
        "--split", required=True, type=Path, help="CSV with video_id column; exact selected training split"
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", type=Path, default=Path("checkpoints/models.json"))
    p.add_argument("--limit", type=int, help="Process only the first N rows, for review")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--start-index", type=int, default=0, help="Start row for sharded preparation")
    p.add_argument(
        "--resume", action="store_true", help="Reuse completed samples after verifying their hashes"
    )
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        p.error("Batch size and limit must be positive")
    ids = [row["video_id"] for row in csv.DictReader(args.split.open())]
    if len(ids) != len(set(ids)):
        p.error("Split contains duplicate video IDs")
    if args.start_index < 0:
        p.error("--start-index must be non-negative")
    ids = ids[args.start_index :]
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        p.error("Empty split")
    if any(Path(i).name != i or i in (".", "..") for i in ids):
        p.error("Video IDs must be filenames, without directory components")
    sources = [args.rgb_dir / (i if i.endswith(".mp4") else i + ".mp4") for i in ids]
    for source in sources:
        if not source.is_file():
            p.error(f"Missing source: {source}")
    # ONNX Runtime uses CUDA/cuDNN libraries shipped with the PyTorch environment.
    import onnxruntime as ort
    import torch

    from .dwpose import DWposeDetector
    from .dwpose.draw_style import DrawStyle
    from .person_detector import TorchvisionPersonDetector

    if args.device == "cuda":
        ort.preload_dlls()
        if not torch.cuda.is_available():
            p.error("CUDA requested but unavailable")
    models = json.loads(args.models.read_text())
    pose_root = Path(models["dwpose"])
    detector = TorchvisionPersonDetector(device="0" if args.device == "cuda" else "cpu")
    pose = DWposeDetector(
        str(pose_root / "yolox_l.onnx"),
        str(pose_root / "dw-ll_ucoco_384.onnx"),
        device=args.device,
        draw_style=DrawStyle(
            keypoint_radius=6, show_face=False, show_hands=False, show_joints=False, use_colors=False
        ),
    )
    rows, rejected = [], []
    for source in sources:
        saved = args.output / source.stem / "metadata.json"
        if args.resume and saved.is_file():
            record = json.loads(saved.read_text())
            if record["source_sha256"] != sha256(source):
                raise ValueError(f"Source changed since preparation: {source}")
            for kind in ("rgb", "jkp"):
                media = saved.parent / f"{kind}.mp4"
                if not media.is_file() or sha256(media) != record[f"{kind}_sha256"]:
                    raise ValueError(f"Prepared media is missing or changed: {media}")
        else:
            record = prepare_one(source, args.output, detector, pose, args.batch_size)
        if record["output_metadata"]["frames"] < min(BUCKETS):
            rejected.append({"video_id": source.stem, "reason": "Fewer than 33 frames"})
            continue
        sample = Path(source.stem)
        rows.append(
            {
                "caption": PROMPT,
                "media_path": str(sample / "rgb.mp4"),
                "reference_path": str(sample / "jkp.mp4"),
            }
        )
        write_json(args.output / "dataset.json", rows)
        print(f"Prepared {source.stem}", flush=True)
    write_json(args.output / "dataset.json", rows)
    write_json(
        args.output / "preparation.json",
        {
            "split_sha256": sha256(args.split),
            "selected_ids": ids,
            "accepted": len(rows),
            "rejected": rejected,
        },
    )
    print(f"Saved {len(rows)} aligned pairs to {args.output / 'dataset.json'}")


if __name__ == "__main__":
    main()
