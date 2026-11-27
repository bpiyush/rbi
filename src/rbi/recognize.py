"""Minimal Qwen3-VL recognition on keypoint or generated RGB videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import probe, write_json


def score(records):
    if not records:
        raise ValueError("No predictions to score")
    correct = sum(r["prediction"].strip().casefold() == r["target"].strip().casefold() for r in records)
    return {"count": len(records), "correct": correct, "accuracy": correct / len(records)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path, help="Video JSONL from rbi.mllm_data")
    p.add_argument("--model", required=True, help="Qwen3-VL model ID or local checkpoint path")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.frames < 2 or args.frames % 2:
        p.error("--frames must be a positive even number ≥2")
    if args.output.exists():
        p.error("Output already exists")
    rows = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()][: args.limit]
    if not rows:
        p.error("Empty dataset")
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        p.error("CUDA GPU required")
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    records = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        for row in rows:
            path = Path(row["videos"][0])
            total = probe(path)["frames"]
            if total < 2:
                raise ValueError(f"Need at least two video frames: {path}")
            frames = min(args.frames, total - total % 2)
            text = (
                next(m["content"] for m in row["messages"] if m["role"] == "user")
                .replace("<video>", "")
                .strip()
            )
            text += "\nOutput only the selected action label, with no explanation."
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "video", "video": str(path)}, {"type": "text", "text": text}],
                }
            ]
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                num_frames=frames,
                fps=None,
                do_sample_frames=True,
            ).to(model.device)
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=64, do_sample=False)
            prediction = processor.batch_decode(
                tokens[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0].strip()
            record = {
                "id": row["id"],
                "video": str(path),
                "target": row["messages"][-1]["content"],
                "prediction": prediction,
                "sampled_frames": frames,
            }
            records.append(record)
            out.write(json.dumps(record) + "\n")
            out.flush()
    write_json(
        args.output.with_suffix(".metrics.json"),
        {
            **score(records),
            "model": args.model,
            "protocol": "minimal release interface; SDPA, fixed choice order, 16 frames by default; not the full paper sweep",
        },
    )


if __name__ == "__main__":
    main()
