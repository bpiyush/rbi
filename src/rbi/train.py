"""Fine-tune the dev model with paired JKP/RGB latents and the released LoRA recipe."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from .common import ROOT, backend_script


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--latents", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--models", type=Path, default=Path("checkpoints/models.json"))
    p.add_argument("--config", type=Path, default=ROOT / "configs/train-ntu14k.yaml")
    p.add_argument(
        "--smoke", action="store_true", help="Three optimizer steps, no validation; not a trained model"
    )
    p.add_argument(
        "--write-config-only", action="store_true", help="Write resolved YAML for accelerate launch"
    )
    args = p.parse_args()
    models = json.loads(args.models.read_text())
    cfg = yaml.safe_load(args.config.read_text())
    if not Path(models["training"]).is_file():
        p.error("Training requires the dev base; run rbi.download --training")
    sets = []
    for part in ("latents", "reference_latents", "conditions"):
        directory = args.latents / part
        sets.append({str(f.relative_to(directory)) for f in directory.rglob("*.pt")})
    if not sets[0] or not all(s == sets[0] for s in sets):
        p.error("Latents, reference_latents and conditions must have identical nonempty file sets")
    cfg["model"]["model_path"] = models["training"]
    cfg["model"]["text_encoder_path"] = models["gemma"]
    cfg["data"]["preprocessed_data_root"] = str(args.latents.resolve())
    cfg["output_dir"] = str(args.output.resolve())
    if args.output.exists() and any(args.output.iterdir()):
        p.error("Training output must be empty; existing experiments will not be overwritten")
    if args.smoke:
        cfg["optimization"].update(steps=3, gradient_accumulation_steps=1)
        cfg["checkpoints"].update(interval=3, keep_last_n=1)
        cfg["data"]["num_dataloader_workers"] = 0
    # Release default avoids additional validation generations and external logging.
    # Paper validation settings are retained in docs/training-recipe.md.
    cfg["validation"].update(interval=None, skip_initial_validation=True, prompts=[], reference_videos=None)
    cfg["wandb"]["enabled"] = False
    args.output.mkdir(parents=True, exist_ok=True)
    resolved = args.output / "resolved-config.yaml"
    resolved.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if not args.write_config_only:
        subprocess.run([sys.executable, str(backend_script("train.py")), str(resolved)], check=True)
        expected = (
            args.output / "checkpoints" / f"lora_weights_step_{cfg['optimization']['steps']:05d}.safetensors"
        )
        if not expected.is_file():
            raise RuntimeError(f"Training finished without the final adapter: {expected}")
    print(resolved)


if __name__ == "__main__":
    main()
