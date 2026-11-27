"""Download pinned model assets and write a portable local model-path manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import ROOT, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("checkpoints"))
    p.add_argument("--training", action="store_true", help="Also download the 19B dev training base")
    p.add_argument("--pose-only", action="store_true", help="Download only the two DWPose ONNX files")
    p.add_argument("--adapter-repo", help="Override the published adapter repository")
    p.add_argument("--adapter-revision", help="Commit revision for an overridden adapter")
    p.add_argument(
        "--reuse-models", type=Path, help="Reuse local base/Gemma paths from an existing model manifest"
    )
    args = p.parse_args()
    from huggingface_hub import hf_hub_download, snapshot_download

    cfg = json.loads((ROOT / "configs/models.json").read_text())
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "models.json"
    paths = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.pose_only:
        pose = out / "dwpose"
        for f in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
            hf_hub_download(cfg["dwpose_repo"], f, revision=cfg["dwpose_revision"], local_dir=pose)
        paths["dwpose"] = str(pose)
    else:
        repo = args.adapter_repo or cfg["adapter_repo"]
        revision = args.adapter_revision or cfg["adapter_revision"]
        if not repo or not revision:
            p.error("Adapter publication pending: provide --adapter-repo and --adapter-revision")
        # Fail on adapter authentication before downloading the large base assets.
        paths["adapter"] = hf_hub_download(repo, cfg["adapter_file"], revision=revision)
        if sha256(Path(paths["adapter"])) != cfg["adapter_sha256"]:
            raise ValueError("Adapter checksum does not match this release")
        existing = json.loads(args.reuse_models.read_text()) if args.reuse_models else {}
        for key in ("inference", "gemma") + (("training",) if args.training else ()):
            if key in existing:
                if not Path(existing[key]).exists():
                    raise FileNotFoundError(existing[key])
                paths[key] = existing[key]
            elif key == "gemma":
                paths[key] = snapshot_download(
                    cfg["gemma_repo"],
                    revision=cfg["gemma_revision"],
                    allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"],
                )
            else:
                paths[key] = hf_hub_download(
                    cfg["base_repo"], cfg[key + "_file"], revision=cfg["base_revision"]
                )
        paths["revisions"] = {
            "base": cfg["base_revision"],
            "gemma": cfg["gemma_revision"],
            "adapter": revision,
            "base_and_gemma_reused": bool(args.reuse_models),
        }
    write_json(manifest_path, paths)
    print(manifest_path)


if __name__ == "__main__":
    main()
