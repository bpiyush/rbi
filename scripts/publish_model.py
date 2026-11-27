"""Publish the approved adapter bundle from the machine holding the checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from rbi.common import ROOT, sha256, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--repo", required=True)
    p.add_argument(
        "--token-stdin", action="store_true", help="Read a token from a secure pipe; never save or print it"
    )
    args = p.parse_args()
    token = sys.stdin.read().strip() if args.token_stdin else None
    cfg = json.loads((ROOT / "configs/models.json").read_text())
    if (
        sha256(args.checkpoint) != cfg["adapter_sha256"]
        or args.checkpoint.stat().st_size != cfg["adapter_bytes"]
    ):
        raise ValueError("Checkpoint does not match the audited step-3000 adapter")
    api = HfApi(token=token)
    account = api.whoami()["name"]
    print(f"Authenticated as {account}", flush=True)
    api.create_repo(args.repo, repo_type="model", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rbi-model-") as tmp:
        folder = Path(tmp)
        # Upload_folder follows this explicit checkpoint link; it cannot include other experiment files.
        (folder / cfg["adapter_file"]).symlink_to(args.checkpoint.resolve())
        (folder / "README.md").write_bytes((ROOT / "docs/MODEL_CARD.md").read_bytes())
        (folder / "LICENSE").write_bytes((ROOT / "LICENSE").read_bytes())
        (folder / "training-config.yaml").write_bytes((ROOT / "configs/train-ntu14k.yaml").read_bytes())
        cfg["adapter_repo"] = args.repo
        write_json(folder / "models.json", cfg)
        result = api.upload_folder(
            repo_id=args.repo,
            folder_path=folder,
            commit_message="Release RBI NTU14K step-3000 IC-LoRA adapter",
        )
    write_json(
        ROOT / "review/huggingface-upload.json",
        {
            "repo": args.repo,
            "revision": result.oid,
            "url": result.commit_url,
            "sha256": cfg["adapter_sha256"],
        },
    )
    print(result.commit_url)


if __name__ == "__main__":
    main()
