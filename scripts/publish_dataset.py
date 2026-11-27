"""Validate and publish the three JohanssonBench CSV manifests to Hugging Face."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from huggingface_hub import DatasetCard, HfApi

from rbi.common import ROOT, sha256, write_json

FILES = ("johanssonbench-eval.csv", "ntu-train14k.csv", "ntu-train7k.csv")


def validate(folder: Path) -> dict:
    rows = {}
    for name in FILES:
        with (folder / name).open(newline="") as f:
            rows[name] = list(csv.DictReader(f))
        if not rows[name] or any(not v for row in rows[name] for v in row.values()):
            raise ValueError(f"Empty file or missing fields in {name}")
        if any("/users/" in v or "/scratch/" in v or "/vgg/" in v for r in rows[name] for v in r.values()):
            raise ValueError(f"Private filesystem path in {name}")
    evaluation, train14k, train7k = (rows[name] for name in FILES)
    counts = Counter((r["dataset"], r["split"]) for r in evaluation)
    expected = {("NTU", "val_525"): 525, ("NTU", "val_novel_actions_250"): 250, ("UTD", "val_861"): 861}
    if counts != expected:
        raise ValueError(f"Unexpected evaluation subsets: {counts}")
    if len({r["id"] for r in evaluation}) != len(evaluation):
        raise ValueError("Duplicate evaluation ID")
    for r in evaluation:
        if r["id"] != r["sample_uid"].replace("/", "__"):
            raise ValueError(f"Inconsistent sample identifier: {r['id']}")
    eval_ntu = {r["sample_uid"].split("/")[-1] for r in evaluation if r["dataset"] == "NTU"}
    train_ids = []
    for train, count in [(train14k, 14082), (train7k, 7363)]:
        ids = {r["video_id"].removesuffix("_rgb") for r in train}
        if len(train) != count or len(ids) != count or any(r["split"] != "train" for r in train):
            raise ValueError("Training count, uniqueness, or split mismatch")
        if ids & eval_ntu:
            raise ValueError("Training/evaluation video overlap")
        train_ids.append(ids)
    if not train_ids[1] <= train_ids[0]:
        raise ValueError("NTU7K is not a subset of NTU14K")
    novel = {r["action_id"] for r in evaluation if r["split"] == "val_novel_actions_250"}
    if novel & {r["class_id"] for r in train7k}:
        raise ValueError("NTU7K includes held-out NTU250 action classes")
    return {name: {"rows": len(rows[name]), "sha256": sha256(folder / name)} for name in FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="bpiyush/johanssonbench")
    parser.add_argument("--check-only", action="store_true", help="Validate locally without publishing")
    parser.add_argument("--token-stdin", action="store_true", help="Read credentials from a secure pipe")
    args = parser.parse_args()
    manifest = validate(ROOT / "configs/splits")
    print(json.dumps(manifest, indent=2))
    card = DatasetCard.load(ROOT / "docs/DATASET_CARD.md")
    if args.check_only:
        return
    token = sys.stdin.read().strip() if args.token_stdin else None
    api = HfApi(token=token)
    print(f"Authenticated as {api.whoami()['name']}", flush=True)
    card.validate()
    api.create_repo(args.repo, repo_type="dataset", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="johanssonbench-") as tmp:
        folder = Path(tmp)
        for name in FILES:
            shutil.copyfile(ROOT / "configs/splits" / name, folder / name)
        shutil.copyfile(ROOT / "docs/DATASET_CARD.md", folder / "README.md")
        result = api.upload_folder(
            repo_id=args.repo,
            repo_type="dataset",
            folder_path=folder,
            commit_message="Release combined JohanssonBench evaluation and NTU training manifests",
        )
    write_json(
        ROOT / "review/dataset-upload.json",
        {"repo": args.repo, "revision": result.oid, "url": result.commit_url, "files": manifest},
    )
    print(result.commit_url)


if __name__ == "__main__":
    main()
