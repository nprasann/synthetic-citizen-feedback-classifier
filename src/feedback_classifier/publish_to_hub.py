"""Create new public repositories and verify the uploaded artifacts anonymously."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoConfig

from .data_validate import validate_file
from .generate import key
from .labels import LABELS, LABEL_TO_ID, ID_TO_LABEL
from .model_card import MODEL_ID, DATA_ID, main as render

SPLITS = ["train.jsonl", "validation.jsonl", "test.jsonl"]
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "vocab.txt", "eval_metrics.json", "history.json", "README.md"]


def check():
    info = json.loads(Path("data/generation.json").read_text())
    seen = set()
    for name, ratio in zip(SPLITS, (8, 1, 1)):
        path = Path("data", name)
        if errors := validate_file(path):
            raise ValueError(errors[:5])
        counts = Counter()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            normalized = key(row["text"])
            if normalized in seen:
                raise ValueError("Duplicate across release rows")
            seen.add(normalized)
            counts[row["label"]] += 1
        if counts != dict.fromkeys(LABELS, info["per_label"] * ratio // 10):
            raise ValueError(f"Unexpected distribution in {name}")
    cfg = AutoConfig.from_pretrained("model", local_files_only=True)
    if cfg.label2id != LABEL_TO_ID or cfg.id2label != ID_TO_LABEL:
        raise ValueError("Check label mappings")
    for name in FILES:
        if not Path("model", name).is_file():
            raise FileNotFoundError(name)
    render()


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", action="store_true", required=True)
    parser.parse_args()
    check()
    api = HfApi()
    if api.whoami()["name"] != "nprasann":
        raise RuntimeError("Expected nprasann")
    for repo, kind, folder, files in [
        (DATA_ID, "dataset", "data", SPLITS + ["README.md", "generation.json"]),
        (MODEL_ID, "model", "model", FILES),
    ]:
        api.create_repo(repo_id=repo, repo_type=kind, private=False, exist_ok=False)
        commit = api.upload_folder(repo_id=repo, repo_type=kind, folder_path=folder, allow_patterns=files)
        for name in files:
            remote = hf_hub_download(repo, name, repo_type=kind, revision=commit.oid, token=False)
            if digest(remote) != digest(Path(folder, name)):
                raise RuntimeError(f"Mismatch in {repo}/{name}")
        print("Verified", repo, commit.oid)


if __name__ == "__main__":
    main()
