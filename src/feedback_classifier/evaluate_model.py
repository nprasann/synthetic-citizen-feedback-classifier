"""Evaluate one selected checkpoint on held-out JSONL."""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .data_validate import validate_file
from .labels import ID_TO_LABEL, LABELS, LABEL_TO_ID


def report(actual, predicted):
    scores = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
    scores["confusion_matrix"] = confusion_matrix(actual, predicted, labels=LABELS).tolist()
    scores["order"] = LABELS
    return scores


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--test", default="data/test.jsonl")
    args = parser.parse_args()
    if errors := validate_file(args.test):
        raise ValueError(errors[:5])
    test = load_dataset("json", data_files=args.test, split="train")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).eval()
    if model.config.id2label != ID_TO_LABEL or model.config.label2id != LABEL_TO_ID:
        raise ValueError("Unexpected label mappings")
    predicted = []
    for batch in test.iter(batch_size=16):
        inputs = tokenizer(batch["text"], padding=True, truncation=True, max_length=160, return_tensors="pt")
        predicted.extend(ID_TO_LABEL[i] for i in model(**inputs).logits.argmax(-1).tolist())
    scores = report(test["label"], predicted)
    (Path(args.model_dir) / "eval_metrics.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
