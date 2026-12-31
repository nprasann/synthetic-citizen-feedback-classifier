import argparse
import json
from collections import Counter

from feedback_classifier import generate, review
from feedback_classifier.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL
from feedback_classifier.data_validate import validate_record


def test_clean():
    assert generate.clean("1.  My bin   broke") == "My bin broke"
    assert generate.key("My bin broke!") == generate.key("my BIN broke")
    assert validate_record({"text": "test", "label": "unknown"}, 1)
    assert all(ID_TO_LABEL[LABEL_TO_ID[label]] == label for label in LABELS)


def test_splits(tmp_path, monkeypatch):
    def fake(endpoint, model, label, batch, seed):
        return ["bad", "Repeated message here!", "Repeated message HERE"] + [
            f"Test example {label} batch {batch} item {i}" for i in range(15)]
    monkeypatch.setattr(review, "TERMS", dict.fromkeys(LABELS, "example|Repeated"))
    monkeypatch.setattr(generate, "request_batch", fake)
    args = argparse.Namespace(output=tmp_path, seed=42, per_label=150, model="mock", endpoint="")
    generate.generate(args)
    seen = set()
    for name, count in [("train", 120), ("validation", 15), ("test", 15)]:
        rows = [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        assert Counter(row["label"] for row in rows) == dict.fromkeys(LABELS, count)
        for row in rows:
            key = generate.key(row["text"])
            assert key not in seen
            seen.add(key)
    monkeypatch.setattr(generate, "request_batch", None)
    generate.generate(args)


def test_metrics():
    from feedback_classifier.evaluate_model import report
    scores = report(LABELS, LABELS)
    assert scores["macro avg"]["f1-score"] == scores["accuracy"] == 1
    assert scores["confusion_matrix"][0][0] == 1


def test_overlaps():
    assert review.eligible("waste", "Trash is piling up at the park.")
    assert not review.eligible("parks", "Trash is piling up at the park.")
    assert not review.eligible("utilities", "Please review my water bill.")
    assert generate.clean("Email: Fix the swings.") == "Fix the swings."
