"""Render project and Hub documentation from the same run artifacts."""

import json
from pathlib import Path

from .generate import MODEL, OPTIONS
from .labels import SCOPES, LABELS

MODEL_ID = "nprasann/citizen-feedback-classifier"
DATA_ID = "nprasann/synthetic-citizen-feedback-dataset"
HEADER = f"""---
language: en
license: apache-2.0
library_name: transformers
base_model: distilbert-base-uncased
pipeline_tag: text-classification
tags: [municipal-services, synthetic-data, distilbert]
datasets: [{DATA_ID}]
metrics: [accuracy, f1, precision, recall]
---
"""


def results(scores):
    if not scores:
        return "Pending generation and training. No held-out results are available."
    text = f"""Accuracy {scores['accuracy']:.2%} · Macro F1 {scores['macro avg']['f1-score']:.4f} · Weighted F1 {scores['weighted avg']['f1-score']:.4f}

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
"""
    for label in LABELS:
        row = scores[label]
        text += f"| {label} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |\n"
    text += "\n### Confusion matrix\n\nRows show true classes. Columns show predictions in the same numbered order.\n\n"
    text += "| Class |" + "|".join(map(str, range(1, 11))) + "|\n|" + "---|"*11 + "\n"
    for i, (label, row) in enumerate(zip(LABELS, scores["confusion_matrix"]), 1):
        text += f"| {i} {label} |" + "|".join(map(str, row)) + "|\n"
    return text


def main():
    manifest = Path("data/generation.json")
    metrics = Path("model/eval_metrics.json")
    info = json.loads(manifest.read_text()) if manifest.exists() else {}
    scores = json.loads(metrics.read_text()) if metrics.exists() and info else None
    status = "Evaluated locally" if scores else "Planned release · training and evaluation pending"
    taxonomy = "".join(f"| `{k}` | {scope} | {example} |\n" for k, (scope, example) in SCOPES.items())
    n = info.get("per_label", 150)
    body = f"""# Citizen feedback classifier

**{status}**

DistilBERT assigns one English municipal message to a service queue. The intended use is assisted routing for human review. For example, a resident disputing a water charge needs the billing team, while a resident reporting low pressure needs the water utility.

Project links · [Code](https://github.com/nprasann/synthetic-citizen-feedback-classifier) · [Model](https://huggingface.co/{MODEL_ID}) · [Dataset](https://huggingface.co/datasets/{DATA_ID})

## Routing guide

Use the requested remedy. If two requests have equal priority, use the first explicit request and flag the message for human review.

| Queue | Scope and boundary | Illustrative scenario |
|---|---|---|
{taxonomy}
## Synthetic corpus

{'Recorded run' if info else 'Target'} · {10*n:,} messages across ten categories, {n} per category. Each category contributes {8*n//10} training, {n//10} validation and {n//10} test messages. Totals are {8*n:,} / {n} / {n} (80/10/10).

Built with Llama · Ollama tag `{info.get('model', MODEL)}` with `{json.dumps(info.get('options', OPTIONS))}`. Batch seeds start at {info.get('seed',42)} plus 100 times the zero-based class index plus the batch index.

The [generator](https://github.com/nprasann/synthetic-citizen-feedback-classifier/blob/main/src/feedback_classifier/generate.py) requests 15 fictional messages per batch using the queue scope and rotating situations. It mixes terse mobile notes and emails, four tones and different levels of detail. The requested queue supplies the label. Staff messages focus on employee behavior. General feedback focuses on citywide participation and communication. Cleanup strips list markers, common channel prefixes, house numbers and phone-like patterns, rejects malformed or sensitive-looking entries and deduplicates globally ignoring punctuation, spaces and case. The [screening rules](https://github.com/nprasann/synthetic-citizen-feedback-classifier/blob/main/src/feedback_classifier/review.py) require a topic term and exclude common overlaps such as park litter. This can favor obvious vocabulary and remove difficult cases. Each class is shuffled separately before splitting. Ollama versions and hardware can change generated wording even with fixed seeds.

## Architecture and provenance

The encoder reads up to 160 WordPiece tokens. A sequence classification head maps the first token representation to ten logits. Softmax ranks the queues. The run uses DistilBERT revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, Ollama 0.40.26 and Llama manifest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`. See the [Llama 3.1 license](https://www.llama.com/llama3_1/license/) for the generator terms.

## Limitations and responsible use

The training design relies entirely on synthetic Llama-generated messages. Prompt patterns can inflate scores, similar paraphrases may cross splits and the generator can misunderstand a queue. Balanced classes do not reflect local demand. Confidence scores are uncalibrated. Validate and fine-tune on anonymized local feedback before production, auditing errors across dialects and accessibility needs. Keep people responsible for decisions. Never use this system for emergency dispatch or eligibility decisions.
"""
    extra = f"""
## Test performance

{results(scores)}

## Quick inference after publication

```python
from transformers import pipeline

route = pipeline("text-classification", model="{MODEL_ID}")
print(route("Our recycling cart was skipped again.", truncation=True, max_length=160))
```
"""
    if scores:
        history = json.loads(Path("model/history.json").read_text())
        extra += "\n## Training history\n\n| Epoch | Mean logged training loss | Validation loss | Validation macro F1 |\n|---|---:|---:|---:|\n"
        for record in history:
            if "eval_loss" in record:
                epoch = record["epoch"]
                losses = [r["loss"] for r in history if "loss" in r and epoch-1 < r["epoch"] <= epoch]
                mean = f"{sum(losses)/len(losses):.4f}" if losses else "n/a"
                extra += f"| {epoch:g} | {mean} | {record['eval_loss']:.4f} | {record['eval_f1_macro']:.4f} |\n"
    guide = Path("docs/guide.md").read_text()
    Path("README.md").write_text(body + extra + "\n" + guide)
    Path("model").mkdir(exist_ok=True)
    Path("model/README.md").write_text(HEADER + body + extra + "\n" + guide.split("## Release checks")[0].rstrip() + "\n")
    Path("data/README.md").write_text("""---
language: en
license: other
task_categories: [text-classification]
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: validation
    path: validation.jsonl
  - split: test
    path: test.jsonl
---
""" + body.replace("# Citizen feedback classifier", "# Synthetic citizen feedback dataset") +
        "\nEach JSON line contains a string `text` and a string `label` from the routing guide.\n")


if __name__ == "__main__":
    main()
