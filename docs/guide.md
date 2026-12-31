## Reproduce the run

Use Python 3.11 and start Ollama with the selected model already installed. Run these commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
pytest
ollama list
python -m feedback_classifier.generate
for split in train validation test; do
  python -m feedback_classifier.data_validate data/$split.jsonl || exit 1
done
python -m feedback_classifier.train --train data/train.jsonl --validation data/validation.jsonl --output-dir model
python -m feedback_classifier.evaluate_model --model-dir model --test data/test.jsonl
python -m feedback_classifier.predict --model-dir model --text "The last two buses passed my stop without slowing down."
python -m feedback_classifier.model_card
```

Use `--model` and `--endpoint` or set `OLLAMA_MODEL` and `OLLAMA_ENDPOINT`. The endpoint defaults to http://localhost:11434. Use a fresh `--output` directory to start over. The generator reuses completed batches in `data/.batches` after an interruption. Only the three split files count as examples. The preview repeats one training item per category.

The trainer uses dynamic padding, 160-token truncation, batch size 8, three epochs, learning rate 5e-5, weight decay 0.01 and seed 42. Transformers chooses the available accelerator, including MPS. Inspect training and validation losses in `model/history.json`. The best validation macro F1 checkpoint supplies the exported weights. Reserve the test split for the final evaluation.

## Release checks

Review the three splits for personal details, repetitive patterns and incorrect routing. Check the metrics and model card. Authenticate with `huggingface-cli login` using a write token for nprasann. Run `python -m feedback_classifier.publish_to_hub --public` once to create both public Hub repositories. GitHub stores code, documentation and JSONL. Model weights belong on the Hub.

The package layout, validation, inference and training code adapt the [MIT-licensed reference](https://github.com/nprasann/synthetic-public-sector-ticket-classifier/tree/55acf6b4d72a2a05cd6a23d13f0fa9d331963442).
