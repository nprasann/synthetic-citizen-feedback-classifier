# Citizen feedback classifier

**Planned release · training and evaluation pending**

DistilBERT assigns one English municipal message to a service queue. The intended use is assisted routing for human review. For example, a resident disputing a water charge needs the billing team, while a resident reporting low pressure needs the water utility.

Project destinations · [Code](https://github.com/nprasann/synthetic-citizen-feedback-classifier) · [Model](https://huggingface.co/nprasann/citizen-feedback-classifier) · [Dataset](https://huggingface.co/datasets/nprasann/synthetic-citizen-feedback-dataset)

## Routing guide

Use the requested remedy. If two requests have equal priority, use the first explicit request and flag the message for human review.

| Queue | Scope and boundary | Illustrative scenario |
|---|---|---|
| `roads` | Street surfaces, sidewalks, signals and bridges. Transit service goes to transit. | A curb ramp has crumbled. |
| `safety` | Non-emergency policing, patrols and crime prevention. Physical repairs go to the asset owner. | Residents request patrols after bicycle thefts. |
| `waste` | Trash, recycling, dumping and street litter. Sewer problems go to utilities. | Crews skipped the compost bins twice. |
| `parks` | Park facilities, trails and recreation programs. Use waste for rubbish pickup. | The playground gate will not latch. |
| `utilities` | Water, sewer, drainage and municipal power service. Charges go to administration. | Tap water turned brown overnight. |
| `housing` | Rental conditions, neglected buildings and property code violations. Permit processing goes to administration. | A landlord left a broken heater unrepaired. |
| `transit` | Bus, rail and paratransit operations and stop facilities. Refund requests go to administration. | The last bus leaves before the train arrives. |
| `administration` | Taxes, charges, refunds, licenses and permits. Service outages go to utilities. | A permit renewal fee was charged twice. |
| `staff_conduct` | Requests to address an employee’s behavior or recognize staff. Route unresolved service requests by topic. | A clerk mocked a resident’s accent. |
| `general_feedback` | Citywide suggestions or praise with no specific service or employee target. Topic-specific praise stays with its service. | Publish a citywide resident survey each year. |

## Synthetic corpus

Target · 1,500 messages across ten categories, 150 per category. Each category contributes 120 training, 15 validation and 15 test messages. Totals are 1,200 / 150 / 150 (80/10/10).

Built with Llama · Ollama tag `llama3.1:8b-instruct-q4_K_M` with `{"temperature": 0.95, "top_p": 0.92, "repeat_penalty": 1.1, "num_predict": 1600, "num_ctx": 4096}`. Batch seeds start at 42 plus 100 times the zero-based class index plus the batch index.

The [generator](https://github.com/nprasann/synthetic-citizen-feedback-classifier/blob/main/src/feedback_classifier/generate.py) requests 15 fictional messages per batch using the queue scope and rotating situations. It mixes terse mobile notes and emails, four tones and different levels of detail. The requested queue supplies the label. Cleanup removes numbering and excess whitespace, rejects malformed or sensitive-looking entries and deduplicates globally ignoring punctuation, spaces and case. Each class is shuffled separately before splitting. Ollama versions and hardware can change generated wording even with fixed seeds.

## Limitations and responsible use

The training design relies entirely on synthetic Llama-generated messages. Prompt patterns can inflate scores, similar paraphrases may cross splits and the generator can misunderstand a queue. Balanced classes do not reflect local demand. Confidence scores are uncalibrated. Validate and fine-tune on anonymized local feedback before production, auditing errors across dialects and accessibility needs. Keep people responsible for decisions. Never use this system for emergency dispatch or eligibility decisions.

## Test performance

Pending generation and training. No held-out results are available.

## Quick inference after publication

```python
from transformers import pipeline

route = pipeline("text-classification", model="nprasann/citizen-feedback-classifier")
print(route("Our recycling cart was skipped again.", truncation=True, max_length=160))
```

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
