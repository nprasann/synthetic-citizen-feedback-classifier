# Citizen feedback classifier

**Evaluated locally**

DistilBERT assigns one English municipal message to a service queue. The intended use is assisted routing for human review. For example, a resident disputing a water charge needs the billing team, while a resident reporting low pressure needs the water utility.

Project links · [Code](https://github.com/nprasann/synthetic-citizen-feedback-classifier) · [Model](https://huggingface.co/nprasann/citizen-feedback-classifier) · [Dataset](https://huggingface.co/datasets/nprasann/synthetic-citizen-feedback-dataset)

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

Recorded run · 1,500 messages across ten categories, 150 per category. Each category contributes 120 training, 15 validation and 15 test messages. Totals are 1,200 / 150 / 150 (80/10/10).

Built with Llama · Ollama tag `llama3.1:8b-instruct-q4_K_M` with `{"temperature": 0.95, "top_p": 0.92, "repeat_penalty": 1.1, "num_predict": 1600, "num_ctx": 4096}`. Batch seeds start at 42 plus 100 times the zero-based class index plus the batch index.

The [generator](https://github.com/nprasann/synthetic-citizen-feedback-classifier/blob/main/src/feedback_classifier/generate.py) requests 15 fictional messages per batch using the queue scope and rotating situations. It mixes terse mobile notes and emails, four tones and different levels of detail. The requested queue supplies the label. Staff messages focus on employee behavior. General feedback focuses on citywide participation and communication. Cleanup strips list markers, common channel prefixes, house numbers and phone-like patterns, rejects malformed or sensitive-looking entries and deduplicates globally ignoring punctuation, spaces and case. The [screening rules](https://github.com/nprasann/synthetic-citizen-feedback-classifier/blob/main/src/feedback_classifier/review.py) require a topic term and exclude common overlaps such as park litter. This can favor obvious vocabulary and remove difficult cases. Each class is shuffled separately before splitting. Ollama versions and hardware can change generated wording even with fixed seeds.

## Architecture and provenance

The encoder reads up to 160 WordPiece tokens. A sequence classification head maps the first token representation to ten logits. Softmax ranks the queues. The run uses DistilBERT revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, Ollama 0.40.26 and Llama manifest `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`. See the [Llama 3.1 license](https://www.llama.com/llama3_1/license/) for the generator terms.

## Limitations and responsible use

The training design relies entirely on synthetic Llama-generated messages. Prompt patterns can inflate scores, similar paraphrases may cross splits and the generator can misunderstand a queue. Balanced classes do not reflect local demand. Confidence scores are uncalibrated. Validate and fine-tune on anonymized local feedback before production, auditing errors across dialects and accessibility needs. Keep people responsible for decisions. Never use this system for emergency dispatch or eligibility decisions.

## Test performance

Accuracy 88.00% · Macro F1 0.8798 · Weighted F1 0.8798

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| roads | 0.8125 | 0.8667 | 0.8387 | 15 |
| safety | 1.0000 | 0.8000 | 0.8889 | 15 |
| waste | 0.7778 | 0.9333 | 0.8485 | 15 |
| parks | 1.0000 | 0.9333 | 0.9655 | 15 |
| utilities | 0.9333 | 0.9333 | 0.9333 | 15 |
| housing | 0.7692 | 0.6667 | 0.7143 | 15 |
| transit | 0.8750 | 0.9333 | 0.9032 | 15 |
| administration | 0.7778 | 0.9333 | 0.8485 | 15 |
| staff_conduct | 1.0000 | 0.8000 | 0.8889 | 15 |
| general_feedback | 0.9375 | 1.0000 | 0.9677 | 15 |

### Confusion matrix

Rows show true classes. Columns show predictions in the same numbered order.

| Class |1|2|3|4|5|6|7|8|9|10|
|---|---|---|---|---|---|---|---|---|---|---|
| 1 roads |13|0|0|0|0|1|1|0|0|0|
| 2 safety |2|12|0|0|0|1|0|0|0|0|
| 3 waste |0|0|14|0|0|1|0|0|0|0|
| 4 parks |0|0|0|14|0|0|0|0|0|1|
| 5 utilities |0|0|0|0|14|0|0|1|0|0|
| 6 housing |1|0|1|0|1|10|0|2|0|0|
| 7 transit |0|0|1|0|0|0|14|0|0|0|
| 8 administration |0|0|1|0|0|0|0|14|0|0|
| 9 staff_conduct |0|0|1|0|0|0|1|1|12|0|
| 10 general_feedback |0|0|0|0|0|0|0|0|0|15|


## Quick inference after publication

```python
from transformers import pipeline

route = pipeline("text-classification", model="nprasann/citizen-feedback-classifier")
print(route("Our recycling cart was skipped again.", truncation=True, max_length=160))
```

## Training history

| Epoch | Mean logged training loss | Validation loss | Validation macro F1 |
|---|---:|---:|---:|
| 1 | 1.3477 | 0.5255 | 0.8926 |
| 2 | 0.2421 | 0.3500 | 0.8937 |
| 3 | 0.0849 | 0.4124 | 0.9000 |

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
