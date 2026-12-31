---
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
# Synthetic citizen feedback dataset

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

Each JSON line contains a string `text` and a string `label` from the routing guide.
