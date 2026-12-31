"""Generate resumable Ollama batches and deterministic, balanced JSONL splits."""

import argparse
import json
import os
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

from .labels import LABELS, SCOPES

MODEL = "llama3.1:8b-instruct-q4_K_M"
OPTIONS = dict(temperature=0.95, top_p=0.92, repeat_penalty=1.1, num_predict=1600, num_ctx=4096)
PROMPT = """Write fictional English messages from different residents to city hall.
Every message must have one clear primary request within this scope: {scope}
Focus on {focus}. Vary subtopics, specificity, sentence structure and openings.
Mix urgent, neutral, frustrated and polite voices. Include terse phone fragments,
informal notes, specific observations and several multi-sentence emails (max 65 words).
No personal names, exact addresses, contact details, signatures, headings or labels.
Return a JSON object with key "messages" containing 15 distinct strings."""
SPECIAL = {
    "staff_conduct": """Every message must explicitly describe how a city employee treated a resident.
Vary the job (clerk, inspector, driver, receptionist, librarian, municipal worker).
Describe rude behavior, kindness, disrespect, professionalism, dismissiveness or praise.
The only request is staff recognition or investigation of employee conduct.
Never request a service repair. Mention the employee or role in EVERY message.""",
    "general_feedback": """Every message must propose or praise a citywide civic engagement idea.
Write only about citywide communication, resident surveys, transparency, public meetings,
community events, newsletters, city information, participation or community outreach.
Do not mention any specific department, physical repairs or individual employees.""",
}
FOCUS = ("new experiences", "recurring issues", "accessibility", "seasonal changes",
         "requests for follow-up", "weekend experiences", "neighborhood impact",
         "unexpected changes", "constructive proposals", "daily routines")


def clean(text):
    text = re.sub(r"\b\d{1,6}\s+(?=(?:[\w'-]+\s+){1,3}(?:St|Street|Ave|Avenue|Road|Rd|Blvd|Boulevard|Way|Drive|Dr|Lane|Ln|Court|Ct|Place|Pl)\b)", "", text, flags=re.I)
    text = re.sub(r"(?:\+?1[ .-]?)?(?:\(?\d{3}\)?[ .-]?)?\d{3}[ .-]\d{4}\b", "(number removed)", text)
    text = re.sub(r"^\s*(?:[-*•]|\d+[.)]|(?:feedback|message|complaint)\s*:)", "", text, flags=re.I)
    text = re.sub(r"^(?:email|phone|mobile|sms|text message|text|note|subject|fwd|message|complaint|feedback)\s*:\s*", "", text, flags=re.I)
    return " ".join(text.strip(' \n`"“”').split())


def key(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def request_batch(endpoint, model, label, batch, seed):
    prompt = PROMPT.format(scope=SPECIAL.get(label, SCOPES[label][0]), focus=FOCUS[batch % len(FOCUS)])
    payload = dict(model=model, prompt=prompt, stream=False, format="json",
                   options={**OPTIONS, "seed": seed})
    req = Request(endpoint.rstrip("/") + "/api/generate", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=900) as response:
        result = json.load(response)
    try:
        messages = json.loads(result["response"])["messages"]
    except (KeyError, TypeError, ValueError):
        return []
    return messages if isinstance(messages, list) else []


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def generate(args):
    from .review import eligible

    n = args.per_label
    if not 150 <= n <= 200 or n % 10:
        raise ValueError("Use a multiple of ten between 150 and 200.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    seen, preview = set(), []
    splits = dict(train=[], validation=[], test=[])
    settings = dict(model=args.model, options=OPTIONS, seed=args.seed, per_label=n,
                    prompt=PROMPT, focus=list(FOCUS), scopes=[v[0] for v in SCOPES.values()])
    cache = out / ".batches"
    cache.mkdir(exist_ok=True)
    manifest = cache / "settings.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Choose a fresh output directory for changed generation settings.")
    manifest.write_text(json.dumps(settings, indent=2))
    for i, label in enumerate(LABELS):
        rows = []
        for batch in range(40):
            prefix = "focused-" if label in SPECIAL else ""
            path = cache / f"{prefix}{label}-{batch}.json"
            if not path.exists():
                items = request_batch(args.endpoint, args.model, label, batch, args.seed + 100*i + batch)
                path.write_text(json.dumps(items))
            for item in json.loads(path.read_text()):
                if isinstance(item, dict):
                    item = item.get("text")
                if not isinstance(item, str):
                    continue
                text = clean(item)
                row = dict(text=text, label=label)
                if key(text) in seen or not eligible(label, text):
                    continue
                seen.add(key(text))
                rows.append(row)
                if len(rows) == n:
                    break
            print(label, len(rows), flush=True)
            if len(rows) == n:
                break
        if len(rows) != n:
            raise RuntimeError(f"Insufficient valid rows for {label}")
        rng.shuffle(rows)
        preview.append(rows[0])
        splits["train"].extend(rows[:8*n//10])
        splits["validation"].extend(rows[8*n//10:9*n//10])
        splits["test"].extend(rows[9*n//10:])
    for name, rows in splits.items():
        rng.shuffle(rows)
        write_rows(out / f"{name}.jsonl", rows)
    write_rows(out / "preview.jsonl", preview)
    settings["special_scopes"] = SPECIAL
    settings["counts"] = {k: len(v) for k, v in splits.items()}
    (out / "generation.json").write_text(json.dumps(settings, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", MODEL))
    parser.add_argument("--endpoint", default=os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434"))
    parser.add_argument("--per-label", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data"))
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
