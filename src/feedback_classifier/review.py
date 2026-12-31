"""Review cached Llama candidates before rebuilding the balanced release."""

import json
import re
from pathlib import Path
from .generate import clean, key
from .data_validate import validate_record
from .labels import LABELS

# Broad relevance checks. The generator sometimes drifts into unrelated services.
TERMS = {
    "roads": r"road|street|signal|cross|curb|sidewalk|pavement|traffic|pothole|lane|bridge|intersection|pedestrian|asphalt|roundabout|signage|highway|stop sign|walkway|light|tarmac",
    "safety": r"police|policing|patrol|security|surveill|crime|safety|unsafe|suspicious|thief|theft|stolen|vandal|break.in|robber|mugg|drug|speeding|officer|cops|harass|watch|burgl|assault|reckless|noise|gang|loiter|trespass|camera|drunk|siren|violence",
    "waste": r"trash|waste|garbage|recycl|debris|dump|litter|rubbish|compost|refuse|\bbins?\b|collection|pickup|sanitation|clean.up|cleanup|sweep",
    "parks": r"park\b|parks\b|playground|recreation|sports|field|pool|swim|trail|court|community cent|garden|picnic|basketball|soccer|tennis|play area|gym|bench|hike|hiking|camp|leisure",
    "utilities": r"water|sew|drain|power|electric|outage|hydrant|flood|plumb|pipe|tap|pressure|utility|utilities|blackout|transformer|voltage|faucet|grid|light|storm|leak",
    "housing": r"rent|landlord|tenant|mold|mould|building|hous|apartment|code|proper[t]|abandon|vacant|lease|infest|rodent|pest|heat|inspection|unsafe|dilapidat|neglect|zoning|yard|fence|overgrown|neighbor|roof|condo|violation|residen|structur",
    "transit": r"bus|train|transit|rail|station|schedule|route|subway|metro|shuttle|tram|ferry|transport|platform|paratransit|trolley|commut|passenger|stop|service delay",
    "administration": r"tax|fee|bill|permit|licen|payment|paying|charg|refund|invoice|fine|registration|renewal|application|reimburse|balance|assessment|receipt|account|penalty|appeal|rebate|cost",
    "staff_conduct": r"staff|employee|clerk|rude|attitude|worker|unprofessional|impolite|conduct|officer|customer service|desk|representative|disrespect|helpful|courteous|courtesy|manners|person|inspector|supervisor|shout|yell|ignored|agent|reception|dismiss|kindness|professionali|operator|volunteer|manager|driver|official|team",
    "general_feedback": r"city|community|resident|feedback|council|town|public|neighborhood|municipal|citizen|local|transparen|communication|engagement|website|suggestion|event|survey|participat|outreach|initiative|volunteer|newsletter|appreciate|thank|information|govern",
}


def candidates(label, folder=Path("data/.batches")):
    from .generate import SPECIAL
    prefix = "focused-" if label in SPECIAL else ""
    for batch in range(40):
        path = folder / f"{prefix}{label}-{batch}.json"
        if not path.exists():
            break
        for i, item in enumerate(json.loads(path.read_text())):
            if isinstance(item, dict):
                item = item.get("text")
            if isinstance(item, str):
                yield f"{label}-{batch}-{i}", clean(item)


# Exclude overlapping requests rather than assign an ambiguous target.
EXCLUDE = {
    "roads": r"trash|garbage|street clean|sweeping",
    "safety": r"lighting|street ?light|clean.?up|pothole|sidewalk repair",
    "waste": r"street ?light|lighting|sewer",
    "parks": r"trash|garbage|litter|recycl|dumpster|waste bin",
    "utilities": r"bill|refund|overcharg|street ?light|traffic light",
    "housing": r"permit application|property tax",
    "transit": r"refund|overcharg",
    "administration": r"power outage|water outage",
    "general_feedback": r"pothole|trash|recycl|garbage|sidewalk|street ?light|playground|bus stop|bus route|public transit|traffic signal|police patrol|water bill",
}


def eligible(label, text):
    return (len(text.split()) >= 3 and key(text)
            and not re.search(r"@|https?://|\d{7}|\[|\]|as an ai|\b\d{3}[-. ]\d{3}[-. ]\d{4}\b", text, re.I)
            and not re.search(EXCLUDE.get(label, r"(?!)"), text, re.I)
            and re.search(TERMS[label], text, re.I)
            and not validate_record(dict(text=text, label=label), 1))


if __name__ == "__main__":
    for label in LABELS:
        rows = list(candidates(label))
        if rows:
            print(label, len(rows), len({key(t) for _, t in rows if eligible(label, t)}))
