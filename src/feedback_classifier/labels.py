"""Stable class order and routing rules shared by the generator and cards."""

SCOPES = {
    "roads": ("Street surfaces, sidewalks, signals and bridges. Transit service goes to transit.", "A curb ramp has crumbled."),
    "safety": ("Non-emergency policing, patrols and crime prevention. Physical repairs go to the asset owner.", "Residents request patrols after bicycle thefts."),
    "waste": ("Trash, recycling, dumping and street litter. Sewer problems go to utilities.", "Crews skipped the compost bins twice."),
    "parks": ("Park facilities, trails and recreation programs. Use waste for rubbish pickup.", "The playground gate will not latch."),
    "utilities": ("Water, sewer, drainage and municipal power service. Charges go to administration.", "Tap water turned brown overnight."),
    "housing": ("Rental conditions, neglected buildings and property code violations. Permit processing goes to administration.", "A landlord left a broken heater unrepaired."),
    "transit": ("Bus, rail and paratransit operations and stop facilities. Refund requests go to administration.", "The last bus leaves before the train arrives."),
    "administration": ("Taxes, charges, refunds, licenses and permits. Service outages go to utilities.", "A permit renewal fee was charged twice."),
    "staff_conduct": ("Requests to address an employee’s behavior or recognize staff. Route unresolved service requests by topic.", "A clerk mocked a resident’s accent."),
    "general_feedback": ("Citywide suggestions or praise with no specific service or employee target. Topic-specific praise stays with its service.", "Publish a citywide resident survey each year."),
}
LABELS = tuple(SCOPES)
ID_TO_LABEL = dict(enumerate(LABELS))
LABEL_TO_ID = {label: i for i, label in ID_TO_LABEL.items()}


def validate_label(label: str) -> str:
    if label not in LABEL_TO_ID:
        raise ValueError(f"Invalid label {label!r}. Allowed labels: {', '.join(LABELS)}")
    return label
