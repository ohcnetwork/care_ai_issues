"""
Builds the part of the patient record the model checks a prescription against.

Every record gets a short reference ("N1", "A2", ...) that the model cites in its
findings. Short references cost fewer tokens than UUIDs, and the model can only
link records that were sent: an unknown reference is dropped.

No identifiers of the patient (name, phone, address, ids) are sent: only age,
gender and clinical data.
"""

from dataclasses import dataclass, field
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from uuid import UUID

from django.db.models import Q

from care.emr.models.allergy_intolerance import AllergyIntolerance
from care.emr.models.condition import Condition
from care.emr.models.detected_issue import DetectedIssue
from care.emr.models.encounter import Encounter
from care.emr.models.medication_request import MedicationRequest
from care.emr.models.medication_statement import MedicationStatement
from care.emr.models.observation import Observation
from care.utils.time_util import care_now

# Orders in these statuses are, or may become, current therapy.
CHECKED_STATUSES = ("active", "on_hold", "draft")
# Orders of other encounters older than this are not treated as current.
OTHER_ENCOUNTER_ORDER_DAYS = 180
MAX_OTHER_ORDERS = 100
MAX_HOME_MEDICATIONS = 50
MAX_ALLERGIES = 50
MAX_CONDITIONS = 50
MAX_EXISTING_ISSUES = 50
OBSERVATION_SCAN_LIMIT = 300
OBSERVATION_LOOKBACK_DAYS = 30
MAX_OBSERVATIONS = 40
# Free-text notes are cut to this length.
MAX_NOTE_LENGTH = 300

STATEMENT_STATUSES = ("active", "on_hold", "intended")
ALLERGY_STATUSES = ("active",)
CONDITION_STATUSES = ("active", "recurrence", "relapse", "unknown")
EXCLUDED_VERIFICATION = ("refuted", "entered_in_error")

TIMING_UNITS = {
    "s": "second",
    "min": "minute",
    "h": "hour",
    "d": "day",
    "wk": "week",
    "mo": "month",
    "a": "year",
}


@dataclass(frozen=True)
class RecordRef:
    ref: str
    # A DetectedIssueResourceType value, or None for records an issue cannot link.
    resource_type: str | None
    external_id: UUID | None
    # Records with the same identity are the same thing for deduplication:
    # two orders of one drug, or one allergy.
    identity: str


@dataclass
class ExistingIssue:
    category: str
    identities: frozenset[str]


@dataclass
class CheckContext:
    payload: dict
    refs: dict[str, RecordRef] = field(default_factory=dict)
    new_refs: set[str] = field(default_factory=set)


def _empty(value):
    return (
        value is None
        or value is False
        or (isinstance(value, str | list | dict) and not value)
    )


def _clean(data):
    """Drops empty values, so the record costs fewer tokens."""
    if isinstance(data, dict):
        cleaned = {key: _clean(value) for key, value in data.items()}
        return {key: value for key, value in cleaned.items() if not _empty(value)}
    if isinstance(data, list):
        cleaned = [_clean(item) for item in data]
        return [item for item in cleaned if not _empty(item)]
    return data


def _truncate(text, limit=None):
    if not text:
        return None
    limit = limit or MAX_NOTE_LENGTH
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _number(value):
    if value in (None, ""):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return str(value)
    text = format(number.normalize(), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _display(coding):
    if not isinstance(coding, dict):
        return None
    return coding.get("display") or coding.get("code")


def _quantity(quantity):
    if not isinstance(quantity, dict):
        return None
    value = _number(quantity.get("value"))
    if value is None:
        return None
    unit = _display(quantity.get("unit")) or ""
    if isinstance(quantity.get("unit"), str):
        unit = quantity["unit"]
    return f"{value} {unit}".strip()


def _range(dose_range):
    if not isinstance(dose_range, dict):
        return None
    low = _quantity(dose_range.get("low"))
    high = _quantity(dose_range.get("high"))
    if low and high:
        return f"{low} to {high}"
    return low or high


def _period(value, unit):
    unit = TIMING_UNITS.get(unit, unit)
    value = _number(value)
    if value is None:
        return None
    return f"{value} {unit}" + ("" if value == "1" else "s")


def summarize_dosage(instruction):
    """A short, readable form of one FHIR dosage instruction."""
    if not isinstance(instruction, dict):
        return None
    dose_and_rate = instruction.get("dose_and_rate") or {}
    timing = instruction.get("timing") or {}
    repeat = timing.get("repeat") or {}
    frequency = None
    if repeat.get("frequency"):
        every = _period(repeat.get("period"), repeat.get("period_unit"))
        frequency = f"{repeat['frequency']} times every {every}"
    duration = None
    if repeat.get("bounds_duration"):
        bounds = repeat["bounds_duration"]
        duration = _period(bounds.get("value"), bounds.get("unit"))
    elif repeat.get("bounds_period"):
        bounds = repeat["bounds_period"]
        duration = f"{bounds.get('start') or '?'} to {bounds.get('end') or '?'}"
    return _clean(
        {
            "dose": _quantity(dose_and_rate.get("dose_quantity"))
            or _range(dose_and_rate.get("dose_range")),
            "route": _display(instruction.get("route")),
            "method": _display(instruction.get("method")),
            "site": _display(instruction.get("site")),
            "frequency": frequency,
            "timing_code": _display(timing.get("code")),
            "duration": duration,
            "as_needed": instruction.get("as_needed_boolean"),
            "as_needed_for": _display(instruction.get("as_needed_for")),
            "max_dose_per_period": _range(instruction.get("max_dose_per_period")),
            "text": _truncate(instruction.get("text")),
            "patient_instruction": _truncate(instruction.get("patient_instruction")),
            "additional_instructions": [
                _display(item)
                for item in instruction.get("additional_instruction") or []
            ],
        }
    )


def medication_name(medication, product=None):
    if product is not None:
        return product.name
    return _display(medication) or "unnamed medication"


def medication_identity(medication, product_id=None):
    medication = medication or {}
    if product_id:
        return f"product:{product_id}"
    if medication.get("code"):
        return f"med:{medication.get('system') or ''}|{medication['code']}"
    if medication.get("display"):
        return f"med:{medication['display'].strip().lower()}"
    return ""


def request_identity(request: MedicationRequest):
    return medication_identity(request.medication, request.requested_product_id)


class _RefBuilder:
    def __init__(self):
        self.refs: dict[str, RecordRef] = {}
        self.by_external_id: dict[UUID, str] = {}
        self.counters: dict[str, int] = {}

    def add(self, prefix, resource_type, external_id, identity):
        self.counters[prefix] = self.counters.get(prefix, 0) + 1
        ref = f"{prefix}{self.counters[prefix]}"
        # A record with no identity of its own only matches itself.
        identity = identity or f"{resource_type or 'record'}:{external_id or ref}"
        self.refs[ref] = RecordRef(ref, resource_type, external_id, identity)
        if external_id is not None:
            self.by_external_id[external_id] = ref
        return ref


def _order(ref, request: MedicationRequest, encounter: Encounter):
    return _clean(
        {
            "ref": ref,
            "drug": medication_name(request.medication, request.requested_product),
            "code": (request.medication or {}).get("code"),
            "status": request.status,
            "intent": request.intent,
            "priority": request.priority,
            "category": request.category,
            "dosage": [
                summarize_dosage(item) for item in request.dosage_instruction or []
            ],
            "authored_on": request.authored_on.date().isoformat()
            if request.authored_on
            else None,
            "other_encounter": request.encounter_id != encounter.id,
            "note": _truncate(request.note),
        }
    )


def _age(patient):
    if not patient.date_of_birth and not patient.year_of_birth:
        return None
    try:
        return patient.get_age()
    except (TypeError, ValueError):
        return None


def _observation_value(observation: Observation):
    value = observation.value or {}
    if not isinstance(value, dict):
        return _truncate(value, 80)
    if value.get("coding"):
        return _display(value["coding"])
    number = value.get("value")
    if number in (None, ""):
        return None
    unit = _display(value.get("unit")) if value.get("unit") else ""
    return _truncate(f"{_number(number)} {unit or ''}".strip(), 80)


def _observations(patient):
    since = care_now() - timedelta(days=OBSERVATION_LOOKBACK_DAYS)
    rows = (
        Observation.objects.filter(
            patient=patient, effective_datetime__gte=since, is_group=False
        )
        .exclude(status="entered_in_error")
        .only(
            "external_id",
            "main_code",
            "value",
            "interpretation",
            "effective_datetime",
        )
        .order_by("-effective_datetime")[:OBSERVATION_SCAN_LIMIT]
    )
    seen = set()
    for observation in rows:
        name = _display(observation.main_code)
        key = (observation.main_code or {}).get("code") or name
        value = _observation_value(observation)
        if not name or not value or key in seen:
            continue
        seen.add(key)
        yield observation, name, value
        if len(seen) >= MAX_OBSERVATIONS:
            return


def load_existing_issues(encounter: Encounter) -> list[tuple[DetectedIssue, list]]:
    """The issues of the encounter, each with its linked records."""
    issues = list(
        DetectedIssue.objects.filter(encounter=encounter)
        .prefetch_related("resources")
        .order_by("-created_date")[:MAX_EXISTING_ISSUES]
    )
    return [(issue, list(issue.resources.all())) for issue in issues]


def issue_summary(resources):
    """The summary an AI check left in the metadata of an issue's records."""
    for resource in resources:
        metadata = resource.metadata if isinstance(resource.metadata, dict) else {}
        if isinstance(metadata.get("summary"), str):
            return _truncate(metadata["summary"])
    return None


def existing_issue_identities(encounter: Encounter) -> list[ExistingIssue]:
    """What each issue of the encounter is about, to find repeats."""
    loaded = load_existing_issues(encounter)
    request_ids = {
        resource.resource_id
        for _, resources in loaded
        for resource in resources
        if resource.resource_type == "medication_request"
    }
    identities_by_request = {
        external_id: medication_identity(medication, product_id)
        for external_id, medication, product_id in MedicationRequest.objects.filter(
            external_id__in=request_ids
        ).values_list("external_id", "medication", "requested_product_id")
    }
    existing = []
    for issue, resources in loaded:
        identities = set()
        for resource in resources:
            if resource.resource_type == "medication_request":
                identity = identities_by_request.get(resource.resource_id)
            else:
                identity = f"{resource.resource_type}:{resource.resource_id}"
            if identity:
                identities.add(identity)
        existing.append(ExistingIssue(issue.category, frozenset(identities)))
    return existing


def build_context(
    encounter: Encounter, new_requests: list[MedicationRequest]
) -> CheckContext:
    patient = encounter.patient
    builder = _RefBuilder()
    new_ids = [request.id for request in new_requests]
    payload = {
        "patient": _clean({"age": _age(patient), "gender": patient.gender}),
        "encounter": _clean({"class": encounter.encounter_class}),
    }

    new_orders = []
    new_refs = set()
    for request in new_requests:
        ref = builder.add(
            "N", "medication_request", request.external_id, request_identity(request)
        )
        new_refs.add(ref)
        new_orders.append(_order(ref, request, encounter))
    payload["new_orders"] = new_orders

    since = care_now() - timedelta(days=OTHER_ENCOUNTER_ORDER_DAYS)
    other_requests = (
        MedicationRequest.objects.filter(
            patient=patient, status__in=CHECKED_STATUSES, do_not_perform=False
        )
        .filter(Q(encounter=encounter) | Q(authored_on__gte=since))
        .filter(
            Q(requested_product__isnull=True)
            | Q(requested_product__product_type__iexact="medication")
        )
        .exclude(id__in=new_ids)
        .select_related("requested_product")
        .order_by("-authored_on", "-id")[:MAX_OTHER_ORDERS]
    )
    payload["current_orders"] = [
        _order(
            builder.add(
                "M",
                "medication_request",
                request.external_id,
                request_identity(request),
            ),
            request,
            encounter,
        )
        for request in other_requests
    ]

    statements = MedicationStatement.objects.filter(
        patient=patient, status__in=STATEMENT_STATUSES
    ).order_by("-created_date")[:MAX_HOME_MEDICATIONS]
    payload["home_medications"] = [
        _clean(
            {
                # Issues cannot link medication statements: no resource type.
                "ref": builder.add(
                    "H", None, None, medication_identity(statement.medication)
                ),
                "drug": medication_name(statement.medication),
                "status": statement.status,
                "dosage": _truncate(statement.dosage_text),
                "note": _truncate(statement.note),
            }
        )
        for statement in statements
    ]

    allergies = (
        AllergyIntolerance.objects.filter(
            patient=patient, clinical_status__in=ALLERGY_STATUSES
        )
        .exclude(verification_status__in=EXCLUDED_VERIFICATION)
        .order_by("-created_date")[:MAX_ALLERGIES]
    )
    payload["allergies"] = [
        _clean(
            {
                "ref": builder.add(
                    "A",
                    "allergy_intolerance",
                    allergy.external_id,
                    f"allergy_intolerance:{allergy.external_id}",
                ),
                "substance": _display(allergy.code),
                "type": allergy.allergy_intolerance_type,
                "category": allergy.category,
                "criticality": allergy.criticality,
                "verification": allergy.verification_status,
                "note": _truncate(allergy.note),
            }
        )
        for allergy in allergies
    ]

    conditions = (
        Condition.objects.filter(
            patient=patient, clinical_status__in=CONDITION_STATUSES
        )
        .exclude(verification_status__in=EXCLUDED_VERIFICATION)
        .order_by("-created_date")[:MAX_CONDITIONS]
    )
    payload["conditions"] = [
        _clean(
            {
                "ref": builder.add(
                    "C",
                    "condition",
                    condition.external_id,
                    f"condition:{condition.external_id}",
                ),
                "name": _display(condition.code),
                "category": condition.category,
                "severity": condition.severity,
                "status": condition.clinical_status,
                "verification": condition.verification_status,
                "note": _truncate(condition.note),
            }
        )
        for condition in conditions
    ]

    payload["observations"] = [
        _clean(
            {
                "ref": builder.add(
                    "L",
                    "observation",
                    observation.external_id,
                    f"observation:{observation.external_id}",
                ),
                "name": name,
                "value": value,
                "interpretation": _display(observation.interpretation),
                "date": observation.effective_datetime.date().isoformat(),
            }
        )
        for observation, name, value in _observations(patient)
    ]

    payload["existing_issues"] = [
        _clean(
            {
                "category": issue.category,
                "severity": issue.severity,
                "status": issue.status,
                "summary": issue_summary(resources),
                "refs": [
                    builder.by_external_id[resource.resource_id]
                    for resource in resources
                    if resource.resource_id in builder.by_external_id
                ],
            }
        )
        for issue, resources in load_existing_issues(encounter)
    ]
    return CheckContext(payload=_clean(payload), refs=builder.refs, new_refs=new_refs)
