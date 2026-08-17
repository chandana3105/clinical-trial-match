"""
Loads Synthea-generated synthetic patient FHIR bundles and flattens them
into PatientRecord/PatientFact objects the matcher agent can reason over.

Synthea (https://github.com/synthetichealth/synthea) generates realistic
but entirely fake patient histories -- no PHI, no compliance concerns,
which is exactly why it's the standard dataset for this kind of research
prototype. Get real bundles by running the Synthea Java generator locally,
or use the pre-generated sample in sample_data/ to get started immediately
without installing Java.

This loader is intentionally forgiving: real Synthea output has plenty of
FHIR resource types we don't need for trial matching (e.g. Claim, Provenance).
We only extract the clinically meaningful resource types.
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

from src.models.schemas import PatientFact, PatientRecord

# FHIR resourceType -> our category label
RELEVANT_RESOURCE_TYPES = {
    "Condition": "condition",
    "MedicationRequest": "medication",
    "Observation": "observation",
    "Procedure": "procedure",
}


def _safe_date(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        return raw[:10] if len(raw) >= 10 else None


def _describe_condition(resource: dict) -> str:
    code = resource.get("code", {}).get("text") or resource.get("code", {}).get(
        "coding", [{}]
    )[0].get("display", "Unknown condition")
    onset = resource.get("onsetDateTime", "")
    return f"Diagnosed with {code}" + (f" on {onset[:10]}" if onset else "")


def _describe_medication(resource: dict) -> str:
    med = resource.get("medicationCodeableConcept", {}).get("text") or resource.get(
        "medicationCodeableConcept", {}
    ).get("coding", [{}])[0].get("display", "Unknown medication")
    status = resource.get("status", "")
    return f"Medication: {med}" + (f" (status: {status})" if status else "")


def _describe_observation(resource: dict) -> str:
    code = resource.get("code", {}).get("text") or resource.get("code", {}).get(
        "coding", [{}]
    )[0].get("display", "Unknown observation")
    value = resource.get("valueQuantity", {})
    if value:
        val_str = f"{value.get('value', '')} {value.get('unit', '')}".strip()
        return f"{code}: {val_str}"
    value_str = resource.get("valueString") or resource.get(
        "valueCodeableConcept", {}
    ).get("text", "")
    return f"{code}: {value_str}" if value_str else code


def _describe_procedure(resource: dict) -> str:
    code = resource.get("code", {}).get("text") or resource.get("code", {}).get(
        "coding", [{}]
    )[0].get("display", "Unknown procedure")
    performed = resource.get("performedDateTime", "")
    return f"Procedure: {code}" + (f" on {performed[:10]}" if performed else "")


_DESCRIBERS = {
    "Condition": _describe_condition,
    "MedicationRequest": _describe_medication,
    "Observation": _describe_observation,
    "Procedure": _describe_procedure,
}

_DATE_FIELDS = {
    "Condition": "onsetDateTime",
    "MedicationRequest": "authoredOn",
    "Observation": "effectiveDateTime",
    "Procedure": "performedDateTime",
}


def load_synthea_bundle(bundle_path: str | Path) -> PatientRecord:
    """
    Parse a single Synthea FHIR Bundle JSON file into a PatientRecord.

    Synthea's default output is one JSON file per patient, containing a
    FHIR Bundle with a Patient resource plus all their clinical events.
    """
    bundle_path = Path(bundle_path)
    with bundle_path.open() as f:
        bundle = json.load(f)

    entries = bundle.get("entry", [])
    patient_resource = next(
        (e["resource"] for e in entries if e["resource"]["resourceType"] == "Patient"),
        None,
    )
    if patient_resource is None:
        raise ValueError(f"No Patient resource found in {bundle_path}")

    patient_id = patient_resource.get("id", bundle_path.stem)
    birth_date = patient_resource.get("birthDate")
    age = _compute_age(birth_date) if birth_date else -1
    sex = patient_resource.get("gender", "unknown")

    facts: list[PatientFact] = []
    counters: dict[str, int] = {}

    for entry in entries:
        resource = entry.get("resource", {})
        rtype = resource.get("resourceType")
        if rtype not in RELEVANT_RESOURCE_TYPES:
            continue

        category = RELEVANT_RESOURCE_TYPES[rtype]
        counters[category] = counters.get(category, 0) + 1
        fact_id = f"{category}_{counters[category]:03d}"

        describe = _DESCRIBERS[rtype]
        date_field = _DATE_FIELDS[rtype]

        facts.append(
            PatientFact(
                fact_id=fact_id,
                category=category,
                description=describe(resource),
                date_recorded=_safe_date(resource.get(date_field)),
                raw_source=json.dumps(resource)[:500],  # truncated for readability
            )
        )

    return PatientRecord(patient_id=patient_id, age=age, sex=sex, facts=facts)


def _compute_age(birth_date_str: str) -> int:
    birth = datetime.fromisoformat(birth_date_str).date()
    today = datetime.now().date()
    return today.year - birth.year - (
        (today.month, today.day) < (birth.month, birth.day)
    )


def load_sample_patients(sample_dir: str | Path = "sample_data/patients") -> list[PatientRecord]:
    """Convenience loader for the hand-crafted sample bundles shipped in this repo."""
    sample_dir = Path(sample_dir)
    return [load_synthea_bundle(p) for p in sorted(sample_dir.glob("*.json"))]
