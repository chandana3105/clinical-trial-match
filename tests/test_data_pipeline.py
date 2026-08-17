"""
Tests for the parts of the pipeline that don't require API calls: data
loading and criteria parsing. The matcher/verifier agents need a live
ANTHROPIC_API_KEY and are exercised via run_demo.py instead -- mocking
LLM calls in unit tests tends to just test the mock, not the integration.
"""

from src.data.clinicaltrials_api import parse_study_response, split_criteria_text
from src.data.synthea_loader import load_synthea_bundle
from src.models.schemas import ClauseType


def test_load_synthea_bundle_extracts_expected_facts():
    patient = load_synthea_bundle("sample_data/patients/patient_001.json")

    assert patient.patient_id == "patient-demo-001"
    assert patient.sex == "female"
    assert patient.age > 0

    categories = {f.category for f in patient.facts}
    assert categories == {"condition", "medication", "observation", "procedure"}

    conditions = [f for f in patient.facts if f.category == "condition"]
    assert any("NSCLC" in c.description for c in conditions)


def test_fact_ids_are_stable_and_unique():
    patient = load_synthea_bundle("sample_data/patients/patient_001.json")
    fact_ids = [f.fact_id for f in patient.facts]
    assert len(fact_ids) == len(set(fact_ids)), "fact_ids must be unique"


def test_get_fact_returns_none_for_unknown_id():
    patient = load_synthea_bundle("sample_data/patients/patient_001.json")
    assert patient.get_fact("condition_999") is None


def test_split_criteria_text_separates_inclusion_and_exclusion():
    raw = (
        "Inclusion Criteria:\n"
        "- Age 18 years or older\n"
        "- Stage II-III NSCLC\n"
        "Exclusion Criteria:\n"
        "- Prior chemotherapy within 6 months\n"
        "- Known EGFR mutation"
    )
    trial = split_criteria_text("NCT00000000", "Test Trial", raw)

    inclusion = [c for c in trial.clauses if c.clause_type == ClauseType.INCLUSION]
    exclusion = [c for c in trial.clauses if c.clause_type == ClauseType.EXCLUSION]

    assert len(inclusion) == 2
    assert len(exclusion) == 2
    assert "Age 18" in inclusion[0].raw_text
    assert "EGFR" in exclusion[1].raw_text


def test_split_criteria_text_handles_missing_exclusion_block():
    raw = "Inclusion Criteria:\n- Age 18 years or older"
    trial = split_criteria_text("NCT00000000", "Test Trial", raw)
    assert len(trial.clauses) == 1
    assert trial.clauses[0].clause_type == ClauseType.INCLUSION


def test_clause_ids_are_unique_per_trial():
    raw = (
        "Inclusion Criteria:\n- A\n- B\n- C\n"
        "Exclusion Criteria:\n- D\n- E"
    )
    trial = split_criteria_text("NCT00000000", "Test Trial", raw)
    clause_ids = [c.clause_id for c in trial.clauses]
    assert len(clause_ids) == len(set(clause_ids))


def test_parse_study_response_end_to_end():
    import json

    with open("sample_data/trials/NCT99999001.json") as f:
        study_json = json.load(f)

    trial = parse_study_response(study_json)
    assert trial.nct_id == "NCT99999001"
    assert len(trial.clauses) == 7  # 4 inclusion + 3 exclusion in the sample fixture
