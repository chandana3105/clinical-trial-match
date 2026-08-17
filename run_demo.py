"""
End-to-end demo: load patients, load a trial, run the matcher agent, then
run the grounding verifier against its output.

Usage (Claude / Anthropic backend -- default):
    export ANTHROPIC_API_KEY=sk-ant-...
    python run_demo.py

Usage (local open-weight model via Ollama -- free, no API key):
    ollama pull llama3.1:8b        # one-time setup
    export TRIAL_MATCHER_BACKEND=ollama
    export OLLAMA_MODEL=llama3.1:8b     # optional, this is the default
    python run_demo.py

By default this loads the offline synthetic trial fixture in sample_data/,
so it runs without needing network access to ClinicalTrials.gov -- only the
LLM backend call itself needs network access (Anthropic's API, or your
local Ollama server on localhost).

Pass --real to instead run against NCT05352035, a real trial pulled live
from ClinicalTrials.gov (see src/data/clinicaltrials_api.py), matched
against two patients written specifically for that trial's actual clauses
(surgical resection status, tumor tissue sample sufficiency, prior
malignancy history) -- proof the pipeline handles real-world eligibility
text, not just a hand-crafted fixture.

    python run_demo.py --real
"""

from __future__ import annotations

import json
import os
import sys

from src.agents.matcher_agent import MatcherAgentError, TrialMatcherAgent
from src.data.clinicaltrials_api import parse_study_response
from src.data.synthea_loader import load_sample_patients
from src.models.schemas import PatientFact, PatientRecord
from src.verification.grounding_verifier import GroundingVerifier

REAL_TRIAL_PATIENTS = [
    PatientRecord(
        patient_id="real-trial-patient-001",
        age=58,
        sex="male",
        facts=[
            PatientFact(fact_id="condition_001", category="condition", description="Early-stage NSCLC (Stage IB), status post radical lobectomy (surgical resection) on 2025-01-15"),
            PatientFact(fact_id="observation_001", category="observation", description="Tumor tissue sample banked (3 blocks) and blood sample collected 2025-01-15, sufficient volume for planned multiomics analysis per lab intake criteria"),
            PatientFact(fact_id="observation_002", category="observation", description="Pre-op CT/PET imaging, clinical-pathologic staging report, and 6-month post-op follow-up visit all on file"),
            PatientFact(fact_id="condition_002", category="condition", description="No history of other malignant tumors"),
            PatientFact(fact_id="observation_003", category="observation", description="No evidence of distant metastasis on pre-operative staging workup"),
            PatientFact(fact_id="procedure_001", category="procedure", description="Written informed consent signed 2025-01-10"),
        ],
    ),
    PatientRecord(
        patient_id="real-trial-patient-002",
        age=45,
        sex="female",
        facts=[
            PatientFact(fact_id="condition_001", category="condition", description="Early-stage NSCLC (Stage IIA), status post radical segmentectomy on 2025-02-20"),
            PatientFact(fact_id="condition_002", category="condition", description="History of breast cancer diagnosed 2015, treated with lumpectomy and radiation, currently in remission"),
            PatientFact(fact_id="observation_001", category="observation", description="Tumor tissue sample: one small biopsy core available, below the volume threshold the lab requires for the full multiomics panel"),
            PatientFact(fact_id="observation_002", category="observation", description="Complete clinical-pathologic and imaging data on file; 6-month follow-up visit scheduled but not yet completed"),
            PatientFact(fact_id="observation_003", category="observation", description="No evidence of distant metastasis on staging CT"),
            PatientFact(fact_id="procedure_001", category="procedure", description="Written informed consent signed 2025-02-15"),
        ],
    ),
]


def load_demo_data(use_real_trial: bool):
    if use_real_trial:
        with open("sample_data/trials/NCT05352035.json", encoding="utf-8") as f:
            study_json = json.load(f)
        trial = parse_study_response(study_json)
        return REAL_TRIAL_PATIENTS, trial, "https://clinicaltrials.gov/study/" + trial.nct_id

    patients = load_sample_patients("sample_data/patients")
    with open("sample_data/trials/NCT99999001.json") as f:
        study_json = json.load(f)
    trial = parse_study_response(study_json)
    return patients, trial, None


def main() -> None:
    use_real_trial = "--real" in sys.argv[1:]

    backend = os.environ.get("TRIAL_MATCHER_BACKEND", "anthropic").lower()
    print("=" * 70)
    print("TRIAL MATCH AGENT - Phase 1 + Phase 2 Demo" + (" (real ClinicalTrials.gov trial)" if use_real_trial else ""))
    label = f" ({os.environ.get('OLLAMA_MODEL', 'llama3.1:8b')})" if backend == "ollama" else ""
    print(f"Backend: {backend}{label}")
    print("=" * 70)

    patients, trial, source_url = load_demo_data(use_real_trial)

    print(f"\nLoaded {len(patients)} patient(s)")
    print(f"Loaded trial: {trial.nct_id} - {trial.title}")
    if source_url:
        print(f"  Source: {source_url}")
    print(f"  {len(trial.clauses)} eligibility clauses parsed\n")

    matcher = TrialMatcherAgent()
    verifier = GroundingVerifier()

    for patient in patients:
        print("-" * 70)
        print(f"PATIENT: {patient.patient_id} (age {patient.age}, {patient.sex})")
        print("-" * 70)

        try:
            decision = matcher.match(patient, trial)
        except MatcherAgentError as e:
            print(f"  [MATCHER ERROR] {e}")
            continue

        print(f"\n  Overall verdict: {decision.overall_verdict.value.upper()}")
        print(f"  Summary: {decision.summary}\n")
        print("  Per-clause citations:")
        for c in decision.citations:
            fact = patient.get_fact(c.fact_id) if c.fact_id else None
            fact_desc = fact.description if fact else "(no fact cited)"
            print(f"    [{c.clause_id}] {c.clause_verdict.value} <- {fact_desc}")
            print(f"        reasoning: {c.reasoning}")

        # --- Phase 2: grounding verification ---------------------------
        print("\n  Running grounding verifier (independent audit)...")
        checks = verifier.verify(patient, trial, decision)
        for check in checks:
            flag = "  " if check.verdict.value == "grounded" else ">>"
            print(f"    {flag} [{check.clause_id}] {check.verdict.value}: {check.explanation}")

        summary = verifier.summarize(checks)
        print(f"\n  Grounding summary: {summary}")
        print()

    print("=" * 70)
    print("Demo complete. See README.md for how to extend this into a full benchmark.")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nDemo failed: {e}", file=sys.stderr)
        backend = os.environ.get("TRIAL_MATCHER_BACKEND", "anthropic").lower()
        if backend == "ollama":
            print(
                "Using the Ollama backend -- make sure Ollama is installed and running, "
                "and that you've pulled the model (e.g. `ollama pull llama3.1:8b`).",
                file=sys.stderr,
            )
        else:
            print(
                "Using the Anthropic backend -- make sure ANTHROPIC_API_KEY is set. "
                "To use a free local model instead, set TRIAL_MATCHER_BACKEND=ollama.",
                file=sys.stderr,
            )
        sys.exit(1)
