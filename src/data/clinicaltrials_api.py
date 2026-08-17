"""
Client for the ClinicalTrials.gov API v2 (https://clinicaltrials.gov/data-api/api).

This pulls real, live trial data -- no synthetic trials needed, since trial
listings and eligibility text are already public. The interesting problem
isn't fetching this data, it's that ClinicalTrials.gov eligibility criteria
are a single unstructured text blob per trial, e.g.:

    Inclusion Criteria:
    - Age 18 years or older
    - Histologically confirmed Stage II-IIIA NSCLC
    - ECOG performance status 0-1
    Exclusion Criteria:
    - Prior systemic chemotherapy within 6 months
    - Known EGFR mutation

split_criteria_text() below does the naive first-pass parse (splitting on
bullet markers and the Inclusion/Exclusion header). This is intentionally
NOT smart about compound logic, negation depth, or relative date resolution --
that gap is exactly the Phase-A-style problem worth tackling later if you
want to extend this project. For now it produces clean EligibilityClause
objects the matcher agent can reason over individually.

NOTE ON NETWORK ACCESS: clinicaltrials.gov is not reachable from this
sandbox's network allowlist, so this module is written and unit-testable
against saved fixtures (see tests/fixtures/) but the live fetch_trial()
call needs to be run from your own machine or CI, not from here.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from src.models.schemas import ClauseType, EligibilityClause, TrialCriteria

API_BASE = "https://clinicaltrials.gov/api/v2/studies"


def fetch_trial(nct_id: str, timeout: float = 15.0) -> dict[str, Any]:
    """
    Fetch a single study's full record from ClinicalTrials.gov by NCT ID.
    Run this from an environment with network access to clinicaltrials.gov.
    """
    resp = httpx.get(f"{API_BASE}/{nct_id}", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def search_trials(
    condition: str, max_results: int = 20, timeout: float = 15.0
) -> list[dict[str, Any]]:
    """Search for actively-recruiting trials matching a condition keyword."""
    params = {
        "query.cond": condition,
        "filter.overallStatus": "RECRUITING",
        "pageSize": max_results,
    }
    resp = httpx.get(API_BASE, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.json().get("studies", [])


def split_criteria_text(nct_id: str, title: str, criteria_text: str) -> TrialCriteria:
    """
    Naive-parse a ClinicalTrials.gov eligibilityCriteria text blob into
    individual clauses. See module docstring for the known limitation here.
    """
    inclusion_block, exclusion_block = _split_inclusion_exclusion(criteria_text)

    clauses: list[EligibilityClause] = []
    counters = {ClauseType.INCLUSION: 0, ClauseType.EXCLUSION: 0}

    for block, clause_type in [
        (inclusion_block, ClauseType.INCLUSION),
        (exclusion_block, ClauseType.EXCLUSION),
    ]:
        for line in _split_bullets(block):
            counters[clause_type] += 1
            clause_id = f"{clause_type.value}_{counters[clause_type]:02d}"
            clauses.append(
                EligibilityClause(clause_id=clause_id, clause_type=clause_type, raw_text=line)
            )

    return TrialCriteria(nct_id=nct_id, title=title, clauses=clauses)


def _split_inclusion_exclusion(text: str) -> tuple[str, str]:
    """Split raw criteria text into inclusion vs exclusion halves."""
    match = re.search(r"exclusion criteria\s*:?", text, flags=re.IGNORECASE)
    if not match:
        return text, ""
    return text[: match.start()], text[match.end():]


def _split_bullets(block: str) -> list[str]:
    """
    Split a block of criteria text on bullet markers (-, *, numbered lists)
    and drop the "Inclusion Criteria:" header line plus empty lines.
    """
    lines = re.split(r"\n\s*[-*•]\s*|\n\s*\d+\.\s*", block)
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.match(r"^(inclusion|exclusion)\s*criteria\s*:?$", line, flags=re.IGNORECASE):
            continue
        cleaned.append(line)
    return cleaned


def parse_study_response(study_json: dict[str, Any]) -> TrialCriteria:
    """Convert a raw ClinicalTrials.gov v2 API study response into TrialCriteria."""
    protocol = study_json["protocolSection"]
    nct_id = protocol["identificationModule"]["nctId"]
    title = protocol["identificationModule"].get("briefTitle", nct_id)
    criteria_text = protocol.get("eligibilityModule", {}).get("eligibilityCriteria", "")
    return split_criteria_text(nct_id, title, criteria_text)
