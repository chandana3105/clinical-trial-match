"""
Core data models for the trial-matching pipeline.

Design principle: every decision the agent makes must be traceable back to
a specific PatientFact and a specific EligibilityClause. If a MatchDecision
can't point to both, it doesn't get emitted. This is the "evidence trail"
requirement that mirrors what Abridge calls Linked Evidence and what
ConcertAI's Cara platform builds around.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Patient side
# ---------------------------------------------------------------------------

class PatientFact(BaseModel):
    """
    A single atomic, citable fact about a patient, pulled from a Synthea
    FHIR bundle (or any structured/unstructured source). Each fact gets a
    stable ID so agent output can cite it directly instead of paraphrasing.
    """
    fact_id: str = Field(..., description="Stable ID, e.g. 'condition_003'")
    category: str = Field(
        ..., description="e.g. 'condition', 'medication', 'observation', 'procedure', 'demographic'"
    )
    description: str = Field(..., description="Human-readable fact, e.g. 'Diagnosed with Stage II NSCLC on 2025-03-14'")
    date_recorded: Optional[date] = None
    raw_source: Optional[str] = Field(
        None, description="Original unprocessed text/FHIR snippet this fact was derived from"
    )


class PatientRecord(BaseModel):
    patient_id: str
    age: int
    sex: str
    facts: list[PatientFact]

    def get_fact(self, fact_id: str) -> Optional[PatientFact]:
        return next((f for f in self.facts if f.fact_id == fact_id), None)


# ---------------------------------------------------------------------------
# Trial side
# ---------------------------------------------------------------------------

class ClauseType(str, Enum):
    INCLUSION = "inclusion"
    EXCLUSION = "exclusion"


class EligibilityClause(BaseModel):
    """
    A single parsed eligibility requirement. `raw_text` preserves the
    original ClinicalTrials.gov wording (which is often ambiguous —
    negations, relative dates, compound and/or logic). `clause_id` lets
    the agent cite exactly which requirement it evaluated against.
    """
    clause_id: str
    clause_type: ClauseType
    raw_text: str


class TrialCriteria(BaseModel):
    nct_id: str
    title: str
    clauses: list[EligibilityClause]


# ---------------------------------------------------------------------------
# Agent output
# ---------------------------------------------------------------------------

class MatchVerdict(str, Enum):
    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    INSUFFICIENT_DATA = "insufficient_data"


class Citation(BaseModel):
    """Links one clause evaluation to the exact patient fact used to decide it."""
    clause_id: str
    fact_id: Optional[str] = Field(
        None, description="None if verdict is insufficient_data for this clause"
    )
    reasoning: str = Field(..., description="One sentence: why this fact satisfies/violates this clause")
    clause_verdict: MatchVerdict


class MatchDecision(BaseModel):
    patient_id: str
    nct_id: str
    overall_verdict: MatchVerdict
    citations: list[Citation] = Field(
        ..., description="Must cover every clause in the trial's criteria — no silent skips"
    )
    summary: str

    def uncited_clauses(self, trial: TrialCriteria) -> list[str]:
        """Sanity check: flag any clause the agent didn't address at all."""
        covered = {c.clause_id for c in self.citations}
        return [c.clause_id for c in trial.clauses if c.clause_id not in covered]


# ---------------------------------------------------------------------------
# Verification layer (Phase 2 — Option B)
# ---------------------------------------------------------------------------

class GroundingVerdict(str, Enum):
    GROUNDED = "grounded"              # citation genuinely supports the conclusion
    MISGROUNDED = "misgrounded"        # citation is real, but doesn't logically justify the verdict
    HALLUCINATED_CITATION = "hallucinated_citation"  # cited fact_id doesn't exist / doesn't say what's claimed
    UNVERIFIABLE = "unverifiable"


class GroundingCheck(BaseModel):
    """
    Output of the verifier for a single Citation. This is the artifact
    that turns 'the agent cited something' into 'the agent cited something
    that actually holds up' — the distinction naive hallucination checks miss.
    """
    clause_id: str
    verdict: GroundingVerdict
    explanation: str


# ---------------------------------------------------------------------------
# Verification loop (Phase 3 — Option C)
# ---------------------------------------------------------------------------

class RevisionOutcome(str, Enum):
    REVISED = "revised"    # matcher changed the citation in response to the challenge
    DEFENDED = "defended"  # matcher kept the same citation, with a direct rebuttal


class RevisionResult(BaseModel):
    """
    Record of one challenge-response round: the verifier's objection to a
    single citation, and how the matcher responded when confronted with it
    directly, before the decision was finalized. Kept as its own artifact
    rather than just overwriting the citation, so the loop's behavior is
    itself inspectable -- did it actually revise things, or mostly defend?
    """
    clause_id: str
    original_citation: Citation
    challenge: GroundingCheck
    outcome: RevisionOutcome
    revised_citation: Citation  # identical to original_citation when outcome is DEFENDED
    response_reasoning: str = Field(
        ..., description="Matcher's explanation for why it revised or is defending"
    )


class LoopResult(BaseModel):
    """
    Output of the Phase 3 self-verification loop: the (possibly revised)
    final decision, a fresh verifier pass over that final decision, and the
    full revision trace -- so "did the loop help" is answerable from the
    artifact itself, not just asserted.
    """
    final_decision: MatchDecision
    final_checks: list[GroundingCheck]
    revisions: list[RevisionResult]
