"""
Tests for the verification layer's deterministic parts: parsing and
validating the verifier's output, the coverage rule, and the
challenge-then-reverify orchestration in SelfVerificationLoop.

These don't check whether a model judges citations correctly -- that's what
the labeled benchmark in benchmark/ measures against real model calls. They
check that whatever the model returns is handled correctly: malformed or
partial audits are rejected, recoverable shapes are recovered, and only the
right verdicts trigger a challenge.
"""

import json

import pytest

from src.models.schemas import (
    Citation,
    ClauseType,
    EligibilityClause,
    GroundingCheck,
    GroundingVerdict,
    MatchDecision,
    MatchVerdict,
    PatientFact,
    PatientRecord,
    RevisionOutcome,
    RevisionResult,
    TrialCriteria,
)
from src.verification.grounding_verifier import GroundingVerifier, VerifierError
from src.verification.loop import SelfVerificationLoop

# ── _parse_checks ─────────────────────────────────────────────────────────────


def check(clause_id, verdict="grounded", explanation="ok"):
    return {"clause_id": clause_id, "verdict": verdict, "explanation": explanation}


def test_parses_bare_json_array():
    raw = json.dumps([check("inclusion_01"), check("exclusion_01", "misgrounded", "wrong conclusion")])
    checks = GroundingVerifier._parse_checks(raw, {"inclusion_01", "exclusion_01"})
    assert [(c.clause_id, c.verdict) for c in checks] == [
        ("inclusion_01", GroundingVerdict.GROUNDED),
        ("exclusion_01", GroundingVerdict.MISGROUNDED),
    ]


def test_unwraps_single_key_object_wrapper():
    raw = json.dumps({"citations": [check("inclusion_01")]})
    checks = GroundingVerifier._parse_checks(raw, {"inclusion_01"})
    assert checks[0].clause_id == "inclusion_01"


def test_unwraps_single_check_object():
    raw = json.dumps(check("inclusion_01", "hallucinated_citation", "fact does not exist"))
    checks = GroundingVerifier._parse_checks(raw, {"inclusion_01"})
    assert checks[0].verdict == GroundingVerdict.HALLUCINATED_CITATION


def test_rejects_ambiguous_object():
    raw = json.dumps({"a": [check("inclusion_01")], "b": [check("inclusion_02")]})
    with pytest.raises(VerifierError, match="wasn't a single-key wrapper"):
        GroundingVerifier._parse_checks(raw, {"inclusion_01", "inclusion_02"})


def test_partial_audit_is_a_failure_not_a_pass():
    raw = json.dumps([check("inclusion_01")])
    with pytest.raises(VerifierError, match="only audited 1 of 2"):
        GroundingVerifier._parse_checks(raw, {"inclusion_01", "inclusion_02"})


def test_unknown_verdict_is_rejected():
    raw = json.dumps([check("inclusion_01", "probably_fine")])
    with pytest.raises(VerifierError, match="expected schema"):
        GroundingVerifier._parse_checks(raw, {"inclusion_01"})


def test_mangled_explanation_key_is_recovered():
    raw = json.dumps([{"clause_id": "inclusion_01", "verdict": "grounded", "explanala": "age is 62"}])
    checks = GroundingVerifier._parse_checks(raw, {"inclusion_01"})
    assert checks[0].explanation == "age is 62"


def test_non_json_output_is_rejected():
    with pytest.raises(VerifierError):
        GroundingVerifier._parse_checks("I think these all look fine.", {"inclusion_01"})


def test_summarize_rates():
    checks = [
        GroundingCheck(clause_id="a", verdict=GroundingVerdict.GROUNDED, explanation=""),
        GroundingCheck(clause_id="b", verdict=GroundingVerdict.MISGROUNDED, explanation=""),
        GroundingCheck(clause_id="c", verdict=GroundingVerdict.HALLUCINATED_CITATION, explanation=""),
        GroundingCheck(clause_id="d", verdict=GroundingVerdict.GROUNDED, explanation=""),
    ]
    summary = GroundingVerifier.summarize(checks)
    assert summary["total_citations_checked"] == 4
    assert summary["misgrounded_rate"] == 0.25
    assert summary["hallucinated_citation_rate"] == 0.25


# ── verify(): retry on a bad first answer ─────────────────────────────────────


class ScriptedClient:
    """Returns canned model outputs in order and records the prompts it saw."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []

    def complete(self, system_prompt, user_prompt):
        self.prompts.append(user_prompt)
        return self.outputs.pop(0)


@pytest.fixture
def case():
    patient = PatientRecord(
        patient_id="p1", age=62, sex="female",
        facts=[
            PatientFact(fact_id="condition_001", category="condition", description="Stage II NSCLC"),
            PatientFact(fact_id="observation_001", category="observation", description="ECOG 1"),
        ],
    )
    trial = TrialCriteria(
        nct_id="NCT0", title="Demo",
        clauses=[
            EligibilityClause(clause_id="inclusion_01", clause_type=ClauseType.INCLUSION, raw_text="NSCLC"),
            EligibilityClause(clause_id="inclusion_02", clause_type=ClauseType.INCLUSION, raw_text="ECOG 0-1"),
        ],
    )
    decision = MatchDecision(
        patient_id="p1", nct_id="NCT0", overall_verdict=MatchVerdict.ELIGIBLE, summary="eligible",
        citations=[
            Citation(clause_id="inclusion_01", fact_id="condition_001", reasoning="has NSCLC",
                     clause_verdict=MatchVerdict.ELIGIBLE),
            Citation(clause_id="inclusion_02", fact_id="condition_001", reasoning="ECOG fine",
                     clause_verdict=MatchVerdict.ELIGIBLE),
        ],
    )
    return patient, trial, decision


def test_verify_retries_after_partial_audit(case):
    patient, trial, decision = case
    client = ScriptedClient([
        json.dumps([check("inclusion_01")]),                                   # skips one citation
        json.dumps([check("inclusion_01"), check("inclusion_02", "misgrounded")]),
    ])
    checks = GroundingVerifier(client=client).verify(patient, trial, decision)

    assert len(checks) == 2
    assert "previous attempt failed" in client.prompts[1]


def test_verify_gives_up_after_max_attempts(case):
    patient, trial, decision = case
    client = ScriptedClient([json.dumps([check("inclusion_01")])] * 2)
    with pytest.raises(VerifierError):
        GroundingVerifier(client=client).verify(patient, trial, decision)


# ── SelfVerificationLoop ──────────────────────────────────────────────────────


class StubVerifier:
    """First audit flags inclusion_02; the re-audit after revision returns the second script."""

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.seen = []

    def verify(self, patient, trial, decision):
        self.seen.append(decision)
        return self.rounds.pop(0)


class StubMatcher:
    def __init__(self):
        self.challenged = []

    def revise_citation(self, patient, clause, citation, challenge):
        self.challenged.append((clause.clause_id, challenge.verdict))
        revised = citation.model_copy(update={"fact_id": "observation_001", "reasoning": "ECOG 1 is within 0-1"})
        return RevisionResult(
            clause_id=citation.clause_id, original_citation=citation, challenge=challenge,
            outcome=RevisionOutcome.REVISED, revised_citation=revised, response_reasoning="cited the right fact",
        )


def grounding(clause_id, verdict):
    return GroundingCheck(clause_id=clause_id, verdict=verdict, explanation="")


def test_loop_challenges_only_misgrounded_and_hallucinated(case):
    patient, trial, decision = case
    verifier = StubVerifier([
        [grounding("inclusion_01", GroundingVerdict.UNVERIFIABLE),
         grounding("inclusion_02", GroundingVerdict.MISGROUNDED)],
        [grounding("inclusion_01", GroundingVerdict.UNVERIFIABLE),
         grounding("inclusion_02", GroundingVerdict.GROUNDED)],
    ])
    matcher = StubMatcher()

    result = SelfVerificationLoop(matcher, verifier).run(patient, trial, decision)

    assert matcher.challenged == [("inclusion_02", GroundingVerdict.MISGROUNDED)]
    assert [c.fact_id for c in result.final_decision.citations] == ["condition_001", "observation_001"]
    assert len(result.revisions) == 1
    # The revised decision is re-audited, and that audit is what's reported.
    assert verifier.seen[1] is result.final_decision
    assert {c.verdict for c in result.final_checks} == {GroundingVerdict.UNVERIFIABLE, GroundingVerdict.GROUNDED}


def test_loop_leaves_grounded_decision_untouched(case):
    patient, trial, decision = case
    all_grounded = [grounding("inclusion_01", GroundingVerdict.GROUNDED),
                    grounding("inclusion_02", GroundingVerdict.GROUNDED)]
    matcher = StubMatcher()

    result = SelfVerificationLoop(matcher, StubVerifier([all_grounded, all_grounded])).run(patient, trial, decision)

    assert matcher.challenged == []
    assert result.revisions == []
    assert result.final_decision.citations == decision.citations
