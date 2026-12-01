"""
Phase 3: the self-verification loop.

Phase 2's GroundingVerifier is a post-hoc audit -- it runs after the matcher
has already finalized a decision, and its findings don't change anything;
they're just reported. This module turns that same verifier into an
in-the-loop challenge step instead: every citation the verifier flags as
misgrounded or hallucinated gets sent back to the matcher agent, which must
either revise it or defend it with reasoning that actually engages with the
objection, before the decision counts as final.

Hypothesis this exists to test (see README): moving verification earlier in
the pipeline, as a challenge the matcher has to answer rather than just a
report card issued afterward, reduces the rate of misgrounded citations
that survive to the final decision, compared to one-shot matching where
nothing is ever revisited.

Scope: only "misgrounded" and "hallucinated_citation" verdicts trigger a
challenge. "unverifiable" is left alone -- there genuinely isn't a fact to
cite, so a revision can't fix that the way it can fix a wrong conclusion
drawn from a real one. This implementation does one challenge round per
citation; nothing stops a caller from feeding the result back through
run() again for a second round, but the retry budget already built into
both agents bounds how expensive that would get.
"""

from __future__ import annotations

from src.agents.matcher_agent import TrialMatcherAgent
from src.models.schemas import (
    Citation,
    GroundingVerdict,
    LoopResult,
    MatchDecision,
    PatientRecord,
    RevisionResult,
    TrialCriteria,
)
from src.verification.grounding_verifier import GroundingVerifier

CHALLENGEABLE_VERDICTS = {GroundingVerdict.MISGROUNDED, GroundingVerdict.HALLUCINATED_CITATION}


class SelfVerificationLoop:
    def __init__(self, matcher: TrialMatcherAgent, verifier: GroundingVerifier):
        self.matcher = matcher
        self.verifier = verifier

    def run(self, patient: PatientRecord, trial: TrialCriteria, decision: MatchDecision) -> LoopResult:
        checks = self.verifier.verify(patient, trial, decision)
        checks_by_clause = {c.clause_id: c for c in checks}
        clauses_by_id = {c.clause_id: c for c in trial.clauses}

        revisions: list[RevisionResult] = []
        final_citations: list[Citation] = []

        for citation in decision.citations:
            check = checks_by_clause.get(citation.clause_id)
            if check is not None and check.verdict in CHALLENGEABLE_VERDICTS:
                result = self.matcher.revise_citation(
                    patient, clauses_by_id[citation.clause_id], citation, check
                )
                revisions.append(result)
                final_citations.append(result.revised_citation)
            else:
                final_citations.append(citation)

        final_decision = decision.model_copy(update={"citations": final_citations})
        final_checks = self.verifier.verify(patient, trial, final_decision)

        return LoopResult(
            final_decision=final_decision,
            final_checks=final_checks,
            revisions=revisions,
        )
