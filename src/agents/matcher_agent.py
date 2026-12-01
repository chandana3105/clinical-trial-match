"""
The matching agent itself. Backend-agnostic -- takes any LLMClient
(Claude via Anthropic, or a local open-weight model via Ollama; see
src/agents/llm_client.py). Structured JSON output is validated against
our Pydantic schemas -- if the model's output doesn't parse cleanly or
cites a fact_id that wasn't actually given to it, we treat that as a
pipeline error rather than silently accepting malformed output. This is
a small but important integrity check: the whole point of this project
is not trusting the model's word for it.
"""

from __future__ import annotations

from src.agents.llm_client import LLMClient, extract_json, get_default_client
from src.agents.prompts import (
    MATCHER_SYSTEM_PROMPT,
    MATCHER_USER_TEMPLATE,
    REVISION_SYSTEM_PROMPT,
    REVISION_USER_TEMPLATE,
    format_clause_line,
    format_clauses_block,
    format_facts_block,
)
from src.models.schemas import (
    Citation,
    EligibilityClause,
    GroundingCheck,
    MatchDecision,
    MatchVerdict,
    PatientRecord,
    RevisionOutcome,
    RevisionResult,
    TrialCriteria,
)


class MatcherAgentError(Exception):
    """Raised when the agent's output fails our integrity checks."""


MAX_ATTEMPTS = 2


class TrialMatcherAgent:
    def __init__(self, client: LLMClient | None = None):
        """
        client: any LLMClient implementation. Defaults to whichever backend
        TRIAL_MATCHER_BACKEND selects (see get_default_client()) -- so
        existing code that just does TrialMatcherAgent() keeps working
        whether that resolves to Claude or a local Ollama model.
        """
        self.client = client or get_default_client()

    def match(self, patient: PatientRecord, trial: TrialCriteria) -> MatchDecision:
        base_prompt = MATCHER_USER_TEMPLATE.format(
            patient_id=patient.patient_id,
            age=patient.age,
            sex=patient.sex,
            facts_block=format_facts_block(patient.facts),
            trial_title=trial.title,
            nct_id=trial.nct_id,
            clauses_block=format_clauses_block(trial.clauses),
        )

        # Small local models occasionally skip clauses despite explicit
        # "address every one" instructions (observed on llama3:latest --
        # not a token-limit issue, the model just stops early). One retry
        # with an explicit list of what was missed recovers most of these
        # without masking a model that's consistently unable to comply.
        last_error: str | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            prompt = base_prompt
            if last_error is not None:
                prompt += (
                    f"\n\nYour previous attempt failed: {last_error}\n"
                    f"Try again. You MUST include every single clause_id listed "
                    f"above in your citations array, with no exceptions -- use "
                    f"\"insufficient_data\" for any you're unsure about rather "
                    f"than omitting them."
                )

            raw_text = self.client.complete(MATCHER_SYSTEM_PROMPT, prompt)
            try:
                parsed = self._parse_json_response(raw_text)
                decision = self._build_decision(patient, trial, parsed)
                self._validate_decision(decision, patient, trial)
                return decision
            except MatcherAgentError as e:
                last_error = str(e)
                if attempt == MAX_ATTEMPTS:
                    raise

        raise MatcherAgentError(last_error)  # pragma: no cover -- loop always returns or raises above

    def revise_citation(
        self,
        patient: PatientRecord,
        clause: EligibilityClause,
        citation: Citation,
        challenge: GroundingCheck,
    ) -> RevisionResult:
        """
        Phase 3: confront the matcher with a specific verifier objection to
        one of its own citations, before the decision is finalized. The
        matcher must either revise the citation or defend it with reasoning
        that actually engages with the objection -- see SelfVerificationLoop
        in src/verification/loop.py for how this gets wired into the
        challenge-before-finalizing cycle.
        """
        base_prompt = REVISION_USER_TEMPLATE.format(
            patient_id=patient.patient_id,
            age=patient.age,
            sex=patient.sex,
            facts_block=format_facts_block(patient.facts),
            clause_line=format_clause_line(clause),
            fact_id=citation.fact_id or "NONE",
            clause_verdict=citation.clause_verdict.value,
            reasoning=citation.reasoning,
            audit_verdict=challenge.verdict.value,
            audit_explanation=challenge.explanation,
        )

        valid_fact_ids = {f.fact_id for f in patient.facts}

        # Same rationale as match()'s retry loop: this prompt is newer and
        # hasn't had the same hardening, and small local models show the
        # same two failure modes here -- dropping a required field, and
        # emitting a bare (unquoted) string value that breaks JSON parsing
        # entirely, e.g. "fact_id": procedure_001 instead of "procedure_001".
        last_error: str | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            prompt = base_prompt
            if last_error is not None:
                prompt += (
                    f"\n\nYour previous attempt failed: {last_error}\n"
                    f"Try again. Respond with ONLY the JSON object -- all four "
                    f"fields present (\"outcome\", \"fact_id\", \"reasoning\", "
                    f"\"clause_verdict\"), and every string value, including "
                    f"fact_id, wrapped in double quotes."
                )

            raw_text = self.client.complete(REVISION_SYSTEM_PROMPT, prompt)
            try:
                parsed = extract_json(raw_text)
                outcome = RevisionOutcome(parsed["outcome"])
                revised_citation = Citation(
                    clause_id=citation.clause_id,
                    fact_id=parsed.get("fact_id"),
                    reasoning=parsed["reasoning"],
                    clause_verdict=MatchVerdict(parsed["clause_verdict"]),
                )
                if revised_citation.fact_id is not None and revised_citation.fact_id not in valid_fact_ids:
                    raise MatcherAgentError(
                        f"Revision cited fact_id '{revised_citation.fact_id}' which "
                        f"does not exist in patient {patient.patient_id}'s record."
                    )

                return RevisionResult(
                    clause_id=citation.clause_id,
                    original_citation=citation,
                    challenge=challenge,
                    outcome=outcome,
                    revised_citation=revised_citation,
                    response_reasoning=parsed["reasoning"],
                )
            except (ValueError, KeyError, MatcherAgentError) as e:
                last_error = str(e) if isinstance(e, MatcherAgentError) else f"{e}\nRaw: {raw_text[:500]}"
                if attempt == MAX_ATTEMPTS:
                    raise MatcherAgentError(f"Revision response not in expected schema: {last_error}")

        raise MatcherAgentError(last_error)  # pragma: no cover -- loop always returns or raises above

    # -- internals ----------------------------------------------------

    @staticmethod
    def _parse_json_response(raw_text: str) -> dict:
        try:
            return extract_json(raw_text)
        except ValueError as e:
            raise MatcherAgentError(str(e))

    @staticmethod
    def _build_decision(patient: PatientRecord, trial: TrialCriteria, parsed: dict) -> MatchDecision:
        try:
            citations = [
                Citation(
                    clause_id=c["clause_id"],
                    fact_id=c.get("fact_id"),
                    reasoning=c["reasoning"],
                    clause_verdict=MatchVerdict(c["clause_verdict"]),
                )
                for c in parsed["citations"]
            ]
            return MatchDecision(
                patient_id=patient.patient_id,
                nct_id=trial.nct_id,
                overall_verdict=MatchVerdict(parsed["overall_verdict"]),
                citations=citations,
                summary=parsed["summary"],
            )
        except (KeyError, ValueError) as e:
            raise MatcherAgentError(
                f"Model returned JSON but not in the expected schema: {e}\nParsed: {parsed}"
            )

    @staticmethod
    def _validate_decision(decision: MatchDecision, patient: PatientRecord, trial: TrialCriteria) -> None:
        """
        Integrity checks the agent's own output must pass before we accept it.
        This is deliberately separate from the Phase 2 grounding verifier --
        this is cheap structural validation (does the cited ID even exist?),
        the verifier does the expensive semantic check (does the citation
        actually justify the conclusion?).
        """
        valid_fact_ids = {f.fact_id for f in patient.facts}
        for citation in decision.citations:
            if citation.fact_id is not None and citation.fact_id not in valid_fact_ids:
                raise MatcherAgentError(
                    f"Agent cited fact_id '{citation.fact_id}' which does not exist "
                    f"in patient {patient.patient_id}'s record. This is exactly the "
                    f"kind of hallucinated citation this pipeline exists to catch."
                )

        missing = decision.uncited_clauses(trial)
        if missing:
            raise MatcherAgentError(
                f"Agent failed to address clause(s): {missing}. Every clause must be evaluated."
            )
