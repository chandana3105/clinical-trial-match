"""
Phase 2 (Option B): the grounding verifier. Backend-agnostic, same as the
matcher agent -- see src/agents/llm_client.py.

This is the piece that turns "the agent cited a fact" into "the agent cited
a fact that actually holds up." It runs as a SEPARATE model call from a
SEPARATE prompt with no visibility into the matcher agent's own reasoning --
only the raw facts, the raw clauses, and the citations to audit. That
separation matters: if the verifier saw the matcher's reasoning text, it
could just be persuaded by confident-sounding language instead of checking
the underlying facts itself.

Worth noting for the open-model path specifically: running the verifier on
a DIFFERENT model than the matcher (e.g. matcher on Llama, verifier on
Qwen, or vice versa) is arguably a stronger design than using the same
model for both -- two different models are less likely to share the same
blind spots. Easy to try once both are running locally: just construct
two OllamaLLMClient instances with different `model` values.
"""

from __future__ import annotations

from src.agents.llm_client import LLMClient, extract_json, get_default_client
from src.agents.prompts import (
    VERIFIER_SYSTEM_PROMPT,
    VERIFIER_USER_TEMPLATE,
    format_citations_block,
    format_clauses_block,
    format_facts_block,
)
from src.models.schemas import (
    GroundingCheck,
    GroundingVerdict,
    MatchDecision,
    PatientRecord,
    TrialCriteria,
)


class VerifierError(Exception):
    """Raised when the verifier's own output fails to parse or validate."""


MAX_ATTEMPTS = 2


class GroundingVerifier:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or get_default_client()

    def verify(
        self, patient: PatientRecord, trial: TrialCriteria, decision: MatchDecision
    ) -> list[GroundingCheck]:
        base_prompt = VERIFIER_USER_TEMPLATE.format(
            facts_block=format_facts_block(patient.facts),
            clauses_block=format_clauses_block(trial.clauses),
            citations_block=format_citations_block(decision.citations),
            citation_count=len(decision.citations),
        )
        expected_ids = {c.clause_id for c in decision.citations}

        # Same rationale as the matcher's retry loop: small local models
        # sometimes audit only a subset of citations (observed: llama3
        # stopping after just the first one) despite explicit instructions.
        # One retry with the specific gap called out recovers most cases.
        last_error: str | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            prompt = base_prompt
            if last_error is not None:
                prompt += (
                    f"\n\nYour previous attempt failed: {last_error}\n"
                    f"Try again. You MUST return one result per citation listed "
                    f"above -- all {len(expected_ids)} of them, not just the first."
                )

            raw_text = self.client.complete(VERIFIER_SYSTEM_PROMPT, prompt)
            try:
                checks = self._parse_checks(raw_text, expected_ids)
                return checks
            except VerifierError as e:
                last_error = str(e)
                if attempt == MAX_ATTEMPTS:
                    raise

        raise VerifierError(last_error)  # pragma: no cover -- loop always returns or raises above

    @classmethod
    def _parse_checks(cls, raw_text: str, expected_ids: set[str]) -> list[GroundingCheck]:
        try:
            parsed = extract_json(raw_text)
        except ValueError as e:
            raise VerifierError(str(e))

        # Smaller local models often deviate from "respond with a bare JSON
        # array" in one of two ways: wrapping it in an object (e.g.
        # {"citations": [...]}), or -- when only auditing a single
        # citation's worth of content in its "head" -- emitting just one
        # check object directly instead of a one-item list. Both are
        # recoverable without losing any information.
        if isinstance(parsed, dict):
            if "clause_id" in parsed:
                parsed = [parsed]
            else:
                list_values = [v for v in parsed.values() if isinstance(v, list)]
                if len(list_values) == 1:
                    parsed = list_values[0]
                else:
                    raise VerifierError(
                        f"Verifier returned a JSON object instead of a list, and it "
                        f"wasn't a single-key wrapper we could unwrap: {parsed}"
                    )

        try:
            checks = [cls._parse_check(item) for item in parsed]
        except (KeyError, ValueError) as e:
            raise VerifierError(f"Verifier JSON not in expected schema: {e}\nParsed: {parsed}")

        # Mirror the matcher's own "no silent skips" rule: a verifier that
        # only audited some of the citations it was given is a failure, not
        # a partial success -- otherwise the coverage gap from e.g. the
        # single-object unwrap above would pass through silently.
        checked_ids = {c.clause_id for c in checks}
        missing = expected_ids - checked_ids
        if missing:
            raise VerifierError(
                f"Verifier only audited {len(checks)} of {len(expected_ids)} citations; "
                f"missing: {sorted(missing)}"
            )

        return checks

    @staticmethod
    def _parse_check(item: dict) -> GroundingCheck:
        clause_id = item["clause_id"]
        verdict = GroundingVerdict(item["verdict"])
        # Some small local models mangle the "explanation" key itself (e.g.
        # merging the verdict word into the key, like "explanala: grounded").
        # The content is still a real explanation string -- fall back to
        # whichever leftover key isn't clause_id/verdict rather than failing.
        if "explanation" in item:
            explanation = item["explanation"]
        else:
            leftover = [k for k in item if k not in ("clause_id", "verdict")]
            if len(leftover) != 1:
                raise KeyError("explanation")
            explanation = item[leftover[0]]
        return GroundingCheck(clause_id=clause_id, verdict=verdict, explanation=explanation)

    @staticmethod
    def summarize(checks: list[GroundingCheck]) -> dict:
        """Quick aggregate stats -- this is what feeds your benchmark numbers."""
        total = len(checks)
        counts = {v.value: 0 for v in GroundingVerdict}
        for c in checks:
            counts[c.verdict.value] += 1
        misgrounded_rate = counts[GroundingVerdict.MISGROUNDED.value] / total if total else 0.0
        hallucination_rate = (
            counts[GroundingVerdict.HALLUCINATED_CITATION.value] / total if total else 0.0
        )
        return {
            "total_citations_checked": total,
            "counts": counts,
            "misgrounded_rate": round(misgrounded_rate, 3),
            "hallucinated_citation_rate": round(hallucination_rate, 3),
        }
