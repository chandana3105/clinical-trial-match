"""
Phase 3 evaluation: does the self-verification loop actually reduce the
misgrounded/hallucinated rate that survives to a final decision, compared
to Phase 2's one-shot verifier, on the same 54-case hand-labeled benchmark?

This asks a different question than benchmark/run_benchmark.py. That script
asks "does the verifier correctly LABEL each citation." This one asks
"after the matcher gets a chance to respond to that label, is the citation
now actually correct" -- judged by a fresh, independent verifier pass over
the loop's final decision.

A fresh verifier pass is used as the judge, rather than hand-labeling every
possible revision, because ground truth was authored against the ORIGINAL
citation text and a revision can legitimately produce different (but still
correct) wording or point at a different fact_id. Re-scoring lets a
citation be judged "fixed" on its own merits after revision, not against
an answer key written for the citation it used to be.

Method: for every ground-truth citation labeled "misgrounded" or
"hallucinated_citation" (the cases the loop is supposed to catch and fix),
check whether SelfVerificationLoop's final_checks now call it "grounded".
Phase 2's baseline "fixed rate" is 0% by construction: nothing in that
pipeline ever revisits a citation once the verifier has flagged it.

Usage: same backend env vars as run_benchmark.py.
    python -m benchmark.run_phase3_benchmark

Each scenario now costs up to 3 LLM calls instead of 1 (initial verify,
one revision per challenged citation, final re-verify), so expect roughly
2-3x the wall-clock time of run_benchmark.py on the same backend.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmark.labeled_scenarios import ALL_SCENARIOS
from benchmark.run_benchmark import build_decision
from src.agents.matcher_agent import MatcherAgentError, TrialMatcherAgent
from src.models.schemas import GroundingVerdict
from src.verification.grounding_verifier import GroundingVerifier, VerifierError
from src.verification.loop import CHALLENGEABLE_VERDICTS, SelfVerificationLoop


def run() -> dict:
    matcher = TrialMatcherAgent()
    verifier = GroundingVerifier()
    loop = SelfVerificationLoop(matcher, verifier)

    records: list[dict] = []
    scenario_errors: list[dict] = []

    for i, scenario in enumerate(ALL_SCENARIOS, start=1):
        print(f"[{i}/{len(ALL_SCENARIOS)}] {scenario.scenario_id} ({len(scenario.citations)} citations)...", flush=True)
        decision = build_decision(scenario)
        gt_by_clause = {lc.clause_id: lc.ground_truth for lc in scenario.citations}

        try:
            result = loop.run(scenario.patient, scenario.trial, decision)
        except (VerifierError, MatcherAgentError) as e:
            scenario_errors.append({"scenario_id": scenario.scenario_id, "error": str(e)})
            print(f"    LOOP FAILED: {str(e)[:200]}", flush=True)
            continue

        final_by_clause = {c.clause_id: c for c in result.final_checks}
        revision_by_clause = {r.clause_id: r for r in result.revisions}

        for clause_id, gt in gt_by_clause.items():
            if gt not in CHALLENGEABLE_VERDICTS:
                continue  # Phase 3 only targets cases the loop was supposed to fix

            revision = revision_by_clause.get(clause_id)
            post_loop_check = final_by_clause.get(clause_id)
            records.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "clause_id": clause_id,
                    "ground_truth": gt.value,
                    "was_challenged": revision is not None,
                    "matcher_outcome": revision.outcome.value if revision else None,
                    "post_loop_verdict": post_loop_check.verdict.value if post_loop_check else None,
                    "fixed": bool(post_loop_check and post_loop_check.verdict == GroundingVerdict.GROUNDED),
                }
            )

    return {"records": records, "scenario_errors": scenario_errors}


def print_report(result: dict) -> None:
    records = result["records"]
    total = len(records)
    challenged_records = [r for r in records if r["was_challenged"]]
    unchallenged_records = [r for r in records if not r["was_challenged"]]
    challenged = len(challenged_records)
    revised = sum(1 for r in challenged_records if r["matcher_outcome"] == "revised")
    defended = sum(1 for r in challenged_records if r["matcher_outcome"] == "defended")

    # IMPORTANT: "fixed" is only meaningful among citations the loop actually
    # touched. An unchallenged citation was never revised -- if it shows up
    # "grounded" on the final re-verify anyway, that's the SAME citation
    # getting a different answer from two independent verifier calls, i.e.
    # verifier inconsistency, not anything Phase 3 did. Counting those as
    # "fixed" would credit the loop for work it never performed. Caught this
    # by inspecting a run where 8 of 11 never-challenged citations flipped to
    # "grounded" on the second pass alone -- see README for the full story.
    fixed_among_challenged = sum(1 for r in challenged_records if r["fixed"])
    fixed_when_revised = sum(1 for r in challenged_records if r["fixed"] and r["matcher_outcome"] == "revised")
    fixed_when_defended = sum(1 for r in challenged_records if r["fixed"] and r["matcher_outcome"] == "defended")
    noisy_unchallenged_flips = sum(1 for r in unchallenged_records if r["fixed"])

    print("\n" + "=" * 70)
    print("PHASE 3 RESULTS: does the self-verification loop fix bad citations?")
    print("=" * 70)
    print(f"\n{total} ground-truth misgrounded/hallucinated citations in the labeled set")
    if result["scenario_errors"]:
        print(f"{len(result['scenario_errors'])} scenario(s) failed:")
        for e in result["scenario_errors"]:
            print(f"  - {e['scenario_id']}: {e['error'][:150]}")

    print(f"\nCaught by the initial verifier pass and challenged: {challenged}/{total}")
    print(f"  (the other {total - challenged} were missed by the initial pass -- the loop")
    print(f"   never got a chance to act on them; this is Phase 2's own recall limit)")
    print(f"  -> matcher revised the citation:  {revised}")
    print(f"  -> matcher defended the citation: {defended}")

    fix_rate = fixed_among_challenged / challenged if challenged else None
    print(f"\nFixed AMONG CHALLENGED (the real Phase 3 signal): {fixed_among_challenged}/{challenged}"
          + (f" ({fix_rate:.1%})" if fix_rate is not None else ""))
    print(f"  -> of the ones the matcher revised:  {fixed_when_revised}/{revised}" if revised else "  -> revised: n/a")
    print(f"  -> of the ones the matcher defended: {fixed_when_defended}/{defended}" if defended else "  -> defended: n/a")

    if noisy_unchallenged_flips:
        print(
            f"\nNote: {noisy_unchallenged_flips}/{len(unchallenged_records)} never-challenged citations "
            f"also showed 'grounded' on the final re-verify. These were never touched by the loop, so "
            f"this reflects verifier inconsistency between the two independent passes, not a Phase 3 "
            f"fix -- excluded from the headline number above."
        )

    print("\n--- The comparison that matters ---")
    print("Phase 2 (one-shot, no loop) fixed rate: 0.0% by construction -- nothing ever revisits a flagged citation.")
    print(f"Phase 3 (self-verification loop) fixed rate, among what it actually challenged: "
          + (f"{fix_rate:.1%}" if fix_rate is not None else "n/a"))


def main() -> None:
    import os

    backend = os.environ.get("TRIAL_MATCHER_BACKEND", "anthropic").lower()
    model_label = os.environ.get("OLLAMA_MODEL", "llama3.1:8b") if backend == "ollama" else "claude-sonnet-4-5"
    print(f"Backend: {backend} ({model_label})")

    result = run()
    print_report(result)

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"phase3_run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.write_text(
        json.dumps(
            {
                "backend": backend,
                "model": model_label,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "scenario_errors": result["scenario_errors"],
                "records": result["records"],
            },
            indent=2,
        )
    )
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nPhase 3 benchmark failed: {e}", file=sys.stderr)
        sys.exit(1)
