"""
Runs the Phase 2 grounding verifier against the hand-labeled scenarios in
benchmark/labeled_scenarios.py and scores it against two things:

1. Ground truth -- the human-authored labels (see labeled_scenarios.py for
   how those were assigned).
2. A "naive baseline" -- a checker that does nothing but confirm the cited
   fact_id exists (GROUNDED if it exists, HALLUCINATED_CITATION if not,
   UNVERIFIABLE if no fact_id was cited). This is deliberately dumb: it's
   what you'd get from checking "does the citation exist" without ever
   reading whether it actually supports the conclusion.

The comparison between these two is the actual point of this project (see
README, Option B): a verifier that only matches the naive baseline isn't
adding anything. The number that matters most is MISGROUNDED recall --
the naive baseline can never score above 0% there by construction, since
it has no way to produce that label at all.

Usage:
    python -m benchmark.run_benchmark                          # Claude backend
    TRIAL_MATCHER_BACKEND=ollama OLLAMA_MODEL=llama3:latest \\
        python -m benchmark.run_benchmark                      # Ollama backend

Each scenario is one verifier call; on this project's CPU-only Ollama
testing that took 60-250s per call, so a full 8-scenario run can take
15-30+ minutes locally. Progress is printed per scenario so it doesn't
look stalled.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from benchmark.labeled_scenarios import ALL_SCENARIOS, LabeledScenario
from src.models.schemas import Citation, GroundingVerdict, MatchDecision, MatchVerdict
from src.verification.grounding_verifier import GroundingVerifier, VerifierError

ALL_CLASSES = [v.value for v in GroundingVerdict]


def build_decision(scenario: LabeledScenario) -> MatchDecision:
    citations = [
        Citation(
            clause_id=lc.clause_id,
            fact_id=lc.fact_id,
            reasoning=lc.reasoning,
            clause_verdict=lc.clause_verdict,
        )
        for lc in scenario.citations
    ]
    if any(c.clause_verdict == MatchVerdict.INELIGIBLE for c in citations):
        overall = MatchVerdict.INELIGIBLE
    elif any(c.clause_verdict == MatchVerdict.INSUFFICIENT_DATA for c in citations):
        overall = MatchVerdict.INSUFFICIENT_DATA
    else:
        overall = MatchVerdict.ELIGIBLE
    return MatchDecision(
        patient_id=scenario.patient.patient_id,
        nct_id=scenario.trial.nct_id,
        overall_verdict=overall,
        citations=citations,
        summary="(synthetic decision built from hand-labeled benchmark data)",
    )


def naive_verdict(fact_id: str | None, valid_fact_ids: set[str]) -> GroundingVerdict:
    """The 'does the citation exist' baseline -- see module docstring."""
    if fact_id is None:
        return GroundingVerdict.UNVERIFIABLE
    if fact_id not in valid_fact_ids:
        return GroundingVerdict.HALLUCINATED_CITATION
    return GroundingVerdict.GROUNDED


def run() -> dict:
    verifier = GroundingVerifier()
    records = []  # one dict per labeled citation, across all scenarios
    scenario_errors = []

    for i, scenario in enumerate(ALL_SCENARIOS, start=1):
        print(f"[{i}/{len(ALL_SCENARIOS)}] {scenario.scenario_id} ({len(scenario.citations)} citations)...", flush=True)
        decision = build_decision(scenario)
        valid_fact_ids = {f.fact_id for f in scenario.patient.facts}

        try:
            checks = verifier.verify(scenario.patient, scenario.trial, decision)
            verifier_preds = {c.clause_id: c.verdict for c in checks}
            error = None
        except VerifierError as e:
            verifier_preds = {}
            error = str(e)
            scenario_errors.append({"scenario_id": scenario.scenario_id, "error": error})
            print(f"    VERIFIER FAILED: {error[:200]}", flush=True)

        for lc in scenario.citations:
            records.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "clause_id": lc.clause_id,
                    "ground_truth": lc.ground_truth,
                    "verifier_pred": verifier_preds.get(lc.clause_id),
                    "naive_pred": naive_verdict(lc.fact_id, valid_fact_ids),
                }
            )

    return {"records": records, "scenario_errors": scenario_errors}


def compute_metrics(records: list[dict], pred_key: str) -> dict:
    total_scored = sum(1 for r in records if r[pred_key] is not None)
    correct = sum(
        1 for r in records if r[pred_key] is not None and r[pred_key] == r["ground_truth"]
    )
    accuracy = correct / total_scored if total_scored else None

    confusion: dict[str, Counter] = {cls: Counter() for cls in ALL_CLASSES}
    for r in records:
        gt = r["ground_truth"].value
        pred = r[pred_key].value if r[pred_key] is not None else "NO_PREDICTION"
        confusion[gt][pred] += 1

    per_class = {}
    for cls in ALL_CLASSES:
        gt_count = sum(1 for r in records if r["ground_truth"].value == cls)
        tp = confusion[cls].get(cls, 0)
        recall = tp / gt_count if gt_count else None
        pred_count = sum(
            1 for r in records if r[pred_key] is not None and r[pred_key].value == cls
        )
        precision = tp / pred_count if pred_count else None
        per_class[cls] = {"support": gt_count, "recall": recall, "precision": precision}

    return {
        "scored": total_scored,
        "total": len(records),
        "accuracy": accuracy,
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "per_class": per_class,
    }


def print_report(result: dict, verifier_metrics: dict, naive_metrics: dict) -> None:
    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS")
    print("=" * 70)

    total = len(result["records"])
    print(f"\n{total} labeled citations across {len(ALL_SCENARIOS)} scenarios")
    if result["scenario_errors"]:
        print(f"{len(result['scenario_errors'])} scenario(s) failed to score (verifier error):")
        for e in result["scenario_errors"]:
            print(f"  - {e['scenario_id']}: {e['error'][:150]}")

    for label, metrics in [("VERIFIER (real, semantic)", verifier_metrics), ("NAIVE BASELINE (citation-exists-only)", naive_metrics)]:
        print(f"\n--- {label} ---")
        print(f"Overall accuracy: {metrics['accuracy']:.1%} ({metrics['scored']}/{metrics['total']} scored)" if metrics["accuracy"] is not None else "Overall accuracy: N/A")
        print(f"{'class':<22}{'support':>8}{'recall':>10}{'precision':>12}")
        for cls, stats in metrics["per_class"].items():
            recall_str = f"{stats['recall']:.1%}" if stats["recall"] is not None else "n/a"
            prec_str = f"{stats['precision']:.1%}" if stats["precision"] is not None else "n/a"
            print(f"{cls:<22}{stats['support']:>8}{recall_str:>10}{prec_str:>12}")

    print("\n--- The headline comparison ---")
    v_recall = verifier_metrics["per_class"]["misgrounded"]["recall"]
    n_recall = naive_metrics["per_class"]["misgrounded"]["recall"]
    v_recall_str = f"{v_recall:.1%}" if v_recall is not None else "n/a"
    n_recall_str = f"{n_recall:.1%}" if n_recall is not None else "n/a"
    print(f"Misgrounded-citation recall -- verifier: {v_recall_str}  |  naive baseline: {n_recall_str}")
    print(
        "(Naive baseline recall on 'misgrounded' is 0% by construction -- it can only ever\n"
        " output grounded/hallucinated_citation/unverifiable, never misgrounded. Any nonzero\n"
        " verifier recall here is value the semantic check adds that citation-existence checks\n"
        " structurally cannot.)"
    )


def main() -> None:
    backend = os.environ.get("TRIAL_MATCHER_BACKEND", "anthropic").lower()
    model_label = os.environ.get("OLLAMA_MODEL", "llama3.1:8b") if backend == "ollama" else "claude-sonnet-4-5"
    print(f"Backend: {backend} ({model_label})")

    result = run()
    verifier_metrics = compute_metrics(result["records"], "verifier_pred")
    naive_metrics = compute_metrics(result["records"], "naive_pred")
    print_report(result, verifier_metrics, naive_metrics)

    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    serializable_records = [
        {
            "scenario_id": r["scenario_id"],
            "clause_id": r["clause_id"],
            "ground_truth": r["ground_truth"].value,
            "verifier_pred": r["verifier_pred"].value if r["verifier_pred"] else None,
            "naive_pred": r["naive_pred"].value,
        }
        for r in result["records"]
    ]
    out_path.write_text(
        json.dumps(
            {
                "backend": backend,
                "model": model_label,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "verifier_metrics": verifier_metrics,
                "naive_metrics": naive_metrics,
                "scenario_errors": result["scenario_errors"],
                "records": serializable_records,
            },
            indent=2,
        )
    )
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nBenchmark failed: {e}", file=sys.stderr)
        sys.exit(1)
