"""Seeded random-order MoE search using the shared training-CV evaluator."""

import argparse
import json
import random
import time
from itertools import product
from pathlib import Path

from harness import Dataset
from stages.stage2.stage2_baselines import load_experts

from .cv_tools import (
    EXPERT_FAMILIES,
    GATE_FAMILIES,
    GATE_PENALTIES,
    MAX_CANDIDATE_EVALUATIONS,
    PC_COUNTS,
    TrainingCVEvaluator,
)


def build_candidate_space():
    """Return every supported configuration, including the Stage 2 baseline."""
    return [
        {"n_pc": n_pc, "l2_gate": penalty, "gate": gate, "expert": expert}
        for n_pc, penalty, gate, expert in product(
            PC_COUNTS, GATE_PENALTIES, GATE_FAMILIES, EXPERT_FAMILIES)
    ]


def run_fixed_search(dataset, out, budget=12, seed=0):
    started = time.monotonic()
    evaluator = TrainingCVEvaluator(dataset, budget=budget, seed=seed)
    candidate_space = build_candidate_space()
    baseline_config = evaluator.BASELINE
    candidates = [config for config in candidate_space if config != baseline_config]
    random.Random(seed).shuffle(candidates)

    evaluation_order = [evaluator.baseline_name]
    for config in candidates:
        if evaluator.used >= evaluator.budget:
            break
        record = evaluator.evaluate(
            **config, reason=f"Seeded random order (seed={seed})")
        evaluation_order.append(record["name"])

    successful = [record for record in evaluator.records.values()
                  if record["ok"] and record["eligible_for_selection"]]
    proposed = min(successful, key=lambda record: record["oof_mse"])
    result = evaluator.finalize(proposed["name"], out)

    output_dir = Path(out)
    metadata = {
        "controller": "seeded random-order search",
        "seed": seed,
        "budget": budget,
        "candidate_evaluations_used": evaluator.used,
        "fit_attempts": evaluator.fit_count,
        "evaluation_order": evaluation_order,
        "candidate_space": candidate_space,
        "selection_rule": (
            "among Stage 2 and candidates with positive paired OOF MSE gain, "
            "choose minimum pooled OOF MSE; then one validation confirmation"),
        "confirmation_rule": result["confirmation_rule"],
        "selected": result["selected"],
        "wall_seconds": time.monotonic() - started,
    }
    (output_dir / "search_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n")
    print(f"Selected {result['selected']} after {evaluator.used} candidate evaluations "
          f"and {evaluator.fit_count} fitting attempts.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", default="data/shared_effects")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--budget", type=int, default=MAX_CANDIDATE_EVALUATIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scores", help="Optional Stage 1 target_scores.csv")
    parser.add_argument("--out", default="outputs/fixed_search")
    args = parser.parse_args()
    if not 1 <= args.budget <= MAX_CANDIDATE_EVALUATIONS:
        parser.error(f"--budget must be between 1 and {MAX_CANDIDATE_EVALUATIONS}")

    dataset = load_experts(Dataset(args.data, args.replicate), args.scores)
    run_fixed_search(dataset, args.out, budget=args.budget, seed=args.seed)


if __name__ == "__main__":
    main()