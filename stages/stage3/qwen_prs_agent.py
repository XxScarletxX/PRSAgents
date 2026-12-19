"""Qwen experiment controller using shared training-CV evidence."""

import argparse
import json
from pathlib import Path
import sys
import time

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


def _json_text(value):
    return json.dumps(value, separators=(",", ":"), default=str)


def _message_dict(message):
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    if isinstance(message, dict):
        return message
    return {"role": getattr(message, "role", "assistant"),
            "content": getattr(message, "content", "")}


def run_agent(dataset, out, model="qwen3:8b", model_digest=None, budget=12,
              max_turns=24, seed=0, client=None, offline_smoke=False):
    if not 1 <= budget <= MAX_CANDIDATE_EVALUATIONS:
        raise ValueError(f"Budget must be between 1 and {MAX_CANDIDATE_EVALUATIONS}")
    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    started = time.monotonic()
    evaluator = TrainingCVEvaluator(dataset, budget=budget, seed=seed)
    baseline = evaluator.records[evaluator.baseline_name]
    selected = None
    model_calls = 0
    tool_calls = 0
    model_errors = []
    selection_events = []

    def evaluate_variant(n_pc: int, l2_gate: float, gate: str,
                         expert: str, hypothesis: str) -> str:
        """Evaluate one permitted configuration on shared training CV.

        The hypothesis explains why this configuration is worth testing.
        Candidate evaluations include all three training-fold fits.
        """
        if selected is not None:
            raise RuntimeError("A candidate has already been selected")
        if not hypothesis.strip():
            raise ValueError("Provide a testable hypothesis for this experiment")
        result = evaluator.evaluate(
            n_pc=n_pc, l2_gate=l2_gate, gate=gate, expert=expert,
            reason=hypothesis)
        return _json_text(result)

    def diagnose_candidate(name: str) -> str:
        """Return held-out residual, ancestry-region, and gate diagnostics."""
        return _json_text(evaluator.diagnose(name))

    def read_experiment_history() -> str:
        """Return tested hypotheses, results, errors, and remaining budget."""
        return _json_text(evaluator.history())

    def select_variant(name: str, reason: str) -> str:
        """Choose an already evaluated candidate before validation confirmation."""
        nonlocal selected
        if selected is not None:
            raise RuntimeError("A candidate has already been selected")
        if name not in evaluator.predictions:
            raise ValueError("Select an evaluated successful candidate")
        candidate = evaluator.records[name]
        if not candidate["eligible_for_selection"]:
            baseline_mse = evaluator.records[evaluator.baseline_name]["oof_mse"]
            raise ValueError(
                f"Candidate OOF MSE {candidate['oof_mse']:.8f} is not better than "
                f"Stage 2 baseline OOF MSE {baseline_mse:.8f}; select Stage 2 or "
                "another candidate with positive paired OOF MSE gain.")
        if not reason.strip():
            raise ValueError("Explain the evidence supporting this selection")
        selected = {"name": name, "reason": reason}
        selection_events.append(dict(selected))
        return _json_text(selected)

    tools = {
        "evaluate_variant": evaluate_variant,
        "diagnose_candidate": diagnose_candidate,
        "read_experiment_history": read_experiment_history,
        "select_variant": select_variant,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are an experimental ML agent refining a fixed-expert MoEPRS. "
                "The candidate space is strictly limited: n_pc in "
                f"{list(PC_COUNTS)}, l2_gate in {list(GATE_PENALTIES)}, gate in "
                f"{list(GATE_FAMILIES)}, expert in {list(EXPERT_FAMILIES)}. "
                "Stage 2 baseline is already evaluated and counts toward the "
                "candidate budget. All evidence is out-of-fold training evidence. "
                "The softmax gate uses PCs only; age, sex, and PCs remain global "
                "covariate effects. Source PRS weights remain fixed. State a "
                "testable hypothesis before each evaluation, use diagnostics and "
                "history, and select only an evaluated candidate. A non-baseline "
                "candidate must have positive paired OOF MSE gain; otherwise retain "
                "Stage 2. Never claim improvement if the returned paired gain is "
                "negative. Residual-PC correlation "
                "alone does not demonstrate a gate defect; check score-by-PC "
                "associations and ancestry-region performance. Residual curvature "
                "against genetic score can motivate the permitted expert power "
                "basis. Do not claim significance from conditional uncertainty. "
                "You have no access to validation or test labels. Validation is used "
                "once after you select, with fallback to Stage 2 if validation MSE "
                "is worse. Test labels are never available."
            ),
        },
        {
            "role": "user",
            "content": "Stage 2 baseline OOF evidence:\n" + _json_text(baseline),
        },
    ]

    if offline_smoke:
        selected = {
            "name": evaluator.baseline_name,
            "reason": "Offline smoke test: retain the evaluated Stage 2 baseline",
        }
    else:
        if client is None:
            from ollama import Client
            client = Client(host="http://localhost:11434", timeout=300)

        for _ in range(max_turns):
            model_calls += 1
            try:
                response = client.chat(
                    model=model,
                    messages=messages,
                    tools=list(tools.values()),
                    think=False,
                    options={"temperature": 0, "num_predict": 2048},
                )
            except Exception as exc:
                model_errors.append(str(exc))
                messages.append({"role": "user", "content":
                                 "The model call failed. Select an evaluated candidate "
                                 "from the available evidence or end with the baseline."})
                break

            assistant_message = response.message
            messages.append(_message_dict(assistant_message))
            if getattr(assistant_message, "content", None):
                print(assistant_message.content, flush=True)

            calls = getattr(assistant_message, "tool_calls", None) or []
            if not calls:
                messages.append({"role": "user", "content":
                                 "Use a registered tool to investigate or select an "
                                 "already evaluated candidate."})
                continue

            for call in calls:
                tool_calls += 1
                tool_name = call.function.name
                arguments = call.function.arguments
                try:
                    if tool_name not in tools:
                        raise ValueError(f"Unregistered tool: {tool_name}")
                    result = tools[tool_name](**arguments)
                except Exception as exc:
                    result = _json_text({"error": str(exc)})
                messages.append({"role": "tool", "tool_name": tool_name,
                                 "content": result})
                print(f"Tool {tool_name} completed.", flush=True)
                if selected is not None:
                    break
            if selected is not None:
                break

    if selected is None:
        selected = {
            "name": evaluator.baseline_name,
            "reason": "Fallback: no valid candidate was finalized before the turn limit or model error",
        }
        selection_events.append(dict(selected))

    result = evaluator.finalize(selected["name"], out)
    output_dir = Path(out)
    trace = {
        "controller": "ollama_qwen" if not offline_smoke else "offline_smoke",
        "model": model,
        "model_digest": model_digest or "not recorded",
        "offline_smoke": offline_smoke,
        "seed": seed,
        "candidate_budget": budget,
        "max_turns": max_turns,
        "candidate_evaluations_used": evaluator.used,
        "total_fit_attempts_including_confirmation": evaluator.fit_count,
        "model_calls": model_calls,
        "tool_calls": tool_calls,
        "model_errors": model_errors,
        "wall_seconds": time.monotonic() - started,
        "candidate_space": {
            "n_pc": list(PC_COUNTS),
            "l2_gate": list(GATE_PENALTIES),
            "gate": list(GATE_FAMILIES),
            "expert": list(EXPERT_FAMILIES),
        },
        "selection_rule": (
            "Qwen may select Stage 2 or a candidate with positive paired OOF MSE gain; "
            "validation is used once to fall back if candidate MSE is worse"),
        "evaluation_protocol": "three-fold OOF within training; one validation confirmation",
        "selection_events": selection_events,
        "confirmation": result,
        "experiments": list(evaluator.records.values()),
        "messages": messages,
    }
    (output_dir / "trace.json").write_text(json.dumps(trace, indent=2, default=str) + "\n")
    print(f"Selected {result['selected']} after {evaluator.used} candidate evaluations "
          f"and {evaluator.fit_count} fitting attempts.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--data", default="data/shared_effects")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--model-digest", help="Digest copied from `ollama list`")
    parser.add_argument("--scores", help="Optional Stage 1 target_scores.csv")
    parser.add_argument("--budget", type=int, default=MAX_CANDIDATE_EVALUATIONS)
    parser.add_argument("--max-turns", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("outputs/qwen_agent"))
    parser.add_argument("--offline-smoke", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.budget <= MAX_CANDIDATE_EVALUATIONS:
        parser.error(f"--budget must be between 1 and {MAX_CANDIDATE_EVALUATIONS}")
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")

    project_dir = args.project.resolve()
    sys.path.insert(0, str(project_dir))
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_dir / data_path
    scores_path = args.scores
    if scores_path and not Path(scores_path).is_absolute():
        scores_path = str(project_dir / scores_path)

    dataset = load_experts(Dataset(str(data_path), args.replicate), scores_path)
    output_dir = args.out if args.out.is_absolute() else project_dir / args.out
    run_agent(
        dataset,
        output_dir,
        model=args.model,
        model_digest=args.model_digest,
        budget=args.budget,
        max_turns=args.max_turns,
        seed=args.seed,
        offline_smoke=args.offline_smoke,
    )


if __name__ == "__main__":
    main()