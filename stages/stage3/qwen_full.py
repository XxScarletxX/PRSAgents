"""Full-budget Qwen search. Only Qwen chooses configurations and the final model."""
import argparse
import json
import time
from pathlib import Path

from harness import Dataset
from stages.stage2.stage2_baselines import load_experts
from .cv_tools import TrainingCVEvaluator, MAX_CANDIDATE_EVALUATIONS
from .fixed_search import build_candidate_space
from .qwen_prs_agent import _message_dict, _json_text


SYSTEM = """Refine MoEPRS with fixed source scores using training-only three-fold CV.
Each turn you receive all prior results and compact diagnostics. Use exactly one
offered tool. Interpret the evidence and state a brief testable hypothesis before
each evaluation. Explore distinct configurations until the budget is exhausted.
Positive overall MSE gain beats Stage 2. Regional gains alone do not qualify.
Residual curvature can motivate power experts. Score-PC associations can motivate
quadratic gates. Consider regularization and PC count. Do not infer significance
from conditional SE. Only after all evaluations select an eligible model using
overall CV evidence. Validation confirmation is separate and test labels are hidden."""


def evidence(records):
    lines = ["Evaluated: name | overall MSE gain | conditional SE | curvature | strongest score-PC | regional gains"]
    for r in records.values():
        d = r["diagnostics"]
        associations = d["top_residual_score_pc_associations"]
        top = next(iter(associations))
        regions = [round(x["paired_mse_gain"], 6) for x in d["ancestry_region_metrics"].values()]
        lines.append(f"{r['name']} | {r['paired_mse_gain']:.7g} | {r['conditional_gain_se']:.5g} | "
                     f"{d['residual_genetic_squared_correlation']:.4g} | {top}={associations[top]:.4g} | {regions}")
    return "\n".join(lines)


def run_full(dataset, out, client, model="qwen3:8b", model_digest=None, seed=0, max_turns=24):
    start = time.monotonic()
    budget = MAX_CANDIDATE_EVALUATIONS
    cv = TrainingCVEvaluator(dataset, budget=budget, seed=seed)
    space = build_candidate_space()
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    trace = dict(controller="qwen_full", model=model, model_digest=model_digest,
                 seed=seed, candidate_budget=budget, max_turns=max_turns,
                 model_calls=0, tool_calls=0, model_errors=[], turns=[],
                 candidate_space=space, system=SYSTEM, complete=False)
    options = {"temperature": 0, "num_predict": 512, "num_ctx": 4096}
    trace["options"] = options
    selected = None
    error = ""

    def evaluate_variant(choice: int, hypothesis: str) -> str:
        """Evaluate one available numbered configuration. Justify it using prior evidence."""
        if type(choice) is not int or choice not in available:
            raise ValueError(f"Choice {choice!r} unavailable. Choose an untested integer ID.")
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError("State a hypothesis.")
        return _json_text(cv.evaluate(**available[choice], reason=hypothesis))

    def select_variant(name: str, reason: str) -> str:
        """Select an eligible evaluated model by exact name and justify using CV evidence."""
        nonlocal selected
        if name not in eligible:
            raise ValueError("Ineligible model. Copy one exact name from the eligible table. "
                             "A negative gain means higher error than Stage 2.")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Give a reason based on the overall CV gain.")
        selected = dict(name=name, reason=reason)
        return _json_text(selected)

    try:
        for _ in range(max_turns):
            prompt = evidence(cv.records)
            if cv.used < budget:
                tried = [r["config"] for r in cv.records.values()]
                available = {i: c for i, c in enumerate(space) if c not in tried}
                prompt += f"\n{budget - cv.used} evaluations left. Call evaluate_variant. Available choice: n_pc l2_gate gate expert\n"
                prompt += "\n".join(f"{i}: {c['n_pc']} {c['l2_gate']} {c['gate']} {c['expert']}"
                                    for i, c in available.items())
                tool = evaluate_variant
            else:
                eligible = {r["name"]: r["paired_mse_gain"] for r in cv.records.values()
                            if r["eligible_for_selection"]}
                prompt = ("All evaluations complete. Call select_variant using one exact eligible name. "
                          "MAXIMIZE overall gain = Stage 2 MSE minus candidate MSE. "
                          "Larger is better. Zero is the baseline.\nEligible name | overall CV gain\n")
                prompt += "\n".join(f"{name} | {gain:+.8g}" for name, gain in
                                    sorted(eligible.items(), key=lambda pair: -pair[1]))
                tool = select_variant
            if error:
                prompt += "\nPrevious request rejected: " + error
            turn = {"prompt": prompt, "tool": tool.__name__}
            # A deterministic retry with the same tool prompt can repeat a rejected ID.
            # Let Qwen supply the arguments under a grammar limited to untested IDs.
            constrained = bool(error and tool is evaluate_variant)
            request = {"tools": [tool]}
            if constrained:
                prompt += ("\nReturn JSON arguments for evaluate_variant only. Choose a listed "
                           "integer ID and explain its configuration in hypothesis.")
                turn["prompt"] = prompt
                schema = {"type": "object", "additionalProperties": False,
                          "properties": {"choice": {"type": "integer", "enum": list(available)},
                                         "hypothesis": {"type": "string", "minLength": 1}},
                          "required": ["choice", "hypothesis"]}
                turn["retry_schema"] = schema
                request = {"format": schema}
            trace["turns"].append(turn)
            trace["model_calls"] += 1
            response = client.chat(model=model, messages=[{"role": "system", "content": SYSTEM},
                                   {"role": "user", "content": prompt}],
                                   think=False, options=options, **request)
            turn["assistant"] = _message_dict(response.message)
            calls = response.message.tool_calls or []
            trace["tool_calls"] += len(calls)
            error = ""
            try:
                if constrained:
                    arguments = json.loads(response.message.content)
                else:
                    if len(calls) != 1 or calls[0].function.name != tool.__name__:
                        raise ValueError(f"Call only {tool.__name__} exactly once.")
                    arguments = calls[0].function.arguments
                turn["result"] = tool(**arguments)
            except (TypeError, ValueError) as exc:
                error = turn["error"] = str(exc)
            print(f"Turn {trace['model_calls']}: {cv.used}/{budget} evaluations. {error}", flush=True)
            if any(not r["ok"] for r in cv.records.values()):
                raise RuntimeError("Failed CV fit. Full-budget comparison incomplete.")
            if selected:
                break
        if len(cv.predictions) != budget:
            raise RuntimeError("Incomplete full-budget run. Inspect incomplete_trace.json.")
        if not selected:
            selected = dict(name=cv.baseline_name, fallback=True,
                            reason="Turn limit reached after full evaluation without valid selection. Retain Stage 2.")
            print(selected["reason"], flush=True)
        result = cv.finalize(selected["name"], directory)
        trace.update(complete=True, selection=selected, confirmation=result)
        return result
    except Exception as exc:
        trace["model_errors"].append(str(exc))
        raise
    finally:
        trace.update(wall_seconds=time.monotonic()-start, candidate_evaluations_used=cv.used,
                     total_fit_attempts_including_confirmation=cv.fit_count,
                     experiments=list(cv.records.values()))
        path = directory / ("trace.json" if trace["complete"] else "incomplete_trace.json")
        path.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    from ollama import Client
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "scores", "model", "model-digest"):
        parser.add_argument("--" + key, required=True)
    for key in ("replicate", "max-turns", "seed"):
        parser.add_argument("--" + key, required=True, type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scores = Path(args.scores).resolve()
    if args.out.name != "qwen_full":
        parser.error("Output directory must be named qwen_full")
    dataset = load_experts(Dataset(args.data, args.replicate), str(scores))
    run_full(dataset, args.out, Client(host="http://localhost:11434", timeout=300),
             args.model, args.model_digest, args.seed, args.max_turns)
