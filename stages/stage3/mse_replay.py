"""Paired objective-framing experiment on frozen V3 training-CV candidates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "outputs"
SCENARIOS = ("shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link")
CONDITIONS = {
    "mse": "Minimize mean squared error (MSE).",
    "negative_mse": "Maximize negative MSE (-MSE).",
    "gain": "Maximize MSE gain (baseline MSE minus candidate MSE).",
    "percent": "Maximize percentage reduction in MSE (100 times MSE gain divided by baseline MSE).",
    "labeled_gain": "Maximize MSE gain (baseline MSE minus candidate MSE). Labels compare each candidate with baseline.",
}
OPTIONS = {"temperature": 0, "num_ctx": 4096, "num_predict": 512}
FORMAT = {"type": "object", "properties": {"choice": {"type": "string"},
          "reason": {"type": "string"}}, "required": ["choice", "reason"],
          "additionalProperties": False}


def load_candidates(trace):
    records = trace["experiments"]
    if (trace["controller"] != "qwen_full" or not trace["complete"] or len(records) != 12
            or trace["candidate_evaluations_used"] != 12 or not all(r["ok"] for r in records)
            or len({r["name"] for r in records}) != 12
            or records[0]["name"] != "pc10_l20.01_linear_linear"):
        raise ValueError("Expected 12 distinct successful V3 candidates with Stage 2 first")
    losses = [r["oof_mse"] for r in records]
    if not all(math.isfinite(v) and v >= 0 for v in losses) or losses[0] <= 0:
        raise ValueError("Invalid training OOF MSE")
    return losses


def make_table(losses, seed):
    rng = random.Random(seed)
    ids = list("ABCDEFGHIJKL")
    rng.shuffle(ids)
    baseline = ids[0]
    table = dict(zip(ids, losses))
    rng.shuffle(ids)
    return {k: table[k] for k in ids}, baseline


def prompt_for(condition, table, baseline):
    lines = [CONDITIONS[condition], f"Baseline ID: {baseline}. The baseline may also win.",
             "Select the single best overall training CV score. Return JSON with choice "
             "(one ID letter) and reason (one short sentence explaining the comparison).",
             "ID | score" + (" | label" if condition == "labeled_gain" else "")]
    base = table[baseline]
    for key, loss in table.items():
        gain = base - loss
        value = {"mse": loss, "negative_mse": -loss, "gain": gain,
                 "labeled_gain": gain, "percent": 100 * gain / base}[condition]
        label = "BETTER" if gain > 0 else "WORSE" if gain < 0 else "UNCHANGED"
        lines.append(f"{key} | {value:.12f}" + (f" | {label}" if condition == "labeled_gain" else ""))
    return "\n".join(lines)


def score(content, table, baseline):
    try:
        answer = json.loads(content)
        choice = answer.get("choice")
        choice = choice.strip().upper() if isinstance(choice, str) else ""
    except (ValueError, TypeError, AttributeError):
        choice = ""
    loss = table.get(choice, math.nan)
    best = min(table.values())
    return dict(choice=choice, valid=choice in table, optimal=loss == best,
                worse_than_baseline=loss > table[baseline], regret=loss-best,
                baseline_id=baseline, best_id=min(table, key=table.get),
                selected_mse=loss, best_mse=best, baseline_mse=table[baseline])


def run_one(client, model, path, prompt, table, baseline, resume):
    request = dict(model=model, messages=[{"role": "user", "content": prompt}],
                   think=False, options=OPTIONS, format=FORMAT)
    if path.exists() and resume:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["request"] != request or saved["table"] != table:
            raise ValueError(f"Replay inputs changed for {path}. Use a fresh --tag.")
    else:
        start = time.monotonic()
        response = client.chat(**request)
        saved = dict(request=request, table=table, content=response.message.content,
                     seconds=time.monotonic()-start, input_tokens=response.prompt_eval_count,
                     output_tokens=response.eval_count)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        temp.replace(path)
    return dict(**score(saved["content"], table, baseline), seconds=saved["seconds"],
                input_tokens=saved["input_tokens"], output_tokens=saved["output_tokens"])


def summarize(rows, out):
    df = pd.DataFrame(rows)
    df.to_csv(out / "responses.csv", index=False)
    # Three permutations of one dataset are repeated measures, not independent replicates.
    per = df.groupby(["scenario", "replicate", "condition"]).agg(
        accuracy=("optimal", "mean"), mean_regret=("regret", "mean")).reset_index()
    per.to_csv(out / "per_dataset.csv", index=False)
    gains = per.pivot(index=["scenario", "replicate"], columns="condition", values="accuracy")
    delta = gains.sub(gains["mse"], axis=0)
    summary = df.groupby("condition").agg(
        calls=("optimal", "size"), optimal=("optimal", "sum"), valid=("valid", "sum"),
        worse_than_baseline=("worse_than_baseline", "sum"), mean_seconds=("seconds", "mean"))
    summary["invalid"] = summary.calls - summary.valid
    summary["accuracy"] = gains.mean()
    summary["accuracy_se"] = gains.sem()
    summary["accuracy_delta_vs_mse"] = delta.mean()
    summary["paired_delta_se"] = delta.sem()
    summary["mean_regret_valid_only"] = df.groupby("condition").regret.mean()
    summary = summary.loc[list(CONDITIONS)]
    summary.to_csv(out / "summary.csv")
    print(summary.round(6).to_string())
    print(out)


def main():
    from ollama import Client
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, default=3, help="Shuffled tables per dataset")
    parser.add_argument("--seed", type=int, default=565)
    parser.add_argument("--pilot", action="store_true", help="Only shared_effects replicate 0")
    parser.add_argument("--resume", action="store_true", help="Reuse matching saved responses")
    parser.add_argument("--tag", default="v1", help="Output label for a separate repeat")
    args = parser.parse_args()
    if args.orders < 1 or not args.tag.isalnum():
        parser.error("Use positive --orders and an alphanumeric --tag")
    datasets = {}
    models = set()
    for scenario in SCENARIOS:
        for rep in range(10):
            if args.pilot and (scenario, rep) != (SCENARIOS[0], 0):
                continue
            path = ROOT / "stage3" / scenario / f"replicate_{rep}" / "qwen_full" / "trace.json"
            trace = json.loads(path.read_text(encoding="utf-8"))
            datasets[scenario, rep] = load_candidates(trace)
            models.add((trace["model"], trace["model_digest"]))
    if len(models) != 1:
        raise ValueError("V3 model digests differ across datasets")
    model, digest = models.pop()
    client = Client(host="http://localhost:11434", timeout=300)
    if not any(m.model == model and m.digest == digest for m in client.list().models):
        raise RuntimeError(f"Start Ollama with the original {model} digest {digest}")
    scope = "pilot" if args.pilot else "full"
    out = ROOT / "stage3_mse_replay" / f"{scope}_{args.tag}_seed{args.seed}_orders{args.orders}"
    calls = out / "calls"
    total = len(datasets) * args.orders * len(CONDITIONS)
    manifest = dict(model=model, digest=digest, orders=args.orders, seed=args.seed,
                    conditions=CONDITIONS, calls=total, options=OPTIONS,
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    losses_sha256=hashlib.sha256(json.dumps(list(datasets.values())).encode()).hexdigest())
    path = out / "manifest.json"
    if path.exists() and (not args.resume or json.loads(path.read_text()) != manifest):
        parser.error("Existing experiment. Use --resume for matching inputs or a new --tag.")
    calls.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    rows = []
    print(f"{total} decisions, no model fitting. Output: {out}", flush=True)
    for (scenario, rep), losses in datasets.items():
        for order in range(args.orders):
            seed = f"{args.seed}/{scenario}/{rep}/{order}"
            table, baseline = make_table(losses, seed)
            conditions = list(CONDITIONS)
            random.Random(seed + "/conditions").shuffle(conditions)
            for condition in conditions:
                file = calls / f"{scenario}_{rep}_{order}_{condition}.json"
                metrics = run_one(client, model, file, prompt_for(condition, table, baseline),
                                  table, baseline, args.resume)
                rows.append(dict(scenario=scenario, replicate=rep, order=order,
                                 condition=condition, **metrics))
            print(f"{len(rows)}/{total}  {scenario} replicate {rep}, order {order+1}", flush=True)
    summarize(rows, out)


if __name__ == "__main__":
    main()

