#!/usr/bin/env python3
"""One-command COMP565 PRSAgents pipeline runner (run from the project root).

Examples:
    python run_pipeline.py --stage all
    python run_pipeline.py --stage 2 --scenarios shared_effects --replicates 0
    python run_pipeline.py --stage 3 --resume
    python run_pipeline.py --stage all --scenarios shared_effects --replicates 0 --dry-run

Uses the team's *fitted* VIPRS target_scores.csv throughout Stages 2 and 3.
Never silently falls back to the instructor's supplied source scores.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

SCENARIOS = (
    "shared_effects", "ancestry_dependent", "locus_varying", "nonlinear_link"
)
POPS = ("EUR", "AFR", "EAS", "SAS", "AMR")
SIZES = (250, 500, 1000, 2000)
ROOT = Path(__file__).resolve().parent
STAGE1_FILES = [
    "simulate/prs.py", "stages/stage1/stage1_fit.py", "stages/stage1/fit_stage1.py",
    "harness.py", "prsdata.py", "models.py",
]
STAGE2_FILES = [
    "stages/stage2/moeprs.py", "stages/stage2/stage2_baselines.py",
    "harness.py", "prsdata.py", "models.py",
]
STAGE3_FILES = [
    "stages/stage3/cv_tools.py", "stages/stage3/qwen_prs_agent.py",
    "stages/stage3/fixed_search.py", "stages/stage2/moeprs.py",
    "stages/stage2/stage2_baselines.py", "harness.py", "models.py",
]


def parse_replicates(value: str) -> list[int]:
    result: set[int] = set()
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            raise argparse.ArgumentTypeError("Empty replicate number")
        if re.fullmatch(r"\d+", chunk):
            result.add(int(chunk))
        elif re.fullmatch(r"\d+-\d+", chunk):
            lo, hi = map(int, chunk.split("-"))
            if lo > hi:
                raise argparse.ArgumentTypeError(f"Invalid replicate range: {chunk}")
            result.update(range(lo, hi + 1))
        else:
            raise argparse.ArgumentTypeError(f"Invalid replicate specification: {chunk}")
    if not result or min(result) < 0 or max(result) > 9:
        raise argparse.ArgumentTypeError("Replicates must be in 0..9")
    return sorted(result)


def parse_scenarios(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(SCENARIOS)
    items = [s.strip() for s in value.split(",") if s.strip()]
    invalid = [s for s in items if s not in SCENARIOS]
    if not items or invalid:
        raise argparse.ArgumentTypeError(
            "Unknown scenario(s): " + ", ".join(invalid or [value]) +
            ". Choose from " + ", ".join(SCENARIOS)
        )
    return list(dict.fromkeys(items))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(files: Sequence[Path], options: dict) -> str:
    """Signature of current source code + input scores + relevant run arguments."""
    h = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for p in sorted(set(files), key=str):
        if not p.is_file():
            raise FileNotFoundError(f"Required input/code file not found: {p}")
        h.update(str(p.resolve()).encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def verify_csv(path: Path, required_columns: Sequence[str], expected_rows: int) -> None:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or not set(required_columns).issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing expected columns {list(required_columns)}")
        n = 0
        for row in reader:
            n += 1
            if "prediction" in required_columns and not math.isfinite(float(row["prediction"])):
                raise ValueError(f"Non-finite prediction in {path}, line {n + 1}")
        if n != expected_rows:
            raise ValueError(f"{path}: expected {expected_rows} rows, found {n}")


def path_for(args, *parts: str) -> Path:
    return args.output_root.joinpath(*map(str, parts))


def scores_file(args, scenario: str, rep: int) -> Path:
    return path_for(args, "stage1", scenario, f"replicate_{rep}", "target_scores.csv")


def ensure_scores(args, scenario: str, rep: int) -> Path:
    path = scores_file(args, scenario, rep)
    if args.dry_run:
        return path
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing fitted Stage 1 VIPRS scores: {path}\n"
            "Run --stage 1 first for the same scenario/replicate. "
            "This runner never substitutes instructor-supplied scores."
        )
    verify_csv(path, ["iid"] + [f"{p}_viprs" for p in POPS], 4000)
    return path


def log(message: str) -> None:
    print(message, flush=True)


def run_task(args, name: str, module: str, module_args: list[str],
             directory: Path, required: list[Path], inputs: list[Path],
             options: dict, check_predictions: bool = False,
             validate_agent: bool = False) -> None:
    """Execute one module and stamp successful runs for fingerprint-aware resume."""
    command = [sys.executable, "-m", module, *module_args]
    stamp = directory / ".pipeline_run.json"
    if args.dry_run:
        log(f"\n[DRY RUN] {name}\n  " + " ".join(command))
        return
    signature = fingerprint(inputs, {"module": module, "args": module_args, **options})
    if args.resume and stamp.is_file() and all(f.is_file() for f in required):
        try:
            previous = json.loads(stamp.read_text(encoding="utf-8"))
            if previous.get("fingerprint") == signature:
                log(f"[SKIP] {name} (matching code, input scores and parameters)")
                return
        except (ValueError, OSError):
            pass
    log(f"\n[RUN] {name}\n  " + " ".join(command))
    started = time.monotonic()
    subprocess.run(command, cwd=str(ROOT), check=True)
    for file in required:
        if not file.is_file():
            raise FileNotFoundError(f"{name} finished but required output is missing: {file}")
    if check_predictions:
        verify_csv(directory / "selected_predictions.csv", ["iid", "prediction"], 1200)
        verify_csv(directory / "stage2_moe_predictions.csv", ["iid", "prediction"], 1200)
    if validate_agent:
        trace = json.loads((directory / "trace.json").read_text(encoding="utf-8"))
        if trace.get("offline_smoke") or trace.get("tool_calls", 0) == 0:
            raise RuntimeError(
                f"Qwen run {directory} produced no genuine tool calls. "
                "Inspect trace.json before proceeding."
            )
        if trace.get("model_errors"):
            raise RuntimeError(f"Qwen reported model errors; inspect {directory / 'trace.json'}")
    directory.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({
        "fingerprint": signature,
        "task": name,
        "command": command,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "source": "team-fitted VIPRS scores (never supplied fallback)",
    }, indent=2) + "\n", encoding="utf-8")
    log(f"[OK] {name}")


def stage1(args) -> None:
    log("\n========== STAGE 1: FIT SOURCE VIPRS ==========")
    for scenario in args.scenarios:
        for rep in args.replicates:
            dest = path_for(args, "stage1", scenario, f"replicate_{rep}")
            cmd = [f"data/{scenario}", "--replicate", str(rep), "--out", str(dest)]
            run_task(args, f"Stage 1: {scenario} rep {rep}",
                     "stages.stage1.fit_stage1", cmd, dest,
                     [dest / p for p in ("source_weights.npz", "target_scores.csv", "transfer_matrix.csv")],
                     [ROOT / f for f in STAGE1_FILES] +
                     [ROOT / "data" / scenario / "sumstats.npz"],
                     {"stage": 1, "scenario": scenario, "replicate": rep})
        if not args.dry_run:
            summarize_transfer(args, scenario)
    log("Stage 1 complete.")


def summarize_transfer(args, scenario: str) -> None:
    import pandas as pd
    frames = []
    for rep in args.replicates:
        file = path_for(args, "stage1", scenario, f"replicate_{rep}", "transfer_matrix.csv")
        frame = pd.read_csv(file, index_col=0)
        frame["_replicate"] = rep
        frames.append(frame)
    raw = pd.concat(frames)
    values = raw.drop(columns="_replicate")
    group = values.groupby(level=0, sort=False)
    folder = summary_dir(args, "stage1", scenario)
    folder.mkdir(parents=True, exist_ok=True)
    group.mean().to_csv(folder / "transfer_mean.csv")
    group.sem().to_csv(folder / "transfer_se.csv")
    log(f"[SUMMARY] Stage 1 {scenario}: {folder}")


def summary_dir(args, part: str, scenario: str | None = None) -> Path:
    """Keep pilot summaries apart from all-replicate final summaries."""
    all_reps = args.replicates == list(range(10))
    full_study = all_reps and args.scenarios == list(SCENARIOS)
    if part == "stage1":
        if all_reps:
            return path_for(args, "stage1", scenario)
    elif part == "stage2_replicates":
        if all_reps:
            return path_for(args, "stage2_replicates", scenario)
    elif part in ("stage2_learning_summary", "stage3_summary", "stage3_full_summary"):
        if full_study:
            return path_for(args, part)
    slug = "_".join(args.scenarios) + "__" + "_".join(map(str, args.replicates))
    # Keep long selections platform-safe.
    if len(slug) > 100:
        slug = hashlib.sha256(slug.encode()).hexdigest()[:12]
    return path_for(args, "partial_summaries", slug, part, *( [scenario] if scenario else []))


def stage2_required_outputs(folder: Path) -> list[Path]:
    files = [folder / "validation_metrics.csv", folder / "validation_gate_weights.csv",
             folder / "moe_training_loglik.csv", folder / "stage2_config.json"]
    for method in ("best_single", "multiprs", "genotype_ridge", "stage2_moe"):
        files.extend([folder / f"{method}_predictions.csv",
                      folder / f"{method}_validation_predictions.csv"])
    return files


def stage2(args) -> None:
    log("\n========== STAGE 2: BASELINES, GATES AND SIZES ==========")
    for scenario in args.scenarios:
        for rep in args.replicates:
            scores = ensure_scores(args, scenario, rep)
            dest = path_for(args, "stage2_replicates", scenario, f"rep{rep}")
            cmd = [f"data/{scenario}", "--replicate", str(rep),
                   "--scores", str(scores), "--out", str(dest)]
            run_task(args, f"Stage 2 baselines: {scenario} rep {rep}",
                     "stages.stage2.stage2_baselines", cmd, dest,
                     stage2_required_outputs(dest),
                     [ROOT / f for f in STAGE2_FILES] + [scores],
                     {"stage": 2, "scenario": scenario, "replicate": rep})
            plots = path_for(args, "stage2_figures", scenario, f"replicate_{rep}")
            run_task(args, f"Stage 2 plots: {scenario} rep {rep}",
                     "stages.stage2.stage2_plots",
                     [str(dest), "--out", str(plots)], plots,
                     [plots / "validation_metrics.png", plots / "gate_weights_by_pc.png",
                      plots / "moe_training_likelihood.png"],
                     [ROOT / "stages/stage2/stage2_plots.py",
                      dest / "validation_metrics.csv", dest / "validation_gate_weights.csv",
                      dest / "moe_training_loglik.csv"],
                     {"stage": "stage2_plots", "scenario": scenario, "replicate": rep})
            if not args.skip_size_sweep:
                sized = path_for(args, "stage2_training_sizes", scenario, f"replicate_{rep}")
                for n in SIZES:
                    size_dest = sized / f"n{n}"
                    # Run the CORE baseline script directly: avoids the optional
                    # stage2_training_sizes.py wrapper's older --scores bug.
                    run_task(args, f"Stage 2 size {n}: {scenario} rep {rep}",
                             "stages.stage2.stage2_baselines",
                             [f"data/{scenario}", "--replicate", str(rep),
                              "--train-size", str(n), "--scores", str(scores),
                              "--out", str(size_dest)],
                             size_dest,
                             stage2_required_outputs(size_dest),
                             [ROOT / f for f in STAGE2_FILES] + [scores],
                             {"stage": "stage2_sizes", "scenario": scenario,
                              "replicate": rep, "train_size": n})
                if not args.dry_run:
                    summarize_replicate_learning_curve(args, scenario, rep)
        if not args.dry_run:
            summarize_baselines(args, scenario)
    if not args.dry_run and not args.skip_size_sweep:
        summarize_learning_curves(args)
    log("Stage 2 complete.")


def summarize_replicate_learning_curve(args, scenario: str, rep: int) -> None:
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = path_for(args, "stage2_training_sizes", scenario, f"replicate_{rep}")
    frames = []
    for n in SIZES:
        df = pd.read_csv(folder / f"n{n}" / "validation_metrics.csv")
        df["train_size"] = n
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(folder / "learning_curve_metrics.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for method, sub in raw.groupby("method"):
        sub = sub.sort_values("train_size")
        axs[0].plot(sub.train_size, sub.validation_incremental_r2,
                    marker="o", label=method)
        axs[1].plot(sub.train_size, sub.validation_mse,
                    marker="o", label=method)
    axs[0].set(xlabel="Training size", ylabel="Validation incremental R²")
    axs[1].set(xlabel="Training size", ylabel="Validation MSE")
    axs[1].legend(fontsize=8)
    figdir = path_for(args, "stage2_size_figures", scenario, f"replicate_{rep}")
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "learning_curves.png", dpi=160)
    plt.close(fig)
    log(f"[SUMMARY] Stage 2 size sweep: {folder}")


def summarize_baselines(args, scenario: str) -> None:
    import pandas as pd
    from stages.stage2.stage2_replicates import paired_summary
    frames = []
    for rep in args.replicates:
        path = path_for(args, "stage2_replicates", scenario, f"rep{rep}", "validation_metrics.csv")
        frame = pd.read_csv(path)
        frame["replicate"] = rep
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    folder = summary_dir(args, "stage2_replicates", scenario)
    folder.mkdir(parents=True, exist_ok=True)
    raw.to_csv(folder / "replicate_metrics.csv", index=False)
    paired_summary(raw).to_csv(folder / "paired_summary.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for method, group in raw.groupby("method"):
        axs[0].scatter(group.replicate, group.validation_incremental_r2, label=method, s=25)
        axs[1].scatter(group.replicate, group.validation_mse, label=method, s=25)
    axs[0].set(xlabel="Replicate", ylabel="Validation incremental R²")
    axs[1].set(xlabel="Replicate", ylabel="Validation MSE")
    axs[1].legend(fontsize=8)
    figdir = path_for(args, "stage2_figures", scenario)
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "replicate_metrics.png", dpi=160)
    plt.close(fig)
    log(f"[SUMMARY] Stage 2 {scenario}: {folder}")


def summarize_learning_curves(args) -> None:
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for scenario in args.scenarios:
        for rep in args.replicates:
            path = path_for(args, "stage2_training_sizes", scenario,
                            f"replicate_{rep}", "learning_curve_metrics.csv")
            frame = pd.read_csv(path)
            frame["scenario"] = scenario
            frame["replicate"] = rep
            rows.append(frame)
    raw = pd.concat(rows, ignore_index=True)
    agg = raw.groupby(["scenario", "train_size", "method"], as_index=False).agg(
        n_replicates=("replicate", "nunique"),
        mean_r2=("validation_incremental_r2", "mean"),
        se_r2=("validation_incremental_r2", "sem"),
        mean_mse=("validation_mse", "mean"),
        se_mse=("validation_mse", "sem"),
    )
    folder = summary_dir(args, "stage2_learning_summary")
    folder.mkdir(parents=True, exist_ok=True)
    raw.to_csv(folder / "replicate_learning_curve_metrics.csv", index=False)
    agg.to_csv(folder / "learning_curve_summary.csv", index=False)
    for scenario, group in agg.groupby("scenario"):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for method, subset in group.groupby("method"):
            subset = subset.sort_values("train_size")
            axs[0].errorbar(subset.train_size, subset.mean_r2,
                            yerr=subset.se_r2.fillna(0), marker="o", label=method, capsize=3)
            axs[1].errorbar(subset.train_size, subset.mean_mse,
                            yerr=subset.se_mse.fillna(0), marker="o", label=method, capsize=3)
        for ax, ylabel in zip(axs, ["Validation incremental R²", "Validation MSE"]):
            ax.set(xlabel="Training individuals", ylabel=ylabel)
        axs[1].legend(fontsize=8)
        fig.suptitle(f"{scenario}: mean ± SE across replicates")
        fig.savefig(folder / f"{scenario}_learning_curve.png", dpi=175)
        plt.close(fig)
    log(f"[SUMMARY] Stage 2 learning curves: {folder}")


def check_comparators(args, base):
    for folder, filename in (("qwen", "trace.json"), ("fixed", "search_metadata.json")):
        meta = json.loads((base / folder / filename).read_text(encoding="utf-8"))
        if meta["seed"] != args.seed or meta.get("candidate_budget", meta.get("budget")) != 12:
            raise ValueError(f"Seed or budget mismatch in {base / folder}")
        if folder == "fixed" and meta["candidate_evaluations_used"] != 12:
            raise ValueError(f"Incomplete fixed search in {base}")
        if folder == "qwen" and (meta["model"] != args.model or
                (args.model_digest and meta["model_digest"] != args.model_digest)):
            raise ValueError(f"Original Qwen model mismatch in {base}")


def stage3(args) -> None:
    log("\n========== STAGE 3: QWEN VS FIXED SEARCH ==========")
    if not args.dry_run:
        try:
            from ollama import Client
            response = Client(host="http://localhost:11434", timeout=5).list()
        except Exception as exc:
            raise RuntimeError(
                "Ollama is not reachable at localhost:11434. Start Ollama and "
                f"install {args.model} before running Stage 3. Detail: {exc}"
            ) from exc
        installed = list(getattr(response, "models", []) or [])
        matches = [entry for entry in installed
                   if getattr(entry, "model", getattr(entry, "name", None)) == args.model]
        if not matches:
            raise RuntimeError(
                f"Ollama model {args.model} is not installed. "
                f"Run: ollama pull {args.model}"
            )
        if not args.model_digest:
            digest = getattr(matches[0], "digest", None)
            if digest:
                args.model_digest = str(digest)
                log(f"[MODEL] Auto-recorded Ollama digest: {args.model_digest}")
            else:
                log("[WARNING] Could not retrieve model digest; pass --model-digest explicitly")
    for scenario in args.scenarios:
        for rep in args.replicates:
            scores = ensure_scores(args, scenario, rep)
            base = path_for(args, "stage3", scenario, f"replicate_{rep}")
            if args.full_budget:
                if not args.dry_run:
                    check_comparators(args, base)
                out = base / "qwen_full"
                cmd = ["--data", f"data/{scenario}", "--replicate", str(rep),
                       "--scores", str(scores), "--model", args.model,
                       "--model-digest", args.model_digest or "unknown",
                       "--seed", str(args.seed), "--max-turns", str(args.max_turns),
                       "--out", str(out)]
                run_task(args, f"Stage 3 full-budget Qwen: {scenario} rep {rep}",
                         "stages.stage3.qwen_full", cmd, out,
                         [out / f for f in ("cv_results.json", "candidate_results.json",
                          "trace.json", "selected_predictions.csv", "stage2_moe_predictions.csv")],
                         [ROOT / f for f in STAGE3_FILES] + [scores, ROOT / "stages/stage3/qwen_full.py"],
                         {"stage": "stage3_full"}, check_predictions=True, validate_agent=True)
                continue
            qwen = base / "qwen"
            cmd = ["--project", ".", "--data", f"data/{scenario}",
                   "--replicate", str(rep), "--scores", str(scores),
                   "--model", args.model, "--budget", str(args.budget),
                   "--seed", str(args.seed), "--max-turns", str(args.max_turns),
                   "--out", str(qwen)]
            if args.model_digest:
                cmd += ["--model-digest", args.model_digest]
            run_task(args, f"Stage 3 Qwen: {scenario} rep {rep}",
                     "stages.stage3.qwen_prs_agent", cmd, qwen,
                     [qwen / "cv_results.json", qwen / "candidate_results.json",
                      qwen / "trace.json", qwen / "selected_predictions.csv"],
                     [ROOT / f for f in STAGE3_FILES] + [scores],
                     {"stage": "stage3_qwen", "scenario": scenario, "replicate": rep,
                      "model": args.model, "seed": args.seed, "budget": args.budget,
                      "max_turns": args.max_turns, "model_digest": args.model_digest},
                     check_predictions=True, validate_agent=True)
            fixed = base / "fixed"
            run_task(args, f"Stage 3 fixed: {scenario} rep {rep}",
                     "stages.stage3.fixed_search",
                     [f"data/{scenario}", "--replicate", str(rep),
                      "--scores", str(scores), "--budget", str(args.budget),
                      "--seed", str(args.seed), "--out", str(fixed)],
                     fixed,
                     [fixed / "cv_results.json", fixed / "candidate_results.json",
                      fixed / "search_metadata.json", fixed / "selected_predictions.csv"],
                     [ROOT / f for f in STAGE3_FILES] + [scores],
                     {"stage": "stage3_fixed", "scenario": scenario,
                      "replicate": rep, "seed": args.seed, "budget": args.budget},
                     check_predictions=True)
    if not args.dry_run:
        summarize_stage3(args)
    log("Stage 3 complete.")


def paired_summary(raw):
    """Pair validation scores within each replicate. Positive gains favor the candidate."""
    import numpy as np
    import pandas as pd

    scores = raw.pivot(index=["scenario", "replicate"], columns="method",
                       values=["validation_incremental_r2", "validation_mse"])
    if not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Missing or non-finite Stage 3 validation metrics")
    r2, mse = scores["validation_incremental_r2"], scores["validation_mse"]
    comparisons = [("stage2_moe", "qwen_agent"), ("stage2_moe", "fixed_search"),
                   ("fixed_search", "qwen_agent")]
    if "qwen_full" in r2:
        comparisons.extend((base, "qwen_full") for base in
                           ("stage2_moe", "fixed_search", "qwen_agent"))
    paired = pd.concat([
        pd.DataFrame({"baseline": base, "candidate": candidate,
                      "r2_gain": r2[candidate] - r2[base],
                      "mse_gain": mse[base] - mse[candidate]})
        for base, candidate in comparisons
    ]).reset_index()
    summary = paired.groupby(["scenario", "baseline", "candidate"], as_index=False).agg(
        n_pairs=("replicate", "size"),
        mean_r2_gain=("r2_gain", "mean"), se_r2_gain=("r2_gain", "sem"),
        mean_mse_gain=("mse_gain", "mean"), se_mse_gain=("mse_gain", "sem"))
    return paired, summary


def summarize_stage3(args) -> None:
    import pandas as pd
    rows = []
    for scenario in args.scenarios:
        for rep in args.replicates:
            baseline = None
            methods = [("qwen", "qwen_agent"), ("fixed", "fixed_search")]
            if args.full_budget:
                check_comparators(args, path_for(args, "stage3", scenario, f"replicate_{rep}"))
                methods.append(("qwen_full", "qwen_full"))
            for folder_name, method in methods:
                path = path_for(args, "stage3", scenario, f"replicate_{rep}",
                                folder_name, "cv_results.json")
                result = json.loads(path.read_text(encoding="utf-8"))
                if method == "qwen_full":
                    trace = json.loads(path.with_name("trace.json").read_text(encoding="utf-8"))
                    if (not trace["complete"] or trace["seed"] != args.seed or
                            result["candidate_evaluations"] != 12 or
                            len({e["name"] for e in result["experiments"] if e["ok"]}) != 12):
                        raise ValueError(f"Incomplete or mismatched full-budget run: {path}")
                b = result["confirmation"]["stage2_baseline"]
                prop = result["confirmation"]["proposed_candidate"]
                chosen = prop if result["selected"] == result["proposed"] else b
                if baseline is None:
                    baseline = b
                    rows.append({"scenario": scenario, "replicate": rep,
                                 "method": "stage2_moe",
                                 "validation_incremental_r2": b["validation_incremental_r2"],
                                 "validation_mse": b["validation_mse"],
                                 "selected_model": "stage2_baseline",
                                 "candidate_evaluations": 1})
                elif (abs(b["validation_mse"] - baseline["validation_mse"]) > 1e-6 or
                      abs(b["validation_incremental_r2"] - baseline["validation_incremental_r2"]) > 1e-6):
                    raise RuntimeError(
                        f"Mismatched Stage 2 incumbent: {scenario} replicate {rep}. "
                        "Verify scores/seeds/implementation."
                    )
                rows.append({"scenario": scenario, "replicate": rep,
                             "method": method,
                             "validation_incremental_r2": chosen["validation_incremental_r2"],
                             "validation_mse": chosen["validation_mse"],
                             "selected_model": result["selected"],
                             "candidate_evaluations": result["candidate_evaluations"]})
    raw = pd.DataFrame(rows)
    paired, summary = paired_summary(raw)
    folder = summary_dir(args, "stage3_full_summary" if args.full_budget else "stage3_summary")
    folder.mkdir(parents=True, exist_ok=True)
    raw.to_csv(folder / "validation_metrics.csv", index=False)
    paired.to_csv(folder / "paired_replicate_deltas.csv", index=False)
    summary.to_csv(folder / "paired_summary.csv", index=False)
    log(f"[SUMMARY] Stage 3 comparisons: {folder}")


def check_repo(args) -> None:
    for rel in ("harness.py", "stages/stage1/fit_stage1.py",
                "stages/stage2/stage2_baselines.py",
                "stages/stage3/qwen_prs_agent.py"):
        if not (ROOT / rel).is_file():
            raise FileNotFoundError(
                f"Cannot find {rel}. Place run_pipeline.py in the PRSAgents project root."
            )
    if args.dry_run:
        return
    for scenario in args.scenarios:
        if not (ROOT / "data" / scenario / "genotypes.npz").is_file():
            raise FileNotFoundError(
                f"Missing data/{scenario}/genotypes.npz. Extract data.zip to the project root."
            )
    if not args.skip_checks:
        log("[CHECK] Dataset integrity and splits")
        subprocess.run([sys.executable, "check_package.py", "--full"],
                       cwd=str(ROOT), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Stage 1, Stage 2, Stage 3, or all PRSAgents stages with fitted VIPRS scores.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stage", choices=("1", "2", "3", "all"), default="all",
                        help="Which stage to execute")
    parser.add_argument("--scenarios", type=parse_scenarios, default=list(SCENARIOS),
                        metavar="SCENARIO[,SCENARIO...]",
                        help="Comma-separated scenarios, or 'all'")
    parser.add_argument("--replicates", type=parse_replicates, default=list(range(10)),
                        metavar="N[-M][,N...]", help="Replicates, e.g. 0, 0-9, or 0,2,5-7")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"),
                        help="Where to store all generated results")
    parser.add_argument("--resume", action="store_true",
                        help="Skip only successful runs with matching code, scores, and parameters")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show all commands without actually running them")
    parser.add_argument("--skip-checks", action="store_true",
                        help="Skip the full data manifest verification")
    parser.add_argument("--skip-size-sweep", action="store_true",
                        help="Stage 2: do baselines and plots, but not the four training sizes")
    parser.add_argument("--summary-only", action="store_true",
                        help="Stage 3: rebuild comparisons from existing cv_results.json files")
    parser.add_argument("--full-budget", action="store_true",
                        help="Stage 3 only: run 12-evaluation Qwen alongside saved Qwen and fixed runs")
    parser.add_argument("--model", default="qwen3:8b", help="Ollama model for Stage 3")
    parser.add_argument("--model-digest", default=None,
                        help="Ollama model digest to record in Stage 3 Qwen traces")
    parser.add_argument("--budget", type=int, default=12,
                        help="Stage 3 maximum evaluated candidates, including Stage 2")
    parser.add_argument("--seed", type=int, default=0, help="Stage 3 random seed")
    parser.add_argument("--max-turns", type=int, default=24,
                        help="Maximum Qwen agent turns per run")
    args = parser.parse_args()
    if args.full_budget and (args.stage != "3" or args.budget != 12 or args.max_turns < 12):
        parser.error("--full-budget requires --stage 3, --budget 12 and at least 12 turns")
    if args.summary_only and (args.stage != "3" or args.dry_run):
        parser.error("--summary-only requires --stage 3 and cannot be combined with --dry-run")
    if not 1 <= args.budget <= 12:
        parser.error("--budget must be between 1 and 12")
    if args.max_turns < 1:
        parser.error("--max-turns must be positive")
    args.output_root = args.output_root.resolve() if args.output_root.is_absolute() else ROOT / args.output_root
    args.output_root = args.output_root.resolve()

    log(f"Project: {ROOT}\nOutputs: {args.output_root}\n"
        f"Stages: {args.stage} | Scenarios: {', '.join(args.scenarios)} | "
        f"Replicates: {', '.join(map(str, args.replicates))}")
    try:
        if args.summary_only:
            summarize_stage3(args)
            return 0
        check_repo(args)
        if args.stage in ("1", "all"):
            stage1(args)
        if args.stage in ("2", "all"):
            stage2(args)
        if args.stage in ("3", "all"):
            stage3(args)
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError, RuntimeError) as exc:
        log(f"\n[FAILED] {exc}")
        return 1
    log("\n========== FINISHED ==========")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        log("\n[INTERRUPTED] Rerun with --resume to skip verified completed tasks.")
        raise SystemExit(130)
