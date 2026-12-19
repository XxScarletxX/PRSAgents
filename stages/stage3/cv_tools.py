"""Shared, auditable Stage 3 CV evaluator for both search controllers."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from models import incremental_r2
from stages.stage2.stage1_moeprs import MoEPRS


PC_COUNTS = (2, 3, 5, 10)
GATE_PENALTIES = (0.001, 0.01, 0.1, 1.0)
GATE_FAMILIES = ("linear", "quadratic")
EXPERT_FAMILIES = ("linear", "power")
MAX_CANDIDATE_EVALUATIONS = 12


def _correlation(left, right):
    if np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _r2(y, prediction):
    total = float(np.sum((y - np.mean(y)) ** 2))
    if total < 1e-12:
        return 0.0
    return float(1 - np.sum((y - prediction) ** 2) / total)


class FrozenMoE:
    """Fit scaling on the fitting fold and apply it unchanged to held-out rows."""

    def __init__(self, config):
        self.config = dict(config)
        self.score_scaler = StandardScaler()
        self.covariate_scaler = StandardScaler()

    def fit(self, scores, covariates, y):
        scaled_scores = self.score_scaler.fit_transform(scores)
        scaled_covariates = self.covariate_scaler.fit_transform(covariates)
        self.model = MoEPRS(**self.config).fit(scaled_scores, scaled_covariates, y)
        return self

    def _scaled(self, scores, covariates):
        return (self.score_scaler.transform(scores),
                self.covariate_scaler.transform(covariates))

    def predict(self, scores, covariates):
        scaled_scores, scaled_covariates = self._scaled(scores, covariates)
        return self.model.predict(scaled_scores, scaled_covariates)

    def genetic(self, scores, covariates):
        scaled_scores, scaled_covariates = self._scaled(scores, covariates)
        expert_values = self.model._expert_basis(scaled_scores)
        return (self.model.mixing(scaled_covariates) * expert_values
                * self.model.gamma[None, :]).sum(axis=1)

    def mixing(self, scores, covariates):
        _, scaled_covariates = self._scaled(scores, covariates)
        return self.model.mixing(scaled_covariates)


class TrainingCVEvaluator:
    """Evaluate candidates on shared training OOF predictions, then confirm once."""

    BASELINE = {
        "n_pc": 10,
        "l2_gate": 0.01,
        "gate": "linear",
        "expert": "linear",
    }

    def __init__(self, dataset, budget=12, seed=0):
        if not 1 <= budget <= MAX_CANDIDATE_EVALUATIONS:
            raise ValueError(
                f"Budget must be between 1 and {MAX_CANDIDATE_EVALUATIONS}")
        self.d = dataset
        self.budget = budget
        self.seed = seed
        self.used = 0
        self.fit_count = 0
        self.records = {}
        self.predictions = {}
        self.finalized = False
        self.scores, _, self.covariates, self.y, _ = dataset.part("train")
        self.expert_names = list(getattr(dataset, "panel", []))
        if len(self.expert_names) != self.scores.shape[1]:
            self.expert_names = [
                f"Expert{index + 1}" for index in range(self.scores.shape[1])]
        self.folds = list(KFold(3, shuffle=True, random_state=seed).split(self.y))
        self.covariate_oof = self._fit_covariate_oof()
        baseline = self.evaluate(reason="Required Stage 2 baseline", **self.BASELINE)
        if not baseline["ok"]:
            raise RuntimeError(f"Stage 2 baseline fitting failed: {baseline['error']}")
        self.baseline_name = baseline["name"]
        self.baseline_prediction = self.predictions[self.baseline_name].copy()

    def _fit_covariate_oof(self):
        prediction = np.empty(len(self.y), dtype=float)
        for train_indices, heldout_indices in self.folds:
            model = LinearRegression().fit(
                self.covariates[train_indices], self.y[train_indices])
            prediction[heldout_indices] = model.predict(
                self.covariates[heldout_indices])
        return prediction

    @staticmethod
    def _validate_config(n_pc, l2_gate, gate, expert):
        if n_pc not in PC_COUNTS or l2_gate not in GATE_PENALTIES:
            raise ValueError("Unsupported gate PC count or penalty")
        if gate not in GATE_FAMILIES or expert not in EXPERT_FAMILIES:
            raise ValueError("Unsupported gate or expert family")

    @staticmethod
    def _config_name(config):
        return (f"pc{config['n_pc']}_l2{config['l2_gate']:g}_"
                f"{config['gate']}_{config['expert']}")

    def _diagnostics(self, prediction, genetic_score, gate_weights):
        residual = self.y - prediction
        baseline_prediction = getattr(self, "baseline_prediction", prediction)
        pc1 = self.covariates[:, 2]
        cutpoints = np.quantile(pc1, [1 / 3, 2 / 3])
        regions = (pc1 <= cutpoints[0],
                   (pc1 > cutpoints[0]) & (pc1 <= cutpoints[1]),
                   pc1 > cutpoints[1])
        ancestry_regions = {}
        for index, mask in enumerate(regions, start=1):
            if not mask.any():
                continue
            candidate_mse = float(np.mean(residual[mask] ** 2))
            baseline_mse = float(np.mean(
                (self.y[mask] - baseline_prediction[mask]) ** 2))
            ancestry_regions[f"pc1_tercile_{index}"] = {
                "n": int(mask.sum()),
                "oof_mse": candidate_mse,
                "baseline_oof_mse": baseline_mse,
                "paired_mse_gain": baseline_mse - candidate_mse,
            }

        pc_interactions = {}
        for score_index in range(self.scores.shape[1]):
            for pc_index in range(self.covariates.shape[1] - 2):
                interaction = self.scores[:, score_index] * self.covariates[:, pc_index + 2]
                expert_name = self.expert_names[score_index]
                pc_interactions[f"{expert_name}_by_PC{pc_index + 1}"] = (
                    _correlation(residual, interaction))
        top_interactions = sorted(
            pc_interactions.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
        return {
            "residual_pc_correlations": {
                f"PC{index + 1}": _correlation(residual, self.covariates[:, index + 2])
                for index in range(self.covariates.shape[1] - 2)
            },
            "top_residual_score_pc_associations": dict(top_interactions),
            "residual_genetic_squared_correlation": _correlation(
                residual, genetic_score ** 2),
            "ancestry_region_metrics": ancestry_regions,
            "fold_gate_weight_means": {
                f"fold_{fold_index + 1}": {
                    expert_name: float(gate_weights[fold_index, expert_index])
                    for expert_index, expert_name in enumerate(self.expert_names)
                }
                for fold_index in range(gate_weights.shape[0])
            },
            "mean_gate_weight_by_expert": {
                expert_name: float(gate_weights[:, expert_index].mean())
                for expert_index, expert_name in enumerate(self.expert_names)
            },
        }

    def evaluate(self, n_pc=10, l2_gate=0.01, gate="linear", expert="linear", reason=""):
        if self.finalized:
            raise RuntimeError("Search is finalized")
        self._validate_config(n_pc, l2_gate, gate, expert)
        config = {"n_pc": n_pc, "l2_gate": l2_gate, "gate": gate, "expert": expert}
        name = self._config_name(config)
        if name in self.records:
            return self.records[name]
        if self.used >= self.budget:
            raise RuntimeError("Candidate budget exhausted")

        self.used += 1
        started = time.monotonic()
        prediction = np.full(len(self.y), np.nan, dtype=float)
        genetic_score = np.full(len(self.y), np.nan, dtype=float)
        gate_means = []
        error = None
        for train_indices, heldout_indices in self.folds:
            self.fit_count += 1
            try:
                model = FrozenMoE(config).fit(
                    self.scores[train_indices], self.covariates[train_indices],
                    self.y[train_indices])
                prediction[heldout_indices] = model.predict(
                    self.scores[heldout_indices], self.covariates[heldout_indices])
                genetic_score[heldout_indices] = model.genetic(
                    self.scores[heldout_indices], self.covariates[heldout_indices])
                gate_means.append(model.mixing(
                    self.scores[heldout_indices], self.covariates[heldout_indices]).mean(axis=0))
            except Exception as exc:
                error = str(exc)
                break

        if error is None and (not np.isfinite(prediction).all()
                              or not np.isfinite(genetic_score).all()):
            error = "Non-finite out-of-fold predictions or diagnostics"

        record = {
            "name": name,
            "ok": error is None,
            "config": config,
            "reason": reason,
            "seconds": time.monotonic() - started,
        }
        if error is None:
            baseline_prediction = self.baseline_prediction if self.predictions else prediction
            paired_gain = ((self.y - baseline_prediction) ** 2
                           - (self.y - prediction) ** 2)
            frozen_mse = float(np.mean((self.y - prediction) ** 2))
            covariate_mse = float(np.mean((self.y - self.covariate_oof) ** 2))
            record.update({
                "oof_incremental_r2": float(
                    incremental_r2(self.y, prediction, self.covariates)),
                "frozen_oof_r2": _r2(self.y, prediction),
                "frozen_covariate_oof_r2": _r2(self.y, self.covariate_oof),
                "frozen_oof_incremental_r2": (
                    _r2(self.y, prediction) - _r2(self.y, self.covariate_oof)),
                "oof_mse": frozen_mse,
                "covariate_oof_mse": covariate_mse,
                "paired_mse_gain": float(paired_gain.mean()),
                "eligible_for_selection": bool(
                    config == self.BASELINE or paired_gain.mean() > 0),
                "conditional_gain_se": float(
                    paired_gain.std(ddof=1) / np.sqrt(len(paired_gain))),
                "diagnostics": self._diagnostics(
                    prediction, genetic_score, np.stack(gate_means)),
            })
            self.predictions[name] = prediction
        else:
            record["error"] = error

        record.update({
            "candidate_evaluations_used": self.used,
            "total_fit_attempts": self.fit_count,
        })
        self.records[name] = record
        return record

    def diagnose(self, name):
        """Return diagnostics from an already evaluated candidate."""
        if name not in self.records:
            raise ValueError("Diagnose an already evaluated candidate")
        return self.records[name].get("diagnostics", {
            "error": self.records[name].get("error", "Candidate did not complete")})

    def history(self):
        return {
            "experiments": list(self.records.values()),
            "candidate_evaluations_used": self.used,
            "remaining": self.budget - self.used,
            "fit_attempts": self.fit_count,
        }

    def finalize(self, name, out):
        if self.finalized:
            raise RuntimeError("Confirmation is available only once")
        if name not in self.predictions:
            raise ValueError("Choose an evaluated successful candidate")
        self.finalized = True

        output_dir = Path(out)
        output_dir.mkdir(parents=True, exist_ok=True)
        train_scores, _, train_covariates, train_y, _ = self.d.part("train")
        val_scores, _, val_covariates, val_y, _ = self.d.part("val")
        test_scores, _, test_covariates, _, test_iids = self.d.part("test")

        self.fit_count += 1
        baseline_model = FrozenMoE(self.records[self.baseline_name]["config"]).fit(
            train_scores, train_covariates, train_y)
        baseline_val = baseline_model.predict(val_scores, val_covariates)
        self.fit_count += 1
        proposed_model = FrozenMoE(self.records[name]["config"]).fit(
            train_scores, train_covariates, train_y)
        proposed_val = proposed_model.predict(val_scores, val_covariates)
        confirmation = {
            "stage2_baseline": {
                "validation_mse": float(np.mean((val_y - baseline_val) ** 2)),
                "validation_incremental_r2": float(
                    incremental_r2(val_y, baseline_val, val_covariates)),
            },
            "proposed_candidate": {
                "name": name,
                "validation_mse": float(np.mean((val_y - proposed_val) ** 2)),
                "validation_incremental_r2": float(
                    incremental_r2(val_y, proposed_val, val_covariates)),
            },
        }

        selected = (name if confirmation["proposed_candidate"]["validation_mse"]
                    <= confirmation["stage2_baseline"]["validation_mse"]
                    else self.baseline_name)
        predictions = {
            "stage2_moe": baseline_model.predict(test_scores, test_covariates),
            "selected": (proposed_model if selected == name else baseline_model).predict(
                test_scores, test_covariates),
        }
        for label, values in predictions.items():
            if not np.isfinite(values).all():
                raise ValueError(f"{label} produced non-finite test predictions")
            pd.DataFrame({"iid": test_iids, "prediction": values}).to_csv(
                output_dir / f"{label}_predictions.csv", index=False)

        result = {
            "proposed": name,
            "selected": selected,
            "confirmation": confirmation,
            "confirmation_rule": "fallback if validation MSE is worse than Stage 2",
            "candidate_evaluations": self.used,
            "fit_attempts": self.fit_count,
            "experiments": list(self.records.values()),
        }
        (output_dir / "cv_results.json").write_text(json.dumps(result, indent=2) + "\n")
        pd.DataFrame(self.records.values()).to_json(
            output_dir / "candidate_results.json", orient="records", indent=2)
        return result
