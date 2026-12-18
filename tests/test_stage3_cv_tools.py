import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import stages.stage3.cv_tools as cv_tools
from stages.stage3.fixed_search import run_fixed_search


class FakeDataset:
    def __init__(self):
        rng = np.random.default_rng(4)
        self.scores = rng.normal(size=(90, 5))
        self.covariates = rng.normal(size=(90, 12))
        self.y = (0.4 * self.scores[:, 0] + 0.2 * self.covariates[:, 0]
                  + rng.normal(size=90) * 0.1)
        self.indices = {
            "train": np.arange(60),
            "val": np.arange(60, 75),
            "test": np.arange(75, 90),
        }

    def part(self, split):
        indices = self.indices[split]
        return (self.scores[indices], None, self.covariates[indices],
                self.y[indices], indices)


class FakeMoE:
    def __init__(self, **config):
        self.config = config

    def fit(self, scores, covariates, y):
        self.gamma = np.full(scores.shape[1], 0.2)
        return self

    def _expert_basis(self, scores):
        if self.config.get("expert") == "linear":
            return scores
        return np.sign(scores) * np.abs(scores) ** 1.5

    def mixing(self, covariates):
        return np.full((len(covariates), len(self.gamma)), 1 / len(self.gamma))

    def predict(self, scores, covariates):
        return (self.mixing(covariates) * self._expert_basis(scores)
                * self.gamma).sum(axis=1)


class TrainingCVEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.model_patch = patch.object(cv_tools, "MoEPRS", FakeMoE)
        self.model_patch.start()
        self.addCleanup(self.model_patch.stop)

    def test_baseline_uses_three_folds_and_is_its_own_reference(self):
        evaluator = cv_tools.TrainingCVEvaluator(FakeDataset(), budget=2, seed=7)
        baseline = evaluator.records[evaluator.baseline_name]

        self.assertTrue(baseline["ok"])
        self.assertEqual(evaluator.used, 1)
        self.assertEqual(evaluator.fit_count, 3)
        self.assertEqual(baseline["paired_mse_gain"], 0.0)
        self.assertEqual(len(baseline["diagnostics"]["ancestry_region_metrics"]), 3)
        self.assertLessEqual(
            len(baseline["diagnostics"]["top_residual_score_pc_associations"]), 5)

    def test_cached_candidate_does_not_consume_budget(self):
        evaluator = cv_tools.TrainingCVEvaluator(FakeDataset(), budget=2, seed=7)
        cached = evaluator.evaluate(**evaluator.BASELINE)

        self.assertEqual(cached["name"], evaluator.baseline_name)
        self.assertEqual(evaluator.used, 1)
        self.assertEqual(evaluator.fit_count, 3)

    def test_candidate_budget_counts_candidates_not_fold_fits(self):
        evaluator = cv_tools.TrainingCVEvaluator(FakeDataset(), budget=2, seed=7)
        result = evaluator.evaluate(n_pc=2, l2_gate=0.1)

        self.assertTrue(result["ok"])
        self.assertEqual(evaluator.used, 2)
        self.assertEqual(evaluator.fit_count, 6)
        with self.assertRaises(RuntimeError):
            evaluator.evaluate(n_pc=3, l2_gate=0.1)

    def test_budget_cannot_exceed_assignment_limit(self):
        with self.assertRaises(ValueError):
            cv_tools.TrainingCVEvaluator(FakeDataset(), budget=13)

    def test_finalize_confirms_once_and_exports_test_predictions(self):
        evaluator = cv_tools.TrainingCVEvaluator(FakeDataset(), budget=2, seed=7)
        candidate = evaluator.evaluate(n_pc=2, l2_gate=0.1)
        with tempfile.TemporaryDirectory() as output:
            result = evaluator.finalize(candidate["name"], output)
            self.assertEqual(result["candidate_evaluations"], 2)
            self.assertEqual(result["fit_attempts"], 8)
            self.assertTrue((Path(output) / "cv_results.json").exists())
            self.assertTrue((Path(output) / "candidate_results.json").exists())
            selected = pd.read_csv(Path(output) / "selected_predictions.csv")
            np.testing.assert_array_equal(selected["iid"], np.arange(75, 90))
            self.assertTrue(np.isfinite(selected["prediction"]).all())
            with self.assertRaises(RuntimeError):
                evaluator.finalize(candidate["name"], output)

    def test_fixed_search_records_shared_space_and_stays_within_budget(self):
        with tempfile.TemporaryDirectory() as output:
            result = run_fixed_search(FakeDataset(), output, budget=3, seed=9)
            metadata = pd.read_json(Path(output) / "search_metadata.json",
                                    typ="series")

            self.assertEqual(result["candidate_evaluations"], 3)
            self.assertEqual(metadata["candidate_evaluations_used"], 3)
            self.assertEqual(len(metadata["candidate_space"]), 64)
            self.assertEqual(len(metadata["evaluation_order"]), 3)
            self.assertTrue((Path(output) / "selected_predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
