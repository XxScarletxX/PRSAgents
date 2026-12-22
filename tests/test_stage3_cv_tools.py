import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

import stages.stage3.cv_tools as cv_tools
from stages.stage3.fixed_search import run_fixed_search
from stages.stage3.qwen_prs_agent import run_agent
from stages.stage3.qwen_full import run_full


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


class FakeToolCall:
    def __init__(self, name, arguments):
        self.function = SimpleNamespace(name=name, arguments=arguments)


class FakeMessage:
    def __init__(self, calls=None, content=""):
        self.role = "assistant"
        self.content = content
        self.tool_calls = calls or []

    def model_dump(self, exclude_none=True):
        return {"role": self.role, "content": self.content,
                "tool_calls": [
                    {"function": {"name": call.function.name,
                                  "arguments": call.function.arguments}}
                    for call in self.tool_calls
                ]}


class FakeClient:
    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=self.messages.pop(0))


class TrainingCVEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.model_patch = patch.object(cv_tools, "MoEPRS", FakeMoE)
        self.model_patch.start()
        self.addCleanup(self.model_patch.stop)

    def test_full_budget_rejects_early_selection_and_duplicate(self):
        select = FakeMessage([FakeToolCall("select_variant", {
            "name": "pc10_l20.01_linear_linear", "reason": "Keep Stage 2"})])
        experiments = [FakeMessage([FakeToolCall("evaluate_variant", {
            "choice": i, "hypothesis": "Test reduced gate complexity."})])
            for i in range(11)]
        def retry(i):
            return FakeMessage(content=json.dumps({
                "choice": i, "hypothesis": "Test reduced gate complexity."}))

        client = FakeClient([select, retry(0), experiments[0], retry(1),
                             *experiments[2:], select])
        with tempfile.TemporaryDirectory() as out:
            result = run_full(FakeDataset(), out, client)
            trace = json.loads((Path(out) / "trace.json").read_text())
        self.assertEqual(result["fit_attempts"], 38)
        self.assertEqual(len({r["name"] for r in result["experiments"]}), 12)
        self.assertEqual(sum("error" in t for t in trace["turns"]), 2)
        choices = client.calls[3]["format"]["properties"]["choice"]["enum"]
        self.assertEqual(len(choices), 62)
        self.assertNotIn(0, choices)
        self.assertIn(1, choices)
        self.assertIn("Choice 0 unavailable", trace["turns"][3]["prompt"])
        self.assertEqual(client.calls[4]["tools"][0].__name__, "evaluate_variant")
        self.assertEqual(client.calls[-1]["tools"][0].__name__, "select_variant")

    def test_full_budget_selection_retries_and_fallback(self):
        experiments = [FakeMessage([FakeToolCall("evaluate_variant", {
            "choice": i, "hypothesis": "Test reduced gate complexity."})])
            for i in range(11)]
        invalid = FakeMessage([FakeToolCall("select_variant", {
            "name": "missing", "reason": "Incorrect identifier"})])
        baseline = "pc10_l20.01_linear_linear"
        valid = FakeMessage([FakeToolCall("select_variant", {
            "name": baseline, "reason": "Retain Stage 2"})])
        for last, fallback in [(invalid, True), (valid, False)]:
            with self.subTest(fallback=fallback), tempfile.TemporaryDirectory() as out:
                client = FakeClient([*experiments, invalid, last])
                result = run_full(FakeDataset(), out, client, max_turns=13)
                trace = json.loads((Path(out) / "trace.json").read_text())
                prompt = trace["turns"][-1]["prompt"]
                self.assertIn("MAXIMIZE", prompt)
                self.assertIn("Ineligible model", prompt)
                for record in result["experiments"]:
                    self.assertEqual(record["name"] in prompt, record["eligible_for_selection"])
                self.assertEqual(trace["selection"].get("fallback", False), fallback)
                self.assertEqual(result["proposed"], baseline)
                self.assertEqual(result["fit_attempts"], 38)

    def test_full_budget_turn_limit_never_finalizes_short_run(self):
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(RuntimeError, "Incomplete full-budget"):
                run_full(FakeDataset(), out, FakeClient([FakeMessage()]), max_turns=1)
            self.assertTrue((Path(out) / "incomplete_trace.json").exists())
            self.assertFalse((Path(out) / "cv_results.json").exists())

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
        fold_gate_means = baseline["diagnostics"]["fold_gate_weight_means"]
        self.assertEqual(set(fold_gate_means), {"fold_1", "fold_2", "fold_3"})
        self.assertTrue(all(
            set(expert_weights) == set(evaluator.expert_names)
            for expert_weights in fold_gate_means.values()))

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

    def test_baseline_selection_still_runs_two_confirmation_fits(self):
        evaluator = cv_tools.TrainingCVEvaluator(FakeDataset(), budget=1, seed=7)
        with tempfile.TemporaryDirectory() as output:
            result = evaluator.finalize(evaluator.baseline_name, output)

        self.assertEqual(evaluator.fit_count, 5)
        self.assertEqual(result["selected"], evaluator.baseline_name)
        self.assertIn("stage2_baseline", result["confirmation"])
        self.assertIn("proposed_candidate", result["confirmation"])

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

    def test_qwen_uses_registered_cv_tools_and_fixed_model_settings(self):
        candidate_name = "pc2_l20.1_quadratic_power"
        client = FakeClient([
            FakeMessage([FakeToolCall("read_experiment_history", {})]),
            FakeMessage([FakeToolCall("evaluate_variant", {
                "n_pc": 2, "l2_gate": 0.1, "gate": "quadratic",
                "expert": "power", "hypothesis": "Check for nonlinear PC gating."})]),
            FakeMessage([FakeToolCall("diagnose_candidate", {"name": candidate_name})]),
            FakeMessage([FakeToolCall("select_variant", {
                "name": candidate_name,
                "reason": "Its out-of-fold MSE is lower than the baseline."})]),
        ])
        with patch.object(cv_tools, "MoEPRS", FakeMoE), tempfile.TemporaryDirectory() as output:
            result = run_agent(FakeDataset(), output, budget=2, max_turns=4,
                               seed=7, client=client)

        self.assertEqual(result["proposed"], candidate_name)
        self.assertEqual(len(client.calls), 4)
        for call in client.calls:
            self.assertFalse(call["think"])
            self.assertEqual(call["options"]["temperature"], 0)
            self.assertEqual(
                {tool.__name__ for tool in call["tools"]},
                {"evaluate_variant", "diagnose_candidate",
                 "read_experiment_history", "select_variant"})

    def test_qwen_falls_back_to_baseline_when_no_selection_is_made(self):
        client = FakeClient([FakeMessage(content="I need more time.")])
        with patch.object(cv_tools, "MoEPRS", FakeMoE), tempfile.TemporaryDirectory() as output:
            result = run_agent(FakeDataset(), output, budget=1, max_turns=1,
                               seed=7, client=client)

        self.assertEqual(result["selected"], result["proposed"])

    def test_qwen_rejects_candidate_with_negative_paired_oof_gain(self):
        candidate_name = "pc10_l20.01_linear_power"

        class WorsePowerMoE(FakeMoE):
            def fit(self, scores, covariates, y):
                scale = 0.00001 if self.config.get("expert") == "power" else 0.2
                self.gamma = np.full(scores.shape[1], scale)
                return self

        client = FakeClient([
            FakeMessage([FakeToolCall("evaluate_variant", {
                "n_pc": 10, "l2_gate": 0.01, "gate": "linear",
                "expert": "power", "hypothesis": "Probe a nonlinear expert response."})]),
            FakeMessage([FakeToolCall("select_variant", {
                "name": candidate_name,
                "reason": "Claimed improvement despite its measured score."})]),
            FakeMessage([FakeToolCall("select_variant", {
                "name": "pc10_l20.01_linear_linear",
                "reason": "No candidate improved over Stage 2 on OOF MSE."})]),
        ])
        with patch.object(cv_tools, "MoEPRS", WorsePowerMoE), tempfile.TemporaryDirectory() as output:
            result = run_agent(FakeDataset(), output, budget=2, max_turns=3,
                               seed=7, client=client)
            trace = json.loads((Path(output) / "trace.json").read_text())

        self.assertEqual(result["selected"], "pc10_l20.01_linear_linear")
        self.assertIn("not better than Stage 2 baseline OOF MSE",
                      trace["messages"][5]["content"])


if __name__ == "__main__":
    unittest.main()
