import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from stages.stage3.mse_replay import CONDITIONS, make_table, prompt_for, run_one, score


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.losses = [0.3, 0.2] + [0.4 + i / 100 for i in range(10)]
        self.table, self.baseline = make_table(self.losses, "test")

    def test_paired_formats_have_identical_order_and_optimum(self):
        self.assertEqual(self.table[self.baseline], self.losses[0])
        for condition in CONDITIONS:
            prompt = prompt_for(condition, self.table, self.baseline)
            rows = [row.split(" | ") for row in prompt.splitlines()[-12:]]
            self.assertEqual(list(self.table), [r[0] for r in rows])
            best = min if condition == "mse" else max
            winner = best(rows, key=lambda row: float(row[1]))[0]
            self.assertEqual(self.table[winner], min(self.losses))

    def test_bad_response_and_worse_choice(self):
        for content in ["not json", "{}", '{"choice":"Z"}']:
            result = score(content, self.table, self.baseline)
            self.assertFalse(result["valid"] or result["optimal"])
        bad = max(self.table, key=self.table.get)
        result = score(json.dumps({"choice": bad}), self.table, self.baseline)
        self.assertTrue(result["worse_than_baseline"])
        self.assertAlmostEqual(result["regret"], max(self.losses) - min(self.losses))

    def test_resume_preserves_first_answer_even_if_invalid(self):
        client = Mock()
        client.chat.return_value = SimpleNamespace(message=SimpleNamespace(content="bad"),
                                                   prompt_eval_count=10, eval_count=1)
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                result = run_one(client, "model", Path(tmp) / "answer.json", "prompt",
                                 self.table, self.baseline, True)
                self.assertFalse(result["valid"])
            client.chat.assert_called_once()
