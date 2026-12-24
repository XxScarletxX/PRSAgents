import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from stages.stage2 import stage2_baselines as baselines
from run_pipeline import stage2_required_outputs


class Stage2ExportsTest(unittest.TestCase):
    def test_gate_matches_prediction_and_splits_are_separate(self):
        rng = np.random.default_rng(17)
        scores = rng.normal(size=(100, 5))
        cov = rng.normal(size=(100, 12)) * 3 + 7
        y = scores[:, 0] + rng.normal(size=100)
        splits = dict(zip(('train', 'val', 'test'), np.split(rng.permutation(100), [60, 82])))
        y[splits['test']] = np.nan
        panel = [f'{p}_viprs' for p in ('EUR', 'AFR', 'EAS', 'SAS', 'AMR')]

        def part(split):
            i = splits[split]
            return scores[i], None, cov[i], y[i], i

        with tempfile.TemporaryDirectory() as tmp, patch.object(baselines, 'Dataset') as dataset:
            d = dataset.return_value
            d.panel, d.n_windows, d.Z = panel, 1, scores
            d.idx_train, d.dosage = splits['train'], rng.normal(size=(100, 8))
            d.part.side_effect = part
            out = Path(tmp)
            model = baselines.MoEPRS(n_em=3)
            with patch.object(baselines, 'MoEPRS', return_value=model):
                metrics = baselines.run('synthetic', out, train_size=50)
            self.assertTrue(all(p.is_file() for p in stage2_required_outputs(out)))
            train = splits['train'][np.random.default_rng(0).permutation(60)[:50]]
            val = splits['val']
            gates = pd.read_csv(out / 'validation_gate_weights.csv')
            scaled = (cov[val] - cov[train].mean(0)) / cov[train].std(0)
            np.testing.assert_allclose(gates[panel], model.mixing(scaled))
            np.testing.assert_allclose(gates[['PC1', 'PC2']], cov[val, 2:4])
            for row in metrics.itertuples():
                v = pd.read_csv(out / f'{row.method}_validation_predictions.csv')
                t = pd.read_csv(out / f'{row.method}_predictions.csv')
                np.testing.assert_array_equal(v.iid, val)
                np.testing.assert_array_equal(t.iid, splits['test'])
                self.assertAlmostEqual(np.mean((v.prediction - y[val])**2), row.validation_mse)
