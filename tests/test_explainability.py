import pytest

# Pipeline and research tests need the full requirements.txt (Spark, scikit-learn, joblib);
# they skip cleanly in the dashboard-only environment from app/requirements.txt.
for _module in ('pyspark', 'sklearn', 'joblib'):
    pytest.importorskip(_module)

import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from gridrescue.explainability import explain_prediction
from gridrescue.model_registry import load_verified_model


class ExplainabilityTests(unittest.TestCase):
    def test_xgb_native_treeshap_matches_margin_and_aggregates_state(self):
        pipe, spec = load_verified_model(ROOT, 'xgb_history_state')
        hfile = sorted((ROOT / 'artifacts' / 'modeling' / 'local_improvement' / 'history' / 's06' / 'split=validation').glob('*.parquet'))[0]
        row = pd.read_parquet(hfile).head(1)[list(spec.input_columns)]
        res = explain_prediction(pipe, spec, row)

        self.assertEqual(res['scale'], 'log_odds_margin')
        self.assertFalse(res['shap_package_installed'])
        self.assertTrue(res['is_exact_shap'])
        total = float(res['base_value']) + float(res['contributions']['contribution'].sum())
        self.assertLess(abs(total - float(res['margin'])), 1e-4)
        self.assertIn('state', res['contributions']['feature'].tolist())
        # Should be <= 25 parent features (24 numeric + state), not expanded OHE fragments
        self.assertLessEqual(len(res['contributions']), 25)

    def test_logistic_regression_exact_log_odds_contributions(self):
        pipe, spec = load_verified_model(ROOT, 'logistic_regression_default')
        sample = pd.read_parquet(ROOT / 'artifacts' / 'modeling' / 'development_reload_sample.parquet')
        row = sample.head(1)[list(spec.input_columns)]
        res = explain_prediction(pipe, spec, row)

        self.assertEqual(res['scale'], 'log_odds_margin')
        total = float(res['base_value']) + float(res['contributions']['contribution'].sum())
        self.assertLess(abs(total - float(res['margin'])), 1e-6)
        self.assertEqual(len(res['contributions']), 13)

    def test_random_forest_and_decision_tree_path_contributions_sum_to_probability(self):
        sample = pd.read_parquet(ROOT / 'artifacts' / 'modeling' / 'development_reload_sample.parquet')
        for model_id in ['decision_tree_cv_selected', 'random_forest_cv_selected']:
            pipe, spec = load_verified_model(ROOT, model_id)
            row = sample.head(1)[list(spec.input_columns)]
            res = explain_prediction(pipe, spec, row)
            self.assertEqual(res['scale'], 'probability')
            self.assertFalse(res['is_exact_shap'])
            self.assertIn('Saabas', res['method'])
            total = float(res['base_value']) + float(res['contributions']['contribution'].sum())
            self.assertLess(abs(total - float(res['probability'])), 1e-6, msg=model_id)


if __name__ == '__main__':
    unittest.main()
