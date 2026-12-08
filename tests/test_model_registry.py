import pytest

# Pipeline and research tests need the full requirements.txt (Spark, scikit-learn, joblib);
# they skip cleanly in the dashboard-only environment from app/requirements.txt.
for _module in ('pyspark', 'sklearn', 'joblib'):
    pytest.importorskip(_module)

import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from gridrescue.model_registry import (
    COHORT_EXPERIMENTAL_20,
    COHORT_OFFICIAL_3,
    ModelVerificationError,
    discover_model_registry,
    is_county_compatible,
    load_verified_model,
    resolve_model_threshold,
)


class ModelRegistryTests(unittest.TestCase):
    def test_discovers_all_15_verified_binaries_with_valid_checksums(self):
        registry = discover_model_registry(ROOT, verify_hashes=True)
        expected_ids = {
            'frozen_development_pipeline',
            'logistic_regression_default',
            'decision_tree_default',
            'decision_tree_cv_selected',
            'random_forest_default',
            'random_forest_cv_selected',
            'pilot_numeric',
            'pilot_state',
            'pilot_fips',
            'pilot_both',
            'rf_history_state',
            'rf_history_both',
            'xgb_original_state',
            'xgb_history_state',
            'xgb_history_without_hour_state',
        }
        self.assertEqual(set(registry.keys()), expected_ids)
        for model_id, spec in registry.items():
            self.assertTrue(spec.artifact_path.exists(), msg=model_id)
            self.assertTrue(spec.verified_sha256, msg=f'{model_id} SHA verification failed')
            self.assertIsNotNone(spec.expected_sha256, msg=f'{model_id} missing manifest SHA')
            self.assertEqual(spec.actual_sha256, spec.expected_sha256, msg=model_id)

    def test_strict_cohort_compatibility_separates_official_and_expanded_models(self):
        registry = discover_model_registry(ROOT, verify_hashes=False)
        official_rf = registry['random_forest_cv_selected']
        self.assertEqual(official_rf.cohort_id, COHORT_OFFICIAL_3)
        self.assertEqual(set(official_rf.compatible_fips), {'06037', '12086', '48201'})
        self.assertTrue(is_county_compatible(official_rf, '06037'))
        self.assertFalse(is_county_compatible(official_rf, '06071'))
        self.assertFalse(is_county_compatible(official_rf, '36047'))

        champion = registry['xgb_history_state']
        self.assertEqual(champion.cohort_id, COHORT_EXPERIMENTAL_20)
        self.assertEqual(len(champion.compatible_fips), 20)
        self.assertTrue(is_county_compatible(champion, '06071'))
        self.assertTrue(is_county_compatible(champion, '36047'))
        self.assertEqual(champion.feature_count_numeric, 24)
        self.assertTrue(champion.uses_state)
        self.assertFalse(champion.uses_fips)

    def test_tampered_binary_fails_closed_on_load(self):
        registry = discover_model_registry(ROOT, verify_hashes=False)
        lr_spec = registry['logistic_regression_default']
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            fake_path = tmp_root / 'artifacts' / 'modeling' / 'logistic_regression_default.joblib'
            fake_path.parent.mkdir(parents=True, exist_ok=True)
            fake_path.write_bytes(b'corrupted-model-bytes')
            # Tamper test by copying minimal spec pointed at corrupted file
            with self.assertRaises(ModelVerificationError):
                load_verified_model(
                    ROOT,
                    'logistic_regression_default',
                    override_artifact_path=fake_path,
                )

    def test_threshold_resolution_reads_primary_json_cutoffs(self):
        registry = discover_model_registry(ROOT, verify_hashes=False)
        thr_xgb, label_xgb = resolve_model_threshold(ROOT, registry['xgb_history_state'], 'incumbent')
        self.assertAlmostEqual(thr_xgb, 0.2670107781887054, places=12)
        self.assertIn('0.2670', label_xgb)

        thr_r50, _ = resolve_model_threshold(ROOT, registry['xgb_history_state'], 'accuracy_recall_50')
        self.assertAlmostEqual(thr_r50, 0.31280517578124994, places=12)

        thr_off, _ = resolve_model_threshold(ROOT, registry['random_forest_cv_selected'])
        self.assertAlmostEqual(thr_off, 0.5, places=12)

    def test_loaded_official_and_xgb_models_match_reload_fixtures(self):
        frozen_pipe, frozen_spec = load_verified_model(ROOT, 'frozen_development_pipeline')
        sample = pd.read_parquet(ROOT / 'artifacts' / 'modeling' / 'development_reload_sample.parquet')
        X_frozen = sample[list(frozen_spec.input_columns)]
        probs = frozen_pipe.predict_proba(X_frozen)[:, 1]
        preds = (probs > 0.5).astype(int)
        self.assertLess(float(np.max(np.abs(probs - sample['expected_score'].to_numpy()))), 1e-12)
        self.assertTrue(np.array_equal(preds, sample['expected_prediction'].to_numpy()))

        xgb_pipe, xgb_spec = load_verified_model(ROOT, 'xgb_history_state')
        hist_file = sorted((ROOT / 'artifacts' / 'modeling' / 'local_improvement' / 'history' / 's06' / 'split=validation').glob('*.parquet'))[0]
        hist_sample = pd.read_parquet(hist_file).head(15)
        X_xgb = hist_sample[list(xgb_spec.input_columns)]
        xgb_probs = xgb_pipe.predict_proba(X_xgb)[:, 1]
        self.assertEqual(xgb_probs.shape, (15,))
        self.assertTrue(np.all((xgb_probs >= 0.0) & (xgb_probs <= 1.0)))


if __name__ == '__main__':
    unittest.main()
