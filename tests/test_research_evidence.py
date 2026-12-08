import pytest

# Pipeline and research tests need the full requirements.txt (Spark, scikit-learn, joblib);
# they skip cleanly in the dashboard-only environment from app/requirements.txt.
for _module in ('pyspark', 'sklearn', 'joblib'):
    pytest.importorskip(_module)

import unittest
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from gridrescue.research_evidence import (
    load_ablation_evidence,
    load_data_processing_summary,
    load_error_and_calibration_evidence,
    load_experimental_pr_curve,
    load_experimental_results,
    load_global_importance_evidence,
    load_official_3county_results,
    load_official_pr_curves,
    load_overview_summary,
)


class ResearchEvidenceTests(unittest.TestCase):
    def test_overview_and_data_audit_summaries_match_primary_json_facts(self):
        overview = load_overview_summary(ROOT)
        self.assertEqual(overview['official_dev_rows'], 406240)
        self.assertEqual(overview['expanded_val_rows'], 582532)
        self.assertAlmostEqual(overview['champ_ap'], 0.411168, places=6)
        self.assertAlmostEqual(overview['champ_roc_auc'], 0.700933, places=6)
        self.assertAlmostEqual(overview['official_winner_ap'], 0.523669, places=6)

        audit = load_data_processing_summary(ROOT)
        self.assertEqual(audit['raw_records_2018_2021'], 96222547)
        self.assertEqual(audit['pilot_counties_count'], 20)
        self.assertGreater(len(audit['yearly_raw_scan']), 0)
        self.assertGreater(len(audit['county_coverage']), 0)

    def test_official_3county_cohort_stays_strictly_separate_with_real_pr_curves(self):
        official = load_official_3county_results(ROOT)
        self.assertEqual(len(official['comparison_table']), 6)
        self.assertIn('Logistic Regression', set(official['cv_folds']['model']))
        self.assertEqual(len(official['cv_folds']), 9)
        pr_curves = load_official_pr_curves(ROOT, max_points=120)
        self.assertEqual(len(pr_curves['model'].unique()), 5)
        self.assertGreater(len(pr_curves), 50)

    def test_experimental_20county_and_pr_curves_are_verified_from_saved_artifacts(self):
        exp = load_experimental_results(ROOT)
        self.assertGreaterEqual(len(exp['geography_pilot']), 1)
        self.assertGreaterEqual(len(exp['dev_metrics_20county']), 1)
        self.assertGreater(len(exp['paired_bootstrap_ci']), 0)

        pr_xgb = load_experimental_pr_curve(ROOT, 'xgb_history_state', split='development', max_points=250)
        self.assertLessEqual(len(pr_xgb), 255)
        self.assertEqual(set(pr_xgb.columns), {'recall', 'precision', 'model', 'split'})
        self.assertGreater(len(pr_xgb), 50)

    def test_importance_ablation_and_error_calibration_evidence_load_cleanly(self):
        imp = load_global_importance_evidence(ROOT)
        self.assertEqual(len(imp['official_rf']), 13)
        self.assertGreater(len(imp['xgb_history_state']), 10)

        abl = load_ablation_evidence(ROOT)
        self.assertEqual(len(abl['official_rf_ablation']), 2)
        self.assertEqual(len(abl['hour_permutation']), 3)

        err = load_error_and_calibration_evidence(ROOT)
        self.assertEqual(len(err['reliability_bins']), 10)
        self.assertEqual(len(err['error_by_month']), 12)
        self.assertGreater(len(err['hourly_metrics']), 20)


if __name__ == '__main__':
    unittest.main()
