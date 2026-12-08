import pytest

# Pipeline and research tests need the full requirements.txt (Spark, scikit-learn, joblib);
# they skip cleanly in the dashboard-only environment from app/requirements.txt.
for _module in ('pyspark', 'sklearn', 'joblib'):
    pytest.importorskip(_module)

from datetime import timedelta
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from gridrescue.historical_replay import (
    CohortMismatchError,
    HOLDOUT_CUTOFF_UTC,
    HoldoutBoundaryError,
    UnavailableAnchorError,
    build_past_only_features,
    list_replay_counties,
    query_county_silver_window,
    reveal_historical_outcome,
    score_historical_anchor,
)


def _utc(ts) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    return stamp.tz_localize('UTC') if stamp.tzinfo is None else stamp.tz_convert('UTC')


class HistoricalReplayTests(unittest.TestCase):
    def test_lists_all_20_counties_with_roles(self):
        counties = list_replay_counties(ROOT)
        self.assertEqual(len(counties), 20)
        self.assertEqual(set(counties['role'].unique()), {'original', 'other_seen', 'unseen_county', 'unseen_state'})
        self.assertEqual(int((counties['role'] == 'original').sum()), 3)
        self.assertEqual(int((counties['role'] == 'unseen_state').sum()), 4)

    def test_rejects_2022_timestamps_across_queries_features_outcome_and_scoring(self):
        ts_2022 = pd.Timestamp('2022-01-01T00:00:00Z')
        with self.assertRaises(HoldoutBoundaryError):
            query_county_silver_window(ROOT, '06037', pd.Timestamp('2021-12-31T21:00:00Z'), ts_2022)
        with self.assertRaises(HoldoutBoundaryError):
            build_past_only_features(pd.DataFrame(), '06037', ts_2022)
        with self.assertRaises(HoldoutBoundaryError):
            reveal_historical_outcome(ROOT, '06037', ts_2022)
        with self.assertRaises(HoldoutBoundaryError):
            score_historical_anchor(ROOT, 'xgb_history_state', '06037', ts_2022)

        boundary_anchor = pd.Timestamp('2021-12-31T22:00:00Z')
        boundary_silver = pd.DataFrame({
            'fips_code': ['06037', '06037'],
            'county': ['Los Angeles', 'Los Angeles'],
            'state': ['California', 'California'],
            'timestamp': [boundary_anchor - timedelta(minutes=15), boundary_anchor],
            'customers_out': [50.0, 55.0],
        })
        boundary_outcome = reveal_historical_outcome(ROOT, '06037', boundary_anchor, silver_df=boundary_silver)
        self.assertEqual(boundary_outcome['status'], 'purged_holdout_boundary')
        self.assertIsNone(boundary_outcome['actual_y'])

    def test_past_only_features_match_label_audit_and_history_parquets_exactly(self):
        audit_df = pd.read_parquet(ROOT / 'data' / 'windows' / 'gold' / 'county' / 'label_audit' / 'part-00000.parquet')
        single_slot = audit_df[audit_df['history_slots_60m'] == 1].head(2)
        partial = audit_df[(audit_df['history_slots_60m'].between(2, 4)) & (audit_df['lag_15m'].isna())].head(2)
        complete_2021 = audit_df[(audit_df['timestamp'].dt.year == 2021) & (audit_df['history_slots_60m'] == 5) & (audit_df['weekday_utc'] == 1)].head(2)
        samples_audit = pd.concat([single_slot, partial, complete_2021], ignore_index=True)

        official_13_cols = [
            'customers_out_t', 'lag_15m', 'lag_60m', 'delta_60m',
            'rolling_mean_60m', 'rolling_variance_60m', 'history_slots_60m',
            'hour_utc', 'weekday_utc', 'month_utc',
            'lag_15m_missing', 'lag_60m_missing', 'delta_60m_missing',
        ]
        for _, row in samples_audit.iterrows():
            ts = _utc(row['timestamp'])
            silver_win = query_county_silver_window(ROOT, row['fips_code'], ts - timedelta(hours=4), ts)
            built = build_past_only_features(silver_win, row['fips_code'], ts, include_extended_history=False)
            for col in official_13_cols:
                expected = float(row[col]) if not col.endswith('_missing') else (1.0 if pd.isna(row[col[:-8]]) else 0.0)
                if np.isnan(expected):
                    self.assertTrue(np.isnan(built[col]), msg=f'{col} expected NaN at {ts}')
                else:
                    self.assertAlmostEqual(float(built[col]), expected, places=7, msg=f'{col} mismatch at {ts}')

        # Verify extended 24-feature parity on 2021 unseen-state New York & California history validation rows
        for state_dir in ['s06', 's36']:
            hfile = sorted((ROOT / 'artifacts' / 'modeling' / 'local_improvement' / 'history' / state_dir / 'split=validation').glob('*.parquet'))[0]
            hdf = pd.read_parquet(hfile).dropna(subset=['lag_180m', 'trend_30m']).head(3)
            hdf_miss = pd.read_parquet(hfile)
            hdf_miss = hdf_miss[hdf_miss['relative_growth_180m_missing'] == 1].head(2)
            for _, row in pd.concat([hdf, hdf_miss], ignore_index=True).iterrows():
                ts = _utc(row['timestamp'])
                silver_win = query_county_silver_window(ROOT, row['fips_code'], ts - timedelta(hours=4), ts)
                built = build_past_only_features(silver_win, row['fips_code'], ts, include_extended_history=True)
                self.assertEqual(built['state'], row['state'])
                for col in [
                    'customers_out_t', 'lag_15m', 'lag_60m', 'delta_60m', 'rolling_mean_60m',
                    'rolling_variance_60m', 'history_slots_60m', 'hour_utc', 'weekday_utc', 'month_utc',
                    'lag_15m_missing', 'lag_60m_missing', 'delta_60m_missing',
                    'lag_120m', 'lag_180m', 'delta_180m', 'rolling_max_180m', 'reporting_coverage_180m',
                    'trend_30m', 'relative_growth_180m', 'lag_120m_missing', 'lag_180m_missing',
                    'trend_30m_missing', 'relative_growth_180m_missing',
                ]:
                    expected = float(row[col])
                    if np.isnan(expected):
                        self.assertTrue(np.isnan(built[col]), msg=f'{col} expected NaN at {ts} {row["fips_code"]}')
                    else:
                        self.assertAlmostEqual(float(built[col]), expected, places=7, msg=f'{col} mismatch at {ts} {row["fips_code"]}')

    def test_future_mutation_never_changes_past_only_features(self):
        anchor = pd.Timestamp('2021-07-15T12:00:00Z')
        silver_win = query_county_silver_window(ROOT, '06037', anchor - timedelta(hours=4), anchor + timedelta(hours=4))
        clean_feats = build_past_only_features(silver_win, '06037', anchor, include_extended_history=True)

        mutated = silver_win.copy()
        mutated.loc[mutated['timestamp'] > anchor, 'customers_out'] = 999999
        mutated_feats = build_past_only_features(mutated, '06037', anchor, include_extended_history=True)
        for key, val in clean_feats.items():
            if isinstance(val, float) and np.isnan(val):
                self.assertTrue(np.isnan(mutated_feats[key]), msg=key)
            else:
                self.assertEqual(val, mutated_feats[key], msg=key)

    def test_missing_anchor_and_incomplete_future_horizon_fail_safely(self):
        anchor = pd.Timestamp('2021-06-10T12:00:00Z')
        base = pd.DataFrame({
            'fips_code': ['06037', '06037', '06037'],
            'county': ['Los Angeles', 'Los Angeles', 'Los Angeles'],
            'state': ['California', 'California', 'California'],
            'timestamp': [
                anchor - timedelta(minutes=15),
                anchor,
                anchor + timedelta(minutes=30),
            ],
            'customers_out': [100.0, 120.0, 5000.0],
        })
        with self.assertRaises(UnavailableAnchorError):
            build_past_only_features(base, '06037', anchor + timedelta(minutes=15))

        outcome = reveal_historical_outcome(ROOT, '06037', anchor, silver_df=base)
        self.assertEqual(outcome['status'], 'incomplete_horizon')
        self.assertIsNone(outcome['actual_y'])
        self.assertEqual(outcome['future_slots'], 1)

    def test_official_model_blocks_out_of_cohort_county_scoring(self):
        anchor = pd.Timestamp('2021-06-10T12:00:00Z')
        with self.assertRaises(CohortMismatchError):
            score_historical_anchor(ROOT, 'random_forest_cv_selected', '06071', anchor)

    def test_classifies_in_sample_vs_out_of_sample_provenance_by_model_date_and_county(self):
        from gridrescue.historical_replay import classify_replay_provenance
        from gridrescue.model_registry import discover_model_registry

        reg = discover_model_registry(ROOT, verify_hashes=False)
        counties = list_replay_counties(ROOT).set_index('fips_code')

        # frozen_development_pipeline was refit on all 2018-2021 dev rows -> ALWAYS in-sample
        prov_frozen = classify_replay_provenance(reg['frozen_development_pipeline'], counties.loc['06037'].to_dict(), pd.Timestamp('2021-07-15T12:00:00Z'))
        self.assertTrue(prov_frozen['is_in_sample'])
        self.assertIn('in-sample', prov_frozen['badge'].lower())

        # Official 2018-2020 trained models: in-sample on 2020, out-of-sample on 2021
        prov_rf_2020 = classify_replay_provenance(reg['random_forest_cv_selected'], counties.loc['06037'].to_dict(), pd.Timestamp('2020-07-15T12:00:00Z'))
        self.assertTrue(prov_rf_2020['is_in_sample'])
        prov_rf_2021 = classify_replay_provenance(reg['random_forest_cv_selected'], counties.loc['06037'].to_dict(), pd.Timestamp('2021-07-15T12:00:00Z'))
        self.assertFalse(prov_rf_2021['is_in_sample'])

        # XGBoost 20-county champion: in-sample for seen county in 2019, unseen spatial in 2019 for NY 36047, out-of-sample in 2021
        prov_xgb_la_19 = classify_replay_provenance(reg['xgb_history_state'], counties.loc['06037'].to_dict(), pd.Timestamp('2019-06-01T00:00:00Z'))
        self.assertTrue(prov_xgb_la_19['is_in_sample'])
        prov_xgb_ny_19 = classify_replay_provenance(reg['xgb_history_state'], counties.loc['36047'].to_dict(), pd.Timestamp('2019-06-01T00:00:00Z'))
        self.assertFalse(prov_xgb_ny_19['is_in_sample'])
        self.assertIn('unseen', prov_xgb_ny_19['badge'].lower())
        prov_xgb_la_21 = classify_replay_provenance(reg['xgb_history_state'], counties.loc['06037'].to_dict(), pd.Timestamp('2021-07-15T12:00:00Z'))
        self.assertFalse(prov_xgb_la_21['is_in_sample'])

    def test_all_15_models_score_compatible_anchor_cleanly(self):
        from gridrescue.model_registry import discover_model_registry

        reg = discover_model_registry(ROOT, verify_hashes=False)
        anchor = pd.Timestamp('2021-01-20T01:00:00Z')
        self.assertEqual(len(reg), 15)
        for model_id in reg:
            res = score_historical_anchor(ROOT, model_id, '06037', anchor)
            self.assertGreaterEqual(res['score'], 0.0, msg=model_id)
            self.assertLessEqual(res['score'], 1.0, msg=model_id)
            self.assertIn(res['decision'], (0, 1), msg=model_id)


if __name__ == '__main__':
    unittest.main()
