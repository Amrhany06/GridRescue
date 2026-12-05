import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / 'app' / 'dashboard.py'


class AppEndToEndTests(unittest.TestCase):
    def test_overview_renders_primary_metrics_without_errors(self):
        at = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        metric_vals = [m.value for m in at.metric]
        self.assertIn('96,222,547', metric_vals)
        self.assertIn('0.5237 AP', metric_vals)
        self.assertIn('582,532 rows', metric_vals)
        self.assertIn('0.4112 AP', metric_vals)

    def test_big_data_explorer_subviews_render_coverage_distribution_and_spark_audit(self):
        at = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        at = at.switch_page('views/p2_big_data_explorer.py').run()
        self.assertEqual(len(at.exception), 0)

        at.radio[0].set_value('Coverage & Temporal Patterns').run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        self.assertGreaterEqual(len(at.get('vega_lite_chart')), 3)

        at.radio[0].set_value('PySpark Processing Audit').run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        self.assertGreaterEqual(len(at.dataframe), 2)

    def test_model_laboratory_displays_both_separated_cohorts_and_pr_curves(self):
        at = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        at = at.switch_page('views/p3_model_laboratory.py').run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        self.assertGreaterEqual(len(at.get('vega_lite_chart')), 5)
        self.assertGreaterEqual(len(at.dataframe), 4)

        # Switch threshold policy in expanded 20-county section to incumbent
        rule_sb = [s for s in at.selectbox if 'Threshold Rule' in s.label][0]
        if 'incumbent' in rule_sb.options:
            rule_sb.set_value('incumbent').run()
            self.assertEqual(len(at.exception), 0, msg=at.exception)

    def test_historical_replay_scores_past_only_and_reveals_outcome_across_models(self):
        at = AppTest.from_file(str(DASHBOARD), default_timeout=30).run()
        at = at.switch_page('views/p4_historical_replay.py').run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        self.assertEqual(len(at.metric), 4)

        # Test case-study preset jump (Harris TX Feb 2021 Freeze) and reveal outcome
        preset_sb = [s for s in at.selectbox if 'Case Study Presets' in s.label][0]
        harris_preset = [o for o in preset_sb.options if '48201' in o][0]
        preset_sb.set_value(harris_preset).run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)

        # Confirm Official 3-county models are gated off for non-original San Bernardino (06071)
        state_sb = [s for s in at.selectbox if '1. State' in s.label][0]
        state_sb.set_value('California').run()
        county_sb = [s for s in at.selectbox if '2. County' in s.label][0]
        san_b = [o for o in county_sb.options if '06071' in o][0]
        county_sb.set_value(san_b).run()
        model_sb = [s for s in at.selectbox if '6. Verified Compatible Model' in s.label][0]
        self.assertFalse(any('Logistic Regression' in opt for opt in model_sb.options))

        # Switch to Original Los Angeles (06037) and verify both Official & Experimental models work
        county_sb = [s for s in at.selectbox if '2. County' in s.label][0]
        la_opt = [o for o in county_sb.options if '06037' in o][0]
        county_sb.set_value(la_opt).run()
        model_sb = [s for s in at.selectbox if '6. Verified Compatible Model' in s.label][0]
        self.assertTrue(any('Logistic Regression' in opt for opt in model_sb.options))

        # Reveal true outcome and inspect timeline chart
        reveal_btn = [b for b in at.button if 'Reveal True Historical Outcome' in b.label][0]
        reveal_btn.click().run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        self.assertGreaterEqual(len(at.get('vega_lite_chart')), 1)

        # Switch to Explainable AI & verify active replay explanation inherits cleanly
        at = at.switch_page('views/p5_explainable_ai.py').run()
        self.assertEqual(len(at.exception), 0, msg=at.exception)
        self.assertGreaterEqual(len(at.get('vega_lite_chart')), 5)


if __name__ == '__main__':
    unittest.main()
