"""The Streamlit app renders every page, reacts to what-if changes, and its labels cover every model input."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = str(ROOT / 'app' / 'dashboard.py')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

PAGES = ['views/home.py', 'views/try_model.py', 'views/results.py', 'views/method.py']


def open_page(page):
    at = AppTest.from_file(DASHBOARD, default_timeout=90).run()
    if page != 'views/home.py':
        at.switch_page(page).run()
    return at


def page_text(at):
    return ' '.join(str(m.value) for m in at.markdown)


@pytest.mark.parametrize('page', PAGES)
def test_every_page_renders_without_errors(page):
    at = open_page(page)
    assert not at.exception, at.exception


def test_overview_shows_the_national_scale_and_score():
    text = page_text(open_page('views/home.py'))
    assert '3,036' in text and '96.2 M' in text and '3.8x' in text


def test_results_confusion_matrix_matches_the_2021_counts():
    at = open_page('views/results.py')
    charts = at.get('vega_lite_chart')
    assert charts and any('466,356' in json.dumps(str(c.proto)) for c in charts)


def test_final_2022_tab_shows_the_frozen_test_and_its_filter_works():
    if not (ROOT / 'app' / 'results' / 'test_2022_summary.json').exists():
        pytest.skip('2022 results not collected')
    at = open_page('views/results.py')
    assert 'Final 2022 test' in [t.label for t in at.tabs]
    assert '11,427,540' in page_text(at)
    box = [s for s in at.selectbox if s.key == 'group22'][0]
    box.set_value('unseen_states').run()
    assert not at.exception, at.exception


def test_what_if_tornado_warning_raises_the_risk():
    at = AppTest.from_file(str(ROOT / 'app' / 'views' / 'try_model.py'), default_timeout=90).run()
    before = [m.value for m in at.markdown if 'gr-risk-value' in m.value][0]
    at.multiselect[0].set_value(['warn_tornado']).run()
    assert not at.exception, at.exception
    after = [m.value for m in at.markdown if 'gr-risk-value' in m.value][0]
    pct = lambda html: int(html.split('gr-risk-value">')[1].split('%')[0])  # noqa: E731
    assert pct(after) > pct(before)
    assert any('Your changes' in m.value for m in at.markdown)


def test_labels_cover_every_model_input_in_the_right_family():
    pytest.importorskip('sklearn')  # gridrescue.explain imports the training code; the dashboard itself does not
    from app import labels
    from gridrescue import explain
    from gridrescue.final_model import FinalModel

    features = FinalModel.load().features
    assert set(labels.NAMES) == set(features)
    assert {k: list(v) for k, v in explain.FAMILIES.items()} == labels.FAMILIES


def test_explanation_points_add_up_to_the_model_score():
    from app.data import explain_points
    from gridrescue.final_model import FinalModel

    model = FinalModel.load()
    rows = pd.read_csv(ROOT / 'models/final/reference_rows.csv', dtype={'fips_code': str}).head(20)
    contrib = model.explain(rows)
    raw = model.score(rows)
    for i in range(len(rows)):
        start, points = explain_points(contrib.iloc[i])
        assert abs(start * 100 + points.sum() - raw[i] * 100) < 1e-3
    assert np.allclose(contrib.sum(axis=1), np.log(raw / (1 - raw)), atol=1e-4)
