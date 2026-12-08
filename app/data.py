"""Cached loaders for everything the app shows. Results come from app/results (see scripts/collect_app_results.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'app' / 'results'
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from gridrescue.final_model import FinalModel  # noqa: E402

from app import labels  # noqa: E402

STATE_CODES = {
    'Alabama': 'AL', 'Alaska': 'AK', 'Arizona': 'AZ', 'Arkansas': 'AR', 'California': 'CA', 'Colorado': 'CO',
    'Connecticut': 'CT', 'Delaware': 'DE', 'District of Columbia': 'DC', 'Florida': 'FL', 'Georgia': 'GA',
    'Hawaii': 'HI', 'Idaho': 'ID', 'Illinois': 'IL', 'Indiana': 'IN', 'Iowa': 'IA', 'Kansas': 'KS',
    'Kentucky': 'KY', 'Louisiana': 'LA', 'Maine': 'ME', 'Maryland': 'MD', 'Massachusetts': 'MA', 'Michigan': 'MI',
    'Minnesota': 'MN', 'Mississippi': 'MS', 'Missouri': 'MO', 'Montana': 'MT', 'Nebraska': 'NE', 'Nevada': 'NV',
    'New Hampshire': 'NH', 'New Jersey': 'NJ', 'New Mexico': 'NM', 'New York': 'NY', 'North Carolina': 'NC',
    'North Dakota': 'ND', 'Ohio': 'OH', 'Oklahoma': 'OK', 'Oregon': 'OR', 'Pennsylvania': 'PA',
    'Puerto Rico': 'PR', 'Rhode Island': 'RI', 'South Carolina': 'SC', 'South Dakota': 'SD', 'Tennessee': 'TN',
    'Texas': 'TX', 'Utah': 'UT', 'Vermont': 'VT', 'Virginia': 'VA', 'Washington': 'WA', 'West Virginia': 'WV',
    'Wisconsin': 'WI', 'Wyoming': 'WY', 'US Virgin Islands': 'VI', 'Guam': 'GU',
}


@st.cache_data(show_spinner=False)
def table(name):
    return pd.read_csv(RESULTS / f'{name}.csv')


def has(name):
    return (RESULTS / name).exists()


@st.cache_data(show_spinner=False)
def facts():
    return json.loads((RESULTS / 'facts.json').read_text(encoding='utf-8'))


@st.cache_data(show_spinner=False)
def test_2022():
    """The one-time 2022 test summary, or None until Job 8 results are collected."""
    path = RESULTS / 'test_2022_summary.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


@st.cache_resource(show_spinner='Loading the frozen model...')
def model():
    return FinalModel.load()


@st.cache_data(show_spinner=False)
def counties():
    frame = pd.read_csv(RESULTS / 'counties.csv', dtype={'fips_code': str})
    frame['code'] = frame.state.map(STATE_CODES).fillna(frame.state)
    frame['label'] = frame.county + ', ' + frame.code
    return frame.set_index('fips_code')


def final_row(group='all', name='context_all'):
    m = table('metrics_2021')
    return m[(m.model == name) & (m.group == group)].iloc[0]


def confusion(row):
    """Confusion counts recovered from rows, positives, precision and recall at the frozen threshold."""
    tp = round(row.recall * row.positives)
    fp = round(tp / row.precision - tp)
    fn = int(row.positives - tp)
    tn = int(row.rows - tp - fp - fn)
    return {'tp': int(tp), 'fp': int(fp), 'fn': fn, 'tn': tn}


@st.cache_data(show_spinner=False)
def examples():
    """Real moments (2018-2021, the 20 pilot counties) stored with the frozen model, with county names."""
    rows = pd.read_csv(ROOT / 'models' / 'final' / 'reference_rows.csv', dtype={'fips_code': str})
    names = counties()
    rows['county'] = rows.fips_code.map(names['label']).fillna(rows.fips_code)
    rows['when'] = pd.to_datetime(rows.timestamp)
    return rows


def explain_points(contrib_row, ordered_by_size=True):
    """Turn log-odds SHAP values into probability points that add up exactly to (final - base).

    Features are added to the base in order of size; each feature's points are the change in probability it
    causes at that step. The split depends on the order, so it is labelled as approximate in the app.
    """
    base = float(contrib_row['base'])
    values = contrib_row.drop('base')
    order = values.abs().sort_values(ascending=False).index if ordered_by_size else values.index
    logit, points = base, {}
    for feature in order:
        before = 1 / (1 + np.exp(-logit))
        logit += float(values[feature])
        points[feature] = (1 / (1 + np.exp(-logit)) - before) * 100
    return 1 / (1 + np.exp(-base)), pd.Series(points)


def describe(feature, value):
    if pd.isna(value):
        return 'not reported'
    kind = labels.unit(feature)
    if kind == 'flag':
        return 'yes' if value >= 0.5 else 'no'
    if kind == 'share':
        return f'{value:.2%}' if value >= 0.001 or value == 0 else f'{value:.3%}'
    if kind == 'customers':
        return f'{value:,.0f} customers'
    if kind == 'hour':
        return f'{int(value):02d}:00'
    if kind == 'month':
        return pd.Timestamp(2021, int(value), 1).strftime('%B')
    if kind == '1 = Sunday':
        return ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'][int(value) - 1]
    if kind == 'minutes':
        return f'{value / 60:,.1f} hours' if value >= 60 else f'{value:.0f} min'
    if kind in ('count', 'of 5', 'of 96'):
        return f'{value:,.0f}'
    if kind in ('°C', 'm/s', 'mm', 'km', 'hPa', 'mph'):
        return f'{value:,.1f} {kind}'
    return f'{value:,.2f}'
