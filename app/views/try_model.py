"""Try the model: pick a real moment, see the risk and why, then change the situation and watch the risk move."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import data, labels, theme
from gridrescue.final_model import InputError

model = data.model()
rows = data.examples()
usual = data.facts()['prevalence_2021']

theme.page_header('Try the model',
                  'Pick a real moment from the past, see how likely the outage was to grow sharply and why, then '
                  'change the situation yourself and watch the risk move.')

left, right = st.columns([0.9, 1.1], gap='large')

with left:
    st.markdown('##### 1 · Pick a moment')
    order = rows.sort_values(['county', 'when'])
    # Default: the sharpest one-hour jump among clearly risky moments, a typical "growing outage" case.
    jump = (order.delta_60m / (order.lag_60m + 1)).where(
        (order.expected_raw_score > 0.3) & (order.delta_60m >= 300) & order.lag_60m.notna(), -1)
    choice = st.selectbox(
        'County and time', order.index, index=int(np.argmax(jump.to_numpy())),
        format_func=lambda i: f'{rows.county[i]} · {rows.when[i]:%d %b %Y, %H:%M} UTC · '
                              f'{rows.customers_out_t[i]:,.0f} out',
        help='500 real moments from the 20 large counties of the early pilot (2018-2021), stored with the model.')
    base = rows.loc[[choice], model.features].copy()
    b = base.iloc[0]
    key = f'_{choice}'

    st.markdown('##### 2 · Change the situation (optional)')
    out_now = st.number_input('Customers out now', min_value=1, max_value=5_000_000, step=100,
                              value=int(b.customers_out_t), key='out' + key)
    hour = st.slider('Local hour of day', 0, 23, int(b.local_hour), key='hour' + key, format='%d:00')
    active = [w for w in labels.WARNINGS if b[w] >= 0.5]
    warnings = st.multiselect('Weather warnings active', labels.WARNINGS, default=active, key='warn' + key,
                              format_func=labels.name)
    wind_now = 0.0 if pd.isna(b.wx_wind_max_3h) else float(b.wx_wind_max_3h)
    wind = st.slider('Strongest wind in the last 3 hours (m/s)', 0.0, 40.0, min(wind_now, 40.0), 0.5,
                     key='wind' + key, help='10 m/s is a fresh breeze, 20 m/s a gale, 33 m/s hurricane force.')
    nbr_now = 0 if pd.isna(b.nbr_out_t) else int(b.nbr_out_t)
    nbr = st.number_input('Customers out in the bordering counties', min_value=0, max_value=10_000_000,
                          step=100, value=nbr_now, key='nbr' + key)

scenario = base.copy()
s = scenario.iloc[0].copy()
if out_now != int(b.customers_out_t):
    change = out_now - b.customers_out_t
    s.customers_out_t = out_now
    if not pd.isna(b.lag_60m):
        s.delta_60m = out_now - b.lag_60m
    if not pd.isna(b.lag_180m) and b.lag_180m > 0:
        s.relative_growth_180m = out_now / b.lag_180m - 1
    s.rolling_max_180m = np.nanmax([b.rolling_max_180m, out_now])
    s.peak_24h = np.nanmax([b.peak_24h, out_now])
    if not pd.isna(b.county_customers):
        s.pct_out_t = out_now / b.county_customers
        s.pct_peak_24h = s.peak_24h / b.county_customers
    if not pd.isna(b.state_out_t):
        s.state_out_t = max(b.state_out_t + change, out_now)
s.local_hour = hour
for w in labels.WARNINGS:
    s[w] = 1.0 if w in warnings else 0.0
if set(warnings) != set(active):
    s.warn_count = len(warnings)
if wind != min(wind_now, 40.0):
    s.wx_wind_max_3h = wind
    if not pd.isna(b.wx_wind_ms):
        s.wx_wind_ms = min(b.wx_wind_ms, wind)
if nbr != nbr_now:
    s.nbr_out_t = nbr
    if not pd.isna(b.nbr_out_60m):
        s.nbr_delta_60m = nbr - b.nbr_out_60m
    if nbr_now > 0 and not pd.isna(b.nbr_pct_out_t):
        s.nbr_pct_out_t = b.nbr_pct_out_t * nbr / nbr_now
scenario.iloc[0] = s
changed = not np.allclose(scenario.to_numpy(float), base.to_numpy(float), equal_nan=True)

try:
    original = model.predict(base).iloc[0]
    result = model.predict(scenario).iloc[0]
    contrib = model.explain(scenario).iloc[0]
except InputError as error:
    with right:
        theme.callout(f'<b>The model refused this input.</b><br>{theme.esc(error)}', 'bad')
    st.stop()

with right:
    st.markdown('##### 3 · The model\'s answer')
    theme.risk_panel(result.probability, bool(result.alert), usual)
    if changed:
        delta = result.probability - original.probability
        theme.callout(f'<b>Your changes</b> moved the risk from {original.probability:.0%} to '
                      f'{result.probability:.0%} ({delta * 100:+.0f} points).', 'warn' if delta > 0 else 'good')
    st.caption(f'Alert rule: the model raises an alert when its score is at least {model.threshold:.3f}. '
               'This cut-off was fixed in advance so the model catches about half of all escalations.')

usual_base, points = data.explain_points(contrib)
theme.section('Why this answer?',
              f'Every moment starts from the usual risk ({usual_base:.0%}). Each clue then pushes the risk up '
              '(red) or down (green). These are the clues that mattered most here. The numbers are '
              'percentage points and add up exactly to the final risk.')
top = points.reindex(points.abs().sort_values(ascending=False).index[:8])
reason_rows = [{'label': labels.name(f), 'value_text': data.describe(f, s[f]), 'points': p} for f, p in top.items()]
c1, c2 = st.columns([1.15, 0.85], gap='large')
with c1:
    theme.reasons(reason_rows)
    rest = points.drop(top.index).sum()
    st.caption(f'The other {len(points) - len(top)} clues together: {rest:+.1f} points. '
               f'Start {usual_base:.0%} + clues = {result.probability:.0%} (shown after calibration, so it can '
               'differ by a point or two).')
with c2:
    fam = points.groupby(labels.FAMILY_OF).sum().rename('points').reset_index()
    fam.columns = ['family', 'points']
    fam['direction'] = np.where(fam.points > 0, 'raises risk', 'lowers risk')
    chart = alt.Chart(fam).mark_bar(cornerRadius=3, height=16).encode(
        x=alt.X('points:Q', title='Points'),
        y=alt.Y('family:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color('direction:N', scale=alt.Scale(domain=['raises risk', 'lowers risk'],
                                                       range=[theme.ALERT, theme.CALM]), legend=None),
        tooltip=[alt.Tooltip('family:N', title='Group'), alt.Tooltip('points:Q', format='+.1f')],
    ).properties(height=300)
    st.markdown('**The same, grouped by type of clue**')
    st.altair_chart(chart, width='stretch')

with st.expander('See all 63 inputs the model received'):
    shown = pd.DataFrame({'Group': [labels.FAMILY_OF[f] for f in model.features],
                          'Input': [labels.name(f) for f in model.features],
                          'Value': [data.describe(f, s[f]) for f in model.features],
                          'Effect (points)': [round(points[f], 2) for f in model.features]})
    st.dataframe(shown, hide_index=True, width='stretch', height=420)
