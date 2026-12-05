"""Page 2: Big Data Explorer — Historical analytics, county coverage, temporal & Spark audits."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.app_state import (
    ROOT,
    cached_data_processing_summary,
    cached_error_and_calibration,
    cached_load_model_result,
    cached_load_scope,
)
from app.ui_theme import TEAL_ACCENT, TEAL_PRIMARY, render_notice, render_page_header
from gridrescue.dashboard_data import SCOPES, daily_trend


def _render_daily_explorer() -> None:
    with st.sidebar:
        st.header('Explore observations')
        label = st.selectbox('Data scope', list(SCOPES))
    scope = SCOPES[label]
    data, audit = cached_load_scope(scope)

    min_date = data.date.min().date()
    max_date = data.date.max().date()
    with st.sidebar:
        states = st.multiselect('States', sorted(data.state.unique()), key=scope + '_states')
        available = data if not states else data[data.state.isin(states)]
        county_options = sorted(available.county_label.unique())
        county_key = scope + '_counties'
        if county_key in st.session_state:
            st.session_state[county_key] = [
                c for c in st.session_state[county_key] if c in county_options
            ]
        counties = st.multiselect('Counties', county_options, key=county_key)
        dates = st.date_input('Observation dates', value=(min_date, max_date), key=scope + '_dates')
        minimum = st.number_input(
            'Minimum daily peak customers out',
            min_value=0,
            value=0,
            key=scope + '_severity',
        )

    start, end = (dates[0], dates[-1]) if isinstance(dates, tuple) and dates else (min_date, max_date)
    if states:
        data = data[data.state.isin(states)]
    if counties:
        data = data[data.county_label.isin(counties)]
    data = data[(data.date.dt.date >= start) & (data.date.dt.date <= end)]
    data = data[data.peak_customers_out >= minimum]

    if data.empty:
        st.info('No observations match the selected filters.')
        return

    columns = st.columns(4)
    columns[0].metric('County-time observations', f'{int(data.observations.sum()):,}')
    columns[1].metric('Observed county-days', f'{len(data):,}')
    columns[2].metric('Highest reported customers out', f'{int(data.peak_customers_out.max()):,}')
    columns[3].metric('Slots within observed days', f'{data.observations.sum()/(96*len(data)):.2%}')

    trend = daily_trend(data)
    st.subheader('Mean Reported Customers Out Across Selected Days')
    if scope == 'sample':
        st.scatter_chart(trend[['mean_customers_out']])
    else:
        st.line_chart(trend[['mean_customers_out']])

    st.subheader('Observed 15-Minute Reports Per Day')
    st.bar_chart(trend[['observations']])

    st.subheader('Observed Slots by County-FIPS (Top 15)')
    county_summary = data.groupby('county_label').agg(observations=('observations', 'sum'))
    st.bar_chart(county_summary.sort_values('observations', ascending=False).head(15)[['observations']])

    st.subheader('Historical Summary Findings')
    st.markdown(
        '- Missing EAGLE-I intervals are never treated as confirmed zero outages; slot coverage varies across years and jurisdictions.\n'
        '- Virginia independent cities (`059`/`600`/`700`+ FIPS codes) share names with surrounding counties and retain distinct FIPS keys (`Richmond city vs. county`).'
    )

    model_result = cached_load_model_result()
    if model_result:
        st.caption(
            f"Verified model evidence exists in registry ({model_result.get('status', 'VERIFIED')}); "
            'use Model Laboratory & Historical Replay pages to inspect scores. '
            'Historical analytics view is not live forecasting.'
        )
    else:
        st.caption('Historical EAGLE-I analytics view (2018-2021 only; not live utility predictions).')

    st.dataframe(data.sort_values(['date', 'state', 'county']), hide_index=True, width='stretch')
    st.download_button(
        'Download filtered CSV',
        data.to_csv(index=False),
        file_name=f'gridrescue_{scope}_daily.csv',
        mime='text/csv',
    )
    with st.expander('Scope Integrity & Storage Audit Metadata'):
        st.json(
            {
                'scope': scope,
                'row_counts': audit.get('counts', {}),
                'invalid_reasons': audit.get('invalid_reasons', []),
                'target_status': audit.get('target_status'),
                'timestamp_policy': audit.get('timestamp_policy'),
            }
        )


def _render_temporal_and_coverage() -> None:
    summary = cached_data_processing_summary()
    cov_20 = summary['county_coverage']
    cov_3 = summary['official_3county_coverage']

    render_notice(
        '<strong>Coverage &amp; Missingness Contract:</strong> Up to 96 15-minute intervals exist per UTC day. '
        'Unreported EAGLE-I intervals produce telemetry gaps rather than zeros; consecutive future gaps void a training label.'
    )

    st.subheader('20-County Annual Silver Observation Coverage (2018-2021)')
    heatmap = (
        alt.Chart(cov_20)
        .mark_rect(stroke='#FFFFFF', strokeWidth=1.5)
        .encode(
            x=alt.X('year:O', title='Development Year'),
            y=alt.Y('county:N', sort=alt.EncodingSortField(field='state', order='ascending'), title='County'),
            color=alt.Color(
                'coverage:Q',
                title='Slot Coverage',
                scale=alt.Scale(scheme='tealblues', domain=[0.75, 1.0]),
            ),
            tooltip=[
                'state:N',
                'county:N',
                'fips_code:N',
                'role:N',
                'year:O',
                alt.Tooltip('coverage:Q', format='.2%'),
                alt.Tooltip('clean_rows_4yr:Q', format=','),
            ],
        )
        .properties(height=420)
    )
    st.altair_chart(heatmap, width='stretch')

    st.subheader('Official 3-County Label Eligibility & Positive Rate by Year')
    if not cov_3.empty:
        cov_3 = cov_3.copy()
        cov_3['positive_rate'] = cov_3['positive'] / cov_3['eligible'].clip(lower=1)
        pos_chart = (
            alt.Chart(cov_3)
            .mark_bar()
            .encode(
                x=alt.X('year:O', title='Year'),
                xOffset='county:N',
                y=alt.Y('positive_rate:Q', title='Escalation Label Prevalence', axis=alt.Axis(format='%')),
                color=alt.Color('county:N', title='County', scale=alt.Scale(range=[TEAL_PRIMARY, TEAL_ACCENT, '#64748B'])),
                tooltip=['county:N', 'year:O', alt.Tooltip('eligible:Q', format=','), alt.Tooltip('positive:Q', format=','), alt.Tooltip('positive_rate:Q', format='.2%')],
            )
            .properties(height=300)
        )
        st.altair_chart(pos_chart, width='stretch')
        st.dataframe(cov_3, hide_index=True, width='stretch')

    st.subheader('Outage-Count Distribution & Diurnal Temporal Patterns (2018-2021 Verified Data)')
    col_d1, col_d2 = st.columns(2, gap='large')
    with col_d1:
        county_daily, _ = cached_load_scope('county')
        bins = [-1, 0, 50, 200, 1000, 5000, 25000, 10**9]
        labels = ['0', '1-50', '51-200', '201-1k', '1k-5k', '5k-25k', '25k+']
        dist_series = pd.cut(county_daily['peak_customers_out'], bins=bins, labels=labels)
        dist_df = dist_series.value_counts().reindex(labels).fillna(0).reset_index()
        dist_df.columns = ['Severity Band (Daily Peak)', 'County-Days']
        dist_chart = (
            alt.Chart(dist_df)
            .mark_bar(color=TEAL_PRIMARY)
            .encode(
                x=alt.X('Severity Band (Daily Peak):N', sort=labels, title='Daily Peak Reported Customers Out'),
                y=alt.Y('County-Days:Q', title='Observed County-Days'),
                tooltip=['Severity Band (Daily Peak):N', alt.Tooltip('County-Days:Q', format=',')],
            )
            .properties(title='3-County Daily Peak Severity Distribution', height=280)
        )
        st.altair_chart(dist_chart, width='stretch')

    with col_d2:
        hourly = cached_error_and_calibration()['hourly_metrics']
        h_champ = hourly[(hourly['model'] == 'xgb_history_state') & (hourly['level'] == 'all')] if 'level' in hourly.columns else hourly
        if not h_champ.empty:
            diurnal = (
                alt.Chart(h_champ)
                .mark_line(point=True, color=TEAL_ACCENT, strokeWidth=2.3)
                .encode(
                    x=alt.X('hour_utc:Q', title='UTC Hour (0-23)', scale=alt.Scale(domain=[0, 23])),
                    y=alt.Y('prevalence:Q', title='Observed Escalation Rate', axis=alt.Axis(format='%')),
                    tooltip=['hour_utc:Q', alt.Tooltip('prevalence:Q', format='.2%'), alt.Tooltip('mean_coverage_3h:Q', format='.2%')],
                )
                .properties(title='Diurnal Escalation Rate by UTC Hour (20 Counties)', height=280)
            )
            st.altair_chart(diurnal, width='stretch')


def _render_spark_audit() -> None:
    summary = cached_data_processing_summary()
    c3 = summary['official_3county_counts']
    c20 = summary['pilot_counts']

    st.markdown(
        f"""
        <div class="gr-stat-strip">
          <div class="gr-stat-box">
            <div class="gr-stat-label">Raw Files Scanned (2018-2021)</div>
            <div class="gr-stat-val">{summary['raw_records_2018_2021']:,}</div>
            <div class="gr-stat-note">4 CSVs &bull; Apache Spark {summary['spark_version']}</div>
          </div>
          <div class="gr-stat-box">
            <div class="gr-stat-label">20-County Clean Silver</div>
            <div class="gr-stat-val">{int(c20.get('silver', 0)):,}</div>
            <div class="gr-stat-note">{int(c20.get('invalid', 0)):,} quarantined invalid</div>
          </div>
          <div class="gr-stat-box">
            <div class="gr-stat-label">3-County Clean Silver</div>
            <div class="gr-stat-val">{int(c3.get('silver', 0)):,}</div>
            <div class="gr-stat-note">{int(c3.get('invalid', 0)):,} rejected pre-cleaning</div>
          </div>
          <div class="gr-stat-box">
            <div class="gr-stat-label">Spark Window Build Time</div>
            <div class="gr-stat-val">{summary['spark_memory_runtime_s']:.1f}s / {summary['spark_parquet_runtime_s']:.1f}s</div>
            <div class="gr-stat-note">Memory-only vs. Parquet round-trip</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_l, col_r = st.columns(2, gap='large')
    with col_l:
        st.subheader('Raw 2018-2021 EAGLE-I Ingestion Scan')
        raw_df = summary['yearly_raw_scan']
        chart = (
            alt.Chart(raw_df)
            .mark_bar(color=TEAL_PRIMARY)
            .encode(
                x=alt.X('year:O', title='Dataset Year'),
                y=alt.Y('raw_rows:Q', title='Parsed Rows'),
                tooltip=['year:O', alt.Tooltip('raw_rows:Q', format=','), alt.Tooltip('size_mb:Q', format='.1f', title='File Size (MB)')],
            )
            .properties(height=270)
        )
        st.altair_chart(chart, width='stretch')
        st.dataframe(raw_df, hide_index=True, width='stretch')

    with col_r:
        st.subheader('Data Cleaning & Quarantine Breakdown')
        st.dataframe(summary['official_invalid_reasons'], hide_index=True, width='stretch')
        st.markdown('**20-County Spark Extraction Benchmark (2018-2021)**')
        st.dataframe(summary['pilot_yearly'], hide_index=True, width='stretch')
        st.markdown('**3-County Past-Only Lag Missingness Profile**')
        miss_raw = summary['official_feature_missing']
        if isinstance(miss_raw, list) and miss_raw:
            miss_df = pd.DataFrame(
                [{'Feature': k, 'Missing Anchor Count': int(v)} for k, v in miss_raw[0].items()]
            )
            st.dataframe(miss_df, hide_index=True, width='stretch')


def render() -> None:
    render_page_header(
        'Big Data Explorer & Spark Audit',
        'Inspect Spark-processed historical EAGLE-I outage aggregates (2018-2021), county coverage gaps, and cleaning statistics.',
    )

    view = st.radio(
        'Explorer Section',
        ['Daily Observations (Original)', 'Coverage & Temporal Patterns', 'PySpark Processing Audit'],
        horizontal=True,
        key='explorer_subview',
    )
    if view == 'Daily Observations (Original)':
        _render_daily_explorer()
    elif view == 'Coverage & Temporal Patterns':
        _render_temporal_and_coverage()
    else:
        _render_spark_audit()


render()
