"""Page 5: Explainable AI & Research — Local explanations, global importance, error & calibration audits."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.app_state import (
    ROOT,
    cached_ablation_evidence,
    cached_error_and_calibration,
    cached_experimental_results,
    cached_global_importance,
    cached_model_registry,
    cached_replay_counties,
    cached_verified_model,
)
from app.ui_theme import (
    AMBER_WARN,
    RED_ALERT,
    SLATE_MUTED,
    TEAL_ACCENT,
    TEAL_PRIMARY,
    render_notice,
    render_page_header,
)
from gridrescue.explainability import explain_prediction
from gridrescue.historical_replay import list_date_timestamps, score_historical_anchor


def _render_local_xai_tab() -> None:
    registry = cached_model_registry()
    replay_ctx = st.session_state.get('last_replay_result')

    source_options = ['Curated Benchmark Historical Anchors']
    if replay_ctx is not None:
        source_options.insert(0, 'Active Historical Replay Instance')
    source_choice = st.radio(
        'Explanation Source',
        source_options,
        horizontal=True,
    )

    if source_choice.startswith('Active Historical') and replay_ctx is not None:
        model_id = replay_ctx['model_id']
        feature_row = replay_ctx['feature_row']
        anchor_desc = f"{replay_ctx['county_label']} at {replay_ctx['anchor_iso']}"
        score_val = replay_ctx['score']
        cutoff_val = replay_ctx['threshold']
        prov_badge = replay_ctx.get('provenance', {}).get('badge', 'Historical replay')
        pipe, spec = cached_verified_model(model_id)
    else:
        presets = [
            ('Los Angeles, CA (06037) — 2021-01-01 03:00 UTC (Peak winter event, 24-feat XGBoost)', 'xgb_history_state', '06037', '2021-01-01T03:00:00Z'),
            ('San Bernardino, CA (06071) — 2021-01-01 03:00 UTC (Unseen County, 24-feat XGBoost)', 'xgb_history_state', '06071', '2021-01-01T03:00:00Z'),
            ('Los Angeles, CA (06037) — 2021-01-01 00:00 UTC (Official Audit Anchor, RF CV-Selected)', 'random_forest_cv_selected', '06037', '2021-01-01T00:00:00Z'),
            ('Los Angeles, CA (06037) — 2021-01-01 00:00 UTC (Logistic Regression Log-Odds)', 'logistic_regression_default', '06037', '2021-01-01T00:00:00Z'),
        ]
        chosen_p = st.selectbox('Select Documented Benchmark Anchor', [p[0] for p in presets])
        _, model_id, fips, ts_iso = [p for p in presets if p[0] == chosen_p][0]
        pipe, spec = cached_verified_model(model_id)
        scored = score_historical_anchor(ROOT, model_id, fips, pd.Timestamp(ts_iso), loaded_model=(pipe, spec))
        feature_row = scored['feature_row']
        anchor_desc = f'{fips} at {ts_iso}'
        score_val = scored['score']
        cutoff_val = scored['threshold']
        prov_badge = scored['provenance']['badge']

    exp = explain_prediction(pipe, spec, feature_row)

    if exp['is_exact_shap']:
        render_notice(
            f"<strong>Explanation Engine ({exp['method']}):</strong> Standalone <code>shap</code> Python package is not installed; "
            'XGBoost provides exact native C++ TreeSHAP values (<code>pred_contribs=True</code>) directly on the log-odds margin scale. Provenance: '
            f'<code>{prov_badge}</code>.'
        )
    elif spec.family in ('Decision Tree', 'Random Forest'):
        render_notice(
            f"<strong>Explanation Engine ({exp['method']}):</strong> Uses heuristic Saabas root-to-leaf conditional probability deltas along the tree paths. "
            '<strong>These are Saabas-style path decompositions, NOT exact Shapley / TreeSHAP values</strong> (and standalone <code>shap</code> is not installed). Provenance: '
            f'<code>{prov_badge}</code>.'
        )
    else:
        render_notice(
            f"<strong>Explanation Engine ({exp['method']}):</strong> Computes exact scaled linear log-odds terms mapped back to the 13 standardized predictors. Provenance: "
            f'<code>{prov_badge}</code>.'
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Model Explained', spec.family, f'{spec.feature_count_numeric} numeric predictors', delta_color='off')
    c2.metric('Uncalibrated Score', f'{score_val:.4f}', f'Cutoff {cutoff_val:.4f}', delta_color='off')
    c3.metric('Baseline Value', f"{exp['base_value']:.4f}", exp['scale'], delta_color='off')
    c4.metric('Additivity Error', f"{exp['additivity_error']:.2e}", anchor_desc, delta_color='off')

    contrib_df = exp['contributions'].head(15).copy()
    contrib_df['label'] = contrib_df['feature'] + ' = ' + contrib_df['feature_value']

    chart = (
        alt.Chart(contrib_df)
        .mark_bar()
        .encode(
            y=alt.Y(
                'label:N',
                sort=alt.EncodingSortField(field='abs_contribution', order='descending'),
                title='Feature & Value at Anchor t',
                axis=alt.Axis(labelLimit=280, labelOverlap=False),
            ),
            x=alt.X('contribution:Q', title=f"Signed Contribution ({exp['scale']})"),
            color=alt.condition(
                alt.datum.contribution > 0,
                alt.value(RED_ALERT),
                alt.value(TEAL_PRIMARY),
            ),
            tooltip=[
                'feature:N',
                'feature_value:N',
                alt.Tooltip('contribution:Q', format='+.5f'),
                'direction:N',
            ],
        )
        .properties(title=f'Top 15 Local Feature Attributions ({anchor_desc})', height=390)
    )
    st.altair_chart(chart, width='stretch')
    st.caption(f"{exp['scale_note']} Local attributions describe associative statistical contributions to this model's output, not causal mechanisms of electric grid faults.")

    with st.expander('View Full Feature Attribution Table'):
        st.dataframe(exp['contributions'], hide_index=True, width='stretch')


def _render_global_and_ablations_tab() -> None:
    imp = cached_global_importance()
    abl = cached_ablation_evidence()

    col_l, col_r = st.columns(2, gap='large')
    with col_l:
        st.subheader('Official 3-County RF Global Permutation Importance')
        df_off = imp['official_rf'].sort_values('mean_AP_decrease_when_shuffled', ascending=False)
        ch_off = (
            alt.Chart(df_off)
            .mark_bar(color=TEAL_PRIMARY)
            .encode(
                y=alt.Y('feature:N', sort='-x', title='Predictor'),
                x=alt.X('mean_AP_decrease_when_shuffled:Q', title='Mean AP Drop When Shuffled'),
                tooltip=['feature:N', alt.Tooltip('mean_AP_decrease_when_shuffled:Q', format='.5f'), alt.Tooltip('std_across_repeats:Q', format='.5f')],
            )
            .properties(height=360)
        )
        st.altair_chart(ch_off, width='stretch')

    with col_r:
        st.subheader('20-County XGBoost History Champion Permutation Importance')
        df_xgb = imp['xgb_history_state'].sort_values('mean_ap_drop', ascending=False).head(15)
        ch_xgb = (
            alt.Chart(df_xgb)
            .mark_bar(color=TEAL_ACCENT)
            .encode(
                y=alt.Y('feature:N', sort='-x', title='Predictor (Top 15)'),
                x=alt.X('mean_ap_drop:Q', title='Mean AP Drop (20k Sample)'),
                tooltip=['feature:N', alt.Tooltip('mean_ap_drop:Q', format='.5f')],
            )
            .properties(height=360)
        )
        st.altair_chart(ch_xgb, width='stretch')

    st.subheader('Why hour_utc Ranks #1: Diurnal Reporting Audit vs. Conditional Permutation')
    render_notice(
        'Both Official RF (-0.1728 AP drop) and 20-county XGBoost (-0.1237 AP drop) rely heavily on <code>hour_utc</code>. '
        'Removing <code>hour_utc</code> completely reduces 20-county AP by 0.0731 (from 0.4112 to 0.3381), showing UTC reporting cadence carries real operational prior signal rather than pure spurious artifact—yet also makes predictions sensitive to utility batching schedules.'
    )
    st.dataframe(abl['hour_permutation'], hide_index=True, width='stretch')


def _render_error_calibration_tab() -> None:
    err = cached_error_and_calibration()
    exp = cached_experimental_results()

    col1, col2 = st.columns(2, gap='large')
    with col1:
        st.subheader('Probability Score Calibration (Official 3-County RF)')
        rel = err['reliability_bins']
        diag = pd.DataFrame({'x': [0.0, 1.0], 'y': [0.0, 1.0]})
        c_rel = (
            alt.Chart(rel)
            .mark_line(point=True, color=TEAL_PRIMARY, strokeWidth=2.4)
            .encode(
                x=alt.X('mean_score:Q', title='Mean Uncalibrated Model Score', scale=alt.Scale(domain=[0.0, 1.0])),
                y=alt.Y('observed_fraction:Q', title='Observed Escalation Frequency', scale=alt.Scale(domain=[0.0, 1.0])),
                tooltip=[alt.Tooltip('mean_score:Q', format='.3f'), alt.Tooltip('observed_fraction:Q', format='.3f')],
            )
        )
        c_diag = alt.Chart(diag).mark_line(strokeDash=[5, 4], color=SLATE_MUTED).encode(x='x:Q', y='y:Q')
        st.altair_chart((c_rel + c_diag).properties(height=300), width='stretch')
        st.caption('Brier score: 0.2071 vs. constant prevalence baseline 0.2208.')

    with col2:
        st.subheader('Diurnal False-Alarm & Precision Profile (20 Counties)')
        hm = err['hourly_metrics']
        hm_all = hm[hm['level'] == 'all'] if 'level' in hm.columns else hm
        hm_chart = (
            alt.Chart(hm_all)
            .mark_line(point=True)
            .encode(
                x=alt.X('hour_utc:Q', title='UTC Hour of Day', scale=alt.Scale(domain=[0, 23])),
                y=alt.Y('false_alarms_per_1000:Q', title='False Alarms per 1,000 Negative Rows'),
                color=alt.Color('model:N', title='Model', scale=alt.Scale(range=[TEAL_PRIMARY, AMBER_WARN])),
                tooltip=['model:N', 'hour_utc:Q', alt.Tooltip('precision:Q', format='.3f'), alt.Tooltip('recall:Q', format='.3f'), alt.Tooltip('false_alarms_per_1000:Q', format='.1f')],
            )
            .properties(height=300)
        )
        st.altair_chart(hm_chart, width='stretch')

    col_a, col_b = st.columns(2, gap='large')
    with col_a:
        st.subheader('2021 Error Rate by Month (Official 3-County)')
        em = err['error_by_month']
        em_melt = em.melt(id_vars=['month'], value_vars=['FPR', 'FNR'], var_name='Metric', value_name='Rate')
        st.altair_chart(
            alt.Chart(em_melt).mark_line(point=True).encode(
                x=alt.X('month:N', title='Month'),
                y=alt.Y('Rate:Q', axis=alt.Axis(format='%')),
                color=alt.Color('Metric:N', scale=alt.Scale(range=[AMBER_WARN, RED_ALERT])),
                tooltip=['month:N', 'Metric:N', alt.Tooltip('Rate:Q', format='.2%')],
            ).properties(height=250),
            width='stretch',
        )

    with col_b:
        st.subheader('Missing History & Jurisdiction Error Splits')
        st.dataframe(err['error_by_missing_history'], hide_index=True, width='stretch')
        st.dataframe(err['error_by_fips'], hide_index=True, width='stretch')

    st.subheader('Operational Flag-Run Workload (Post-Audit 2021 Replay)')
    wk = exp['workload_summary']
    wk_champ = wk[(wk['model'] == 'xgb_history_state') & (wk['rule'].isin(['target_50', 'incumbent', 'target_60']))]
    st.dataframe(
        wk_champ[['group', 'rule', 'flag_runs', 'flag_runs_per_eligible_county_day', 'runs_all_rows_negative', 'positive_runs_with_flag']],
        hide_index=True,
        width='stretch',
    )


def render() -> None:
    render_page_header(
        'Explainable AI, Diagnostics & Research Synthesis',
        'Inspect local prediction attributions, global permutation importance, calibration reliability, and scientific error patterns.',
    )

    tab1, tab2, tab3 = st.tabs(
        [
            'Local Prediction Explanations',
            'Global Importance & Ablations',
            'Error Analysis & Calibration',
        ]
    )
    with tab1:
        _render_local_xai_tab()
    with tab2:
        _render_global_and_ablations_tab()
    with tab3:
        _render_error_calibration_tab()


render()
