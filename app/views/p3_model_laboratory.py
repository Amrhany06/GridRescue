"""Page 3: Model Laboratory — Strictly separated coursework vs. expanded 20-county studies."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app.app_state import (
    cached_ablation_evidence,
    cached_experimental_pr_curve,
    cached_experimental_results,
    cached_official_pr_curves,
    cached_official_results,
)
from app.ui_theme import (
    AMBER_WARN,
    TEAL_ACCENT,
    TEAL_PRIMARY,
    render_confusion_matrix_chart,
    render_notice,
    render_page_header,
    render_pr_curve_chart,
)
from gridrescue.research_evidence import parse_confusion_matrix_str


def _render_official_coursework_tab() -> None:
    data = cached_official_results()
    comp = data['comparison_table']
    cv = data['cv_folds']
    cms = data['confusion_matrices']

    render_notice(
        '<strong>Official Coursework Population:</strong> Logistic Regression, Decision Tree, and Random Forest trained on '
        '<strong>303,791 rows (2018-2020)</strong> and evaluated on <strong>102,449 rows (2021)</strong> across Los Angeles (06037), '
        'Miami-Dade (12086), and Harris (48201) using 13 past-only numeric predictors and a fixed <code>score &gt; 0.50</code> rule (positive prevalence 32.91%).'
    )

    display = comp.copy()
    st.subheader('Model & Hyperparameter Comparison (2021 Validation)')
    show_cols = [
        'model', 'version', 'parameters', 'cv_average_precision_mean', 'cv_average_precision_std',
        'average_precision', 'roc_auc', 'precision', 'recall', 'f1', 'accuracy', 'fit_seconds',
    ]
    st.dataframe(
        display[show_cols].style.format(
            {
                'cv_average_precision_mean': '{:.4f}',
                'cv_average_precision_std': '{:.4f}',
                'average_precision': '{:.4f}',
                'roc_auc': '{:.4f}',
                'precision': '{:.4f}',
                'recall': '{:.4f}',
                'f1': '{:.4f}',
                'accuracy': '{:.4f}',
                'fit_seconds': '{:.2f}s',
            }
        ),
        hide_index=True,
        width='stretch',
    )

    col_l, col_r = st.columns([1.25, 1.0], gap='large')
    with col_l:
        st.subheader('Empirical Precision-Recall Curves (2021, Saved Parquet Scores)')
        pr_df = cached_official_pr_curves(max_points=220)
        if pr_df.empty:
            st.warning('Saved validation prediction parquets not found; aggregate table above remains verified.')
        else:
            prevalence = float(comp['prevalence'].iloc[0])
            st.altair_chart(
                render_pr_curve_chart(
                    pr_df,
                    prevalence_baseline=prevalence,
                    title='2021 Validation Precision-Recall Curves (n=102,449)',
                ),
                width='stretch',
            )

    with col_r:
        st.subheader('Confusion Matrix Inspector')
        cms = cms.copy()
        cms['label'] = cms['model'] + ' (' + cms['version'] + ')'
        chosen = st.selectbox('Select Official Model Configuration', cms['label'].tolist(), index=len(cms) - 1)
        row = cms.loc[cms['label'] == chosen].iloc[0]
        st.altair_chart(
            render_confusion_matrix_chart(
                int(row['tn']), int(row['fp']), int(row['fn']), int(row['tp']),
                title=f"{chosen} — AP {row['average_precision']:.4f} | ROC-AUC {row['roc_auc']:.4f}",
            ),
            width='stretch',
        )

    st.subheader('Expanding Chronological Cross-Validation Folds (4-Hour Purge Embargo)')
    cv_chart = (
        alt.Chart(cv)
        .mark_line(point=True, strokeWidth=2.4)
        .encode(
            x=alt.X('fold:N', sort=['2018_H2', '2019', '2020'], title='Chronological Validation Fold'),
            y=alt.Y('average_precision:Q', title='Validation Average Precision', scale=alt.Scale(zero=False)),
            color=alt.Color('model:N', title='Model', scale=alt.Scale(range=[TEAL_PRIMARY, '#1D4ED8', AMBER_WARN])),
            tooltip=['model:N', 'fold:N', alt.Tooltip('average_precision:Q', format='.4f'), alt.Tooltip('roc_auc:Q', format='.4f'), alt.Tooltip('validation_rows:Q', format=',')],
        )
        .properties(height=280)
    )
    st.altair_chart(cv_chart, width='stretch')


def _render_expanded_research_tab() -> None:
    exp = cached_experimental_results()
    dev_m = exp['dev_metrics_20county']
    pilot_m = exp['geography_pilot']
    workload = exp['workload_summary']

    render_notice(
        '<strong>Expanded 20-County Research Population (Separate Cohort):</strong> Models trained on '
        '<strong>1,053,328 rows (2018-2020, 12 seen counties across CA, FL, PA, TX)</strong> and evaluated on '
        '<strong>582,532 rows (2021, 20 counties including 4 unseen counties in seen states &amp; 4 unseen NY counties)</strong>. '
        'Overall 2021 prevalence is 20.32%.',
        warn=False,
    )

    col_f1, col_f2, col_f3 = st.columns(3)
    groups = sorted(dev_m['group'].unique().tolist())
    default_grp_idx = groups.index('all') if 'all' in groups else 0
    chosen_group = col_f1.selectbox('Evaluation Slice', groups, index=default_grp_idx)

    rules = sorted(dev_m['rule'].unique().tolist())
    default_rule_idx = rules.index('target_60') if 'target_60' in rules else 0
    chosen_rule = col_f2.selectbox('OOF-Frozen Threshold Rule', rules, index=default_rule_idx)

    pr_split = col_f3.radio('PR Curve Split', ['development', 'oof'], horizontal=True)

    sub = dev_m[(dev_m['group'] == chosen_group) & (dev_m['rule'] == chosen_rule)].copy()
    st.subheader(f'Model Performance on Slice `{chosen_group}` (Rule: `{chosen_rule}`)')
    if sub.empty:
        st.info('No saved metrics for that exact slice/rule combination (e.g. `incumbent` is recorded for `xgb_history_state`). Try `target_60`.')
    else:
        cols_show = [
            'model', 'threshold', 'average_precision', 'roc_auc',
            'precision', 'recall', 'f1', 'accuracy', 'false_alarms_per_1000', 'rows', 'positive',
        ]
        st.dataframe(
            sub[cols_show].sort_values('average_precision', ascending=False).style.format(
                {
                    'threshold': '{:.4f}',
                    'average_precision': '{:.6f}',
                    'roc_auc': '{:.6f}',
                    'precision': '{:.4f}',
                    'recall': '{:.4f}',
                    'f1': '{:.4f}',
                    'accuracy': '{:.4f}',
                    'false_alarms_per_1000': '{:.2f}',
                    'rows': '{:,}',
                    'positive': '{:,}',
                }
            ),
            hide_index=True,
            width='stretch',
        )

    col_l, col_r = st.columns([1.25, 1.0], gap='large')
    with col_l:
        st.subheader(f'Precision-Recall Curves ({pr_split.upper()} Exact Replay)')
        curves = []
        for mk in ['xgb_history_state', 'xgb_original_state', 'rf_history_state', 'rf_original_state', 'xgb_history_without_hour_state']:
            c = cached_experimental_pr_curve(mk, split=pr_split, max_points=260)
            if not c.empty:
                curves.append(c)
        if curves:
            pr_all = pd.concat(curves, ignore_index=True)
            prev = 0.20317338789972053 if pr_split == 'development' else 0.243133
            st.altair_chart(
                render_pr_curve_chart(
                    pr_all,
                    prevalence_baseline=prev,
                    title=f'20-County {pr_split.title()} Precision-Recall Curves',
                ),
                width='stretch',
            )
            st.caption('Note: PR curves shown exclusively for the 5 models with archived replay PR score arrays; earlier 20-county RF geography variants (`numeric`, `fips`, `both`) retain tabular confusion matrices below without fabricating curve geometry.')

    with col_r:
        st.subheader('Confusion Matrix & Threshold Trade-off')
        if not sub.empty:
            row_m = sub.sort_values('average_precision', ascending=False).iloc[0]
            st.altair_chart(
                render_confusion_matrix_chart(
                    int(row_m['tn']), int(row_m['fp']), int(row_m['fn']), int(row_m['tp']),
                    title=f"{row_m['model']} ({chosen_group}, {chosen_rule} > {row_m['threshold']:.4f})",
                ),
                width='stretch',
            )

    st.subheader('Geographic Generalization Across Seen & Unseen Roles (XGBoost History Champion)')
    role_rows = dev_m[
        (dev_m['model'] == 'xgb_history_state')
        & (dev_m['rule'] == 'incumbent')
        & (dev_m['group'].isin(['all', 'original', 'other_seen', 'seen_state', 'unseen_county', 'unseen_state']))
    ].copy()
    if not role_rows.empty:
        bar_gen = (
            alt.Chart(role_rows)
            .mark_bar()
            .encode(
                x=alt.X('group:N', title='Evaluation Role'),
                y=alt.Y('average_precision:Q', title='Average Precision'),
                color=alt.value(TEAL_PRIMARY),
                tooltip=['group:N', alt.Tooltip('rows:Q', format=','), alt.Tooltip('prevalence:Q', format='.2%'), alt.Tooltip('average_precision:Q', format='.4f'), alt.Tooltip('roc_auc:Q', format='.4f'), alt.Tooltip('precision:Q', format='.3f'), alt.Tooltip('recall:Q', format='.3f')],
            )
            .properties(height=270)
        )
        st.altair_chart(bar_gen, width='stretch')

    st.subheader('All Documented 20-County Threshold Policies (`metrics_2021.csv`)')
    m21 = exp['metrics_2021']
    m21_slice = m21[m21['group'] == chosen_group] if chosen_group in set(m21['group'].unique()) else m21[m21['group'] == 'all']
    if not m21_slice.empty:
        st.dataframe(
            m21_slice[['variant', 'group', 'rule', 'threshold', 'average_precision', 'roc_auc', 'precision', 'recall', 'f1', 'f2', 'accuracy', 'false_alarms_per_1000']].sort_values(['variant', 'threshold'], ascending=[True, False]),
            hide_index=True,
            width='stretch',
        )

    st.subheader('RF Geography Feature Encodings on 20-County Pilot (`score > 0.50`)')
    pilot_2021_all = pilot_m[(pilot_m['period'] == '2021') & (pilot_m['group'].isin(['all', 'seen', 'unseen_county', 'unseen_state']))].copy()
    if not pilot_2021_all.empty:
        st.dataframe(
            pilot_2021_all[['variant', 'group', 'rows', 'prevalence', 'average_precision', 'roc_auc', 'precision', 'recall', 'unknown_states', 'unknown_fips']],
            hide_index=True,
            width='stretch',
        )


def _render_ablation_and_bootstrap_tab() -> None:
    exp = cached_experimental_results()
    abl = cached_ablation_evidence()

    col1, col2 = st.columns(2, gap='large')
    with col1:
        st.subheader('Official 3-County Feature Ablation (Random Forest)')
        off_abl = abl['official_rf_ablation']
        st.dataframe(off_abl, hide_index=True, width='stretch')
        st.caption('Adding 60m lags, rolling mean/variance, missingness flags, and UTC calendar predictors improved 2021 AP from 0.3746 to 0.5237.')

        st.subheader('3-County Geography Encoding Test')
        g3 = exp['geography_3county_ablation']
        g3_2021 = g3[(g3['period'] == '2021') & (g3['county_fips'] == 'all')]
        st.dataframe(
            g3_2021[['variant', 'rows', 'average_precision', 'roc_auc', 'precision', 'recall', 'delta_average_precision']],
            hide_index=True,
            width='stretch',
        )

    with col2:
        st.subheader('20-County Paired Block Bootstrap CIs (Champion minus No-Hour Ablation)')
        ci = exp['paired_bootstrap_ci']
        if not ci.empty:
            st.dataframe(
                ci.style.format({'ci_low': '{:+.5f}', 'ci_high': '{:+.5f}'}),
                hide_index=True,
                width='stretch',
            )
            ci_ap = ci[ci['metric'].isin(['average_precision', 'precision_at_60_recall', 'actual_recall'])]
            err_chart = (
                alt.Chart(ci_ap)
                .mark_errorbar(color=TEAL_PRIMARY, thickness=3)
                .encode(
                    x=alt.X('metric:N', title='Metric'),
                    y=alt.Y('ci_low:Q', title='95% Paired Bootstrap Interval'),
                    y2='ci_high:Q',
                    xOffset='block_days:N',
                    color=alt.Color('block_days:O', title='Block Size (Days)', scale=alt.Scale(range=[TEAL_PRIMARY, TEAL_ACCENT])),
                    tooltip=['metric:N', 'block_days:O', alt.Tooltip('ci_low:Q', format='+.5f'), alt.Tooltip('ci_high:Q', format='+.5f')],
                )
                .properties(height=270)
            )
            st.altair_chart(err_chart, width='stretch')

    st.subheader('Matched-Recall Comparison (20-County Development)')
    mr = exp['matched_recall_20county']
    mr_all = mr[mr['group'] == 'all'] if 'group' in mr.columns else mr
    st.dataframe(mr_all.head(15), hide_index=True, width='stretch')


def render() -> None:
    render_page_header(
        'Model Laboratory & Experiment Benchmarks',
        'Inspect configurations, PR curves, confusion matrices, threshold optimization, and ablations within separated cohorts.',
    )
    tab_off, tab_exp, tab_abl = st.tabs(
        [
            'Official 3-County Coursework (LR, DT, RF)',
            'Expanded 20-County Research (RF & XGBoost)',
            'Geography & Feature Ablations',
        ]
    )
    with tab_off:
        _render_official_coursework_tab()
    with tab_exp:
        _render_expanded_research_tab()
    with tab_abl:
        _render_ablation_and_bootstrap_tab()


render()
