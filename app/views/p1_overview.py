"""Page 1: Project Overview — Problem framing, data provenance, methodology, and findings."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.app_state import cached_overview_summary
from app.ui_theme import render_notice, render_page_header


def render() -> None:
    render_page_header(
        'GridRescue: Power-Outage Escalation Research Platform',
        '3-hour county escalation forecasting built on 96.2M historical EAGLE-I utility records (2018-2021 development archive).',
    )

    stats = cached_overview_summary()

    render_notice(
        '<strong>Scientific Scope Notice:</strong> GridRescue is an offline retrospective ML &amp; Big Data study evaluating whether <em>reported</em> county-level customers without power will escalate within the next 3 hours. All results shown here reflect 2018-2021 development and validation populations. The 2022 holdout split remains strictly sealed, and this app does not provide a live utility warning service.',
        warn=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Raw 2018-2021 EAGLE-I rows', f"{stats['raw_records_2018_2021']:,}", help='Parsed across 4 annual DOE/ORNL CSV files using Apache Spark.')
    c2.metric('Official 3-county val (2021)', f"{stats['official_winner_ap']:.4f} AP", f"ROC-AUC {stats['official_winner_roc_auc']:.4f}", delta_color='off')
    c3.metric('20-county val cohort (2021)', f"{stats['expanded_val_rows']:,} rows", f"Prevalence {stats['expanded_val_prevalence']:.2%}", delta_color='off')
    c4.metric('Experimental XGBoost (2021)', f"{stats['champ_ap']:.4f} AP", f"ROC-AUC {stats['champ_roc_auc']:.4f}", delta_color='off')

    left, right = st.columns([1.25, 1.0], gap='large')
    with left:
        st.subheader('What GridRescue Predicts')
        st.markdown(
            """
At every valid 15-minute UTC observation $t$ in county $c$, letting $C_t$ denote **reported customers out** at time $t$, the model estimates whether peak outages over the next 3 hours $(t, t + 3\\text{h}]$ (all 12 future 15-minute slots required observed) will reach:

$$
\\max_{\\tau \\in (t,\\, t + 3\\text{h}]} C_\\tau \\;\\ge\\; C_t + \\max(200,\\; 0.5\\,C_t)
$$

This dual threshold rejects minor feeder noise (floor of $+200$ customers) while requiring substantial relative escalation ($+50\\%$) during ongoing events.
"""
        )

        st.subheader('End-to-End Big Data & ML Pipeline')
        st.markdown(
            """
            <div style="display:grid; grid-template-columns:repeat(4, minmax(120px, 1fr)); gap:10px; margin:0.4rem 0 1rem 0;">
              <div class="gr-stat-box">
                <div class="gr-stat-label">1. Bronze Scan</div>
                <div class="gr-stat-val">96.2M</div>
                <div class="gr-stat-note">4 CSVs (2018-2021), schema validation &amp; quarantine</div>
              </div>
              <div class="gr-stat-box">
                <div class="gr-stat-label">2. Silver Clean</div>
                <div class="gr-stat-val">15-min UTC</div>
                <div class="gr-stat-note">Exact duplicates deduplicated, missing != 0 preserved</div>
              </div>
              <div class="gr-stat-box">
                <div class="gr-stat-label">3. Gold Past-Only</div>
                <div class="gr-stat-val">13 / 24 feat</div>
                <div class="gr-stat-note">Strictly &le; t lags, Spark var_pop, OHE geography</div>
              </div>
              <div class="gr-stat-box">
                <div class="gr-stat-label">4. Chronological ML</div>
                <div class="gr-stat-val">4h Purge</div>
                <div class="gr-stat-note">Expanding CV 2018-2020, validated on 2021</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.subheader('Strict Cohort Separation')
        st.markdown(
            'Official coursework models and expanded multi-county research were evaluated on different populations and label distributions. **Never rank metrics across these two cohorts directly.**'
        )
        cohort_df = pd.DataFrame(
            [
                {
                    'Cohort': 'Official 3-County Coursework',
                    'Counties': '3 (LA, Miami-Dade, Harris)',
                    'Features': '13 numeric (past-only 60m)',
                    '2021 Eval Rows': f"{stats['official_val_rows']:,}",
                    'Models': 'LogReg, Decision Tree, Random Forest',
                    'Top 2021 AP': f"{stats['official_winner_ap']:.4f} (RF CV)",
                },
                {
                    'Cohort': 'Expanded 20-County Research',
                    'Counties': '20 (12 train, 4 unseen counties, 4 NY unseen state)',
                    'Features': '13 or 24 history + state / FIPS',
                    '2021 Eval Rows': f"{stats['expanded_val_rows']:,}",
                    'Models': 'Random Forest, XGBoost (depth 4/6)',
                    'Top 2021 AP': f"{stats['champ_ap']:.4f} (XGB Hist+State)",
                },
            ]
        )
        st.dataframe(cohort_df, hide_index=True, width='stretch')

    st.divider()
    col_a, col_b = st.columns(2, gap='large')
    with col_a:
        st.subheader('Key Verified Findings')
        st.markdown(
            f"""
- **Regularization prevents tree overfitting:** Constraining Random Forest (`max_depth=12`, `min_samples_leaf=10`) lifted Official 3-county 2021 validation AP from **{0.4799:.4f}** (default) to **{stats['official_winner_ap']:.4f}** (ROC-AUC **{stats['official_winner_roc_auc']:.4f}**).
- **Geography + extended history improved 20-county generalization:** Adding `state` encoding and 3-hour extended history features raised 20-county 2021 validation AP from **0.3240** (RF numeric) to **{stats['champ_ap']:.4f}** (XGBoost depth-6, ROC-AUC **{stats['champ_roc_auc']:.4f}**).
- **Threshold calibration matters operationally:** At the OOF-frozen incumbent cutoff (`score > {stats['champ_threshold']:.4f}`), XGBoost moves from near-zero recall at `0.50` to **{stats['champ_recall']:.2%}** recall at **{stats['champ_precision']:.2%}** precision (**{stats['champ_accuracy']:.2%}** accuracy on 582,532 rows).
- **Diurnal reporting is the dominant signal:** Ablating `hour_utc` drops 20-county AP by **0.0731** (`0.4112` &rarr; `0.3381`), confirmed by paired 7-day and 14-day block bootstraps.
"""
        )
    with col_b:
        st.subheader('Critical Scientific Limitations')
        st.markdown(
            """
- **Missing records are not zero outages:** Absent 15-minute EAGLE-I timestamps represent reporting telemetry gaps or unreported intervals, never guaranteed zero customers out.
- **Reported vs. physical incidents:** Targets measure utility-reported aggregation spikes (often batched at UTC midnight/hour boundaries), not verified physical infrastructure failures.
- **Unseen-state prevalence shift:** Four New York counties exhibited lower baseline escalation prevalence (**8.09%**) than seen states, depressing precision under a single pooled probability cutoff.
- **Uncalibrated scores & missing exogenous drivers:** Raw tree scores are not calibrated real-world probabilities (e.g., for utility dispatch without weather/feeder context).
- **Holdout protection:** 2022 data remains completely sealed outside this application's runtime scope.
"""
        )

    st.caption(
        'Navigate via the left sidebar: inspect Spark-audited outage records in Big Data Explorer, compare algorithms within valid cohorts in Model Laboratory, run past-only counterfactuals in Historical Prediction Replay, or inspect TreeSHAP and audit diagnostics in Explainable AI & Research.'
    )


render()
