"""Page 4: Historical Prediction Replay — Verified past-only inference & gated outcome reveal."""

from __future__ import annotations

from datetime import date, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from app.app_state import (
    ROOT,
    cached_county_dates,
    cached_date_timestamps,
    cached_model_registry,
    cached_replay_counties,
    cached_verified_model,
    get_threshold_rules,
)
from app.ui_theme import (
    AMBER_WARN,
    RED_ALERT,
    SLATE_MUTED,
    TEAL_PRIMARY,
    render_notice,
    render_page_header,
)
from gridrescue.historical_replay import (
    CohortMismatchError,
    HoldoutBoundaryError,
    UnavailableAnchorError,
    reveal_historical_outcome,
    score_historical_anchor,
)
from gridrescue.model_registry import is_county_compatible


def _role_badge(role: str) -> str:
    labels = {
        'original': 'Original 3-county coursework & 20-county train',
        'other_seen': 'Seen in 12-county training',
        'unseen_county': 'Unseen county (seen state)',
        'unseen_state': 'Unseen state (New York out-of-state)',
    }
    return labels.get(role, role)


def render() -> None:
    render_page_header(
        'Historical Prediction Replay (2018-2021 Archive Only)',
        'Generate past-only escalation scores using verified model binaries and reveal subsequent 3-hour outcomes.',
    )

    render_notice(
        '<strong>Historical Replay — Not Live Utility Forecasting:</strong> Features at anchor timestamp <em>t</em> are built '
        'exclusively from clean Silver observations at or before <em>t</em>. Returned scores reflect uncalibrated model ranking/decision outputs, '
        'never guaranteed physical failure probabilities. All 2022 data remains strictly sealed.',
        warn=True,
    )

    counties_df = cached_replay_counties()
    registry = cached_model_registry()

    presets = {
        'Custom Selection': None,
        'Harris, TX (48201) — Feb 2021 Freeze (2021-02-16 14:00 UTC)': ('Texas', '48201', date(2021, 2, 16), '2021-02-16 14:00 UTC'),
        'Los Angeles, CA (06037) — Jan 2021 Surge (2021-01-20 01:00 UTC)': ('California', '06037', date(2021, 1, 20), '2021-01-20 01:00 UTC'),
        'Miami-Dade, FL (12086) — Sep 2021 Surge (2021-09-01 19:30 UTC)': ('Florida', '12086', date(2021, 9, 1), '2021-09-01 19:30 UTC'),
        'Kings, NY (36047, Unseen State) — Jun 2021 Surge (2021-06-30 07:45 UTC)': ('New York', '36047', date(2021, 6, 30), '2021-06-30 07:45 UTC'),
    }
    preset_choice = st.selectbox('Verified 2021 Case Study Presets (or keep Custom Selection)', list(presets.keys()), key='replay_preset')
    preset_val = presets[preset_choice]
    if preset_val is not None and st.session_state.get('_last_applied_preset') != preset_choice:
        p_state, p_fips, p_date, p_ts = preset_val
        p_row = counties_df[counties_df['fips_code'] == p_fips].iloc[0]
        st.session_state['replay_state'] = p_state
        st.session_state['replay_county'] = p_row['county_label']
        st.session_state['replay_year'] = p_date.year
        st.session_state['replay_date'] = p_date
        st.session_state['replay_ts'] = p_ts
        st.session_state['_last_applied_preset'] = preset_choice
    elif preset_val is None:
        st.session_state['_last_applied_preset'] = None

    # Step 1: Select county and historical anchor timestamp
    ctrl_l, ctrl_m, ctrl_r = st.columns([1.05, 1.15, 1.3], gap='medium')
    with ctrl_l:
        states = sorted(counties_df['state'].unique().tolist())
        if st.session_state.get('replay_state') not in states:
            st.session_state['replay_state'] = states[0]
        sel_state = st.selectbox('1. State', states, key='replay_state')
        state_counties = counties_df[counties_df['state'] == sel_state]
        county_labels = state_counties['county_label'].tolist()
        if st.session_state.get('replay_county') not in county_labels:
            st.session_state['replay_county'] = county_labels[0]
        sel_county_label = st.selectbox('2. County', county_labels, key='replay_county')
        county_row = state_counties[state_counties['county_label'] == sel_county_label].iloc[0]
        fips_code = str(county_row['fips_code'])
        st.caption(f"Cohort role: **{_role_badge(str(county_row['role']))}**")

    with ctrl_m:
        years = [2021, 2020, 2019, 2018]
        if st.session_state.get('replay_year') not in years:
            st.session_state['replay_year'] = 2021
        sel_year = st.selectbox(
            '3. Archive Year (2021 = Out-of-Sample Val)',
            years,
            key='replay_year',
        )
        avail_dates = cached_county_dates(fips_code, year=int(sel_year))
        if not avail_dates:
            st.warning(f'No clean Silver records available for {sel_county_label} in {sel_year}.')
            return

        avail_date_objs = [d.date() for d in avail_dates]
        default_date = date(sel_year, 7, 15) if date(sel_year, 7, 15) in avail_date_objs else avail_date_objs[len(avail_date_objs) // 2]
        prev_d = st.session_state.get('replay_date')
        if not isinstance(prev_d, date) or prev_d.year != sel_year:
            st.session_state['replay_date'] = default_date
        picked_date = st.date_input(
            '4. UTC Observation Date',
            min_value=date(sel_year, 1, 1),
            max_value=date(sel_year, 12, 31),
            key='replay_date',
        )
        timestamps = cached_date_timestamps(fips_code, picked_date.isoformat())
        if not timestamps:
            st.warning(
                f'No clean 15-minute Silver observations recorded for {county_row["county"]} on {picked_date.isoformat()} UTC. '
                'Missing EAGLE-I timestamps indicate unreported intervals, not confirmed zero outages.'
            )
            return

        ts_labels = [ts.strftime('%Y-%m-%d %H:%M UTC') for ts in timestamps]
        default_ts_idx = min(len(ts_labels) // 2, len(ts_labels) - 1)
        if st.session_state.get('replay_ts') not in ts_labels:
            st.session_state['replay_ts'] = ts_labels[default_ts_idx]
        sel_ts_label = st.selectbox('5. Verified Anchor Time (UTC)', ts_labels, key='replay_ts')
        anchor_ts = timestamps[ts_labels.index(sel_ts_label)]

    with ctrl_r:
        compatible_specs = [
            spec for spec in registry.values()
            if spec.verified_sha256 and is_county_compatible(spec, fips_code)
        ]
        # Order experimental champion first, then experimental models, then official 3-county models
        priority_order = [
            'xgb_history_state',
            'xgb_original_state',
            'rf_history_state',
            'rf_history_both',
            'pilot_state',
            'pilot_numeric',
            'pilot_fips',
            'pilot_both',
            'xgb_history_without_hour_state',
            'random_forest_cv_selected',
            'decision_tree_cv_selected',
            'logistic_regression_default',
            'random_forest_default',
            'decision_tree_default',
            'frozen_development_pipeline',
        ]
        compatible_specs.sort(key=lambda s: priority_order.index(s.model_id) if s.model_id in priority_order else 999)
        model_options = {f"{s.display_name} [{s.feature_count_numeric}f]": s.model_id for s in compatible_specs}
        model_labels = list(model_options.keys())
        if st.session_state.get('replay_model') not in model_labels:
            st.session_state['replay_model'] = model_labels[0]

        sel_model_label = st.selectbox('6. Verified Compatible Model', model_labels, key='replay_model')
        model_id = model_options[sel_model_label]
        spec = registry[model_id]

        if not bool(county_row['official_3county_member']):
            st.caption(
                'Official 3-county models (LogReg / DT / RF) are restricted to Los Angeles, Miami-Dade, and Harris '
                'to avoid invalid out-of-cohort scoring.'
            )

        rules = get_threshold_rules(spec)
        default_rule = spec.default_threshold_rule if spec.default_threshold_rule in rules else rules[0]
        if st.session_state.get('replay_rule') not in rules:
            st.session_state['replay_rule'] = default_rule
        sel_rule = st.selectbox('7. Decision Threshold Policy', rules, key='replay_rule')

    # Execute verified past-only feature build & inference
    try:
        pipeline, verified_spec = cached_verified_model(model_id)
        result = score_historical_anchor(
            ROOT,
            model_id=model_id,
            fips_code=fips_code,
            anchor_ts=anchor_ts,
            threshold_rule=sel_rule,
            loaded_model=(pipeline, verified_spec),
        )
    except (HoldoutBoundaryError, UnavailableAnchorError, CohortMismatchError) as exc:
        st.error(str(exc))
        return

    provenance = result['provenance']
    if provenance['is_in_sample']:
        st.warning(f"**{provenance['badge']}:** {provenance['detail']}")

    st.session_state['last_replay_result'] = {
        'model_id': model_id,
        'fips_code': fips_code,
        'anchor_iso': anchor_ts.isoformat(),
        'threshold_rule': sel_rule,
        'county_label': sel_county_label,
        'score': result['score'],
        'threshold': result['threshold'],
        'decision': result['decision'],
        'feature_row': result['feature_row'],
        'provenance': provenance,
    }

    st.divider()
    decision_flag = int(result['decision'])
    score_val = float(result['score'])
    cutoff_val = float(result['threshold'])
    curr_out = float(result['features']['customers_out_t'])
    esc_target = float(result['escalation_threshold_customers'])

    if decision_flag == 1:
        st.markdown(
            f'<div class="gr-status-positive"><strong>Decision Flag: ESCALATION FLAGGED (1)</strong> &mdash; '
            f'Uncalibrated model score <strong>{score_val:.4f}</strong> exceeds cutoff <code>{cutoff_val:.4f}</code> ({result["threshold_label"]}).</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="gr-status-negative"><strong>Decision Flag: BELOW ESCALATION CUTOFF (0)</strong> &mdash; '
            f'Uncalibrated model score <strong>{score_val:.4f}</strong> &le; cutoff <code>{cutoff_val:.4f}</code> ({result["threshold_label"]}).</div>',
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Uncalibrated Model Score', f'{score_val:.4f}', f'Cutoff {cutoff_val:.4f}', delta_color='off')
    m2.metric('Current Reported Outages (t)', f'{int(round(curr_out)):,}', f'3h target >= {int(round(esc_target)):,}', delta_color='off')
    m3.metric(
        'Past 60m Observed Slots',
        f"{int(result['features']['history_slots_60m'])} / 5",
        f"1h change: {result['features']['delta_60m']:+.0f}" if pd.notna(result['features']['delta_60m']) else 'lag_60m missing',
        delta_color='off',
    )
    m4.metric('Checksum Status', 'SHA Verified', provenance['badge'], delta_color='off')

    # Reveal outcome state toggle
    reveal_key = f'reveal_outcome_{fips_code}_{anchor_ts.isoformat()}'
    act_col1, act_col2 = st.columns([1.2, 2.8])
    if act_col1.button('Reveal True Historical Outcome (+3h)', key=f'btn_{reveal_key}', type='primary'):
        st.session_state[reveal_key] = True

    act_col2.caption(
        f"Prediction Horizon: **{anchor_ts.strftime('%Y-%m-%d %H:%M UTC')}** to **{(anchor_ts + timedelta(hours=3)).strftime('%Y-%m-%d %H:%M UTC')}** "
        f"| Provenance: `{provenance['badge']}` | SHA-256: `{verified_spec.actual_sha256[:12]}...`"
    )

    if st.session_state.get(reveal_key, False):
        outcome = reveal_historical_outcome(ROOT, fips_code, anchor_ts)
        status = outcome['status']
        st.subheader('Revealed Historical Horizon (+15m to +180m)')
        if status == 'complete':
            actual_y = int(outcome['actual_y'])
            fut_max = float(outcome['future_max'])
            if actual_y == 1:
                st.error(
                    f"**Verified True Outcome: ESCALATED (1)** &mdash; Peak reported outages reached **{int(round(fut_max)):,}** "
                    f"(&ge; threshold {int(round(esc_target)):,}) across all {outcome['future_slots']}/12 future 15-minute slots."
                )
            else:
                st.success(
                    f"**Verified True Outcome: DID NOT ESCALATE (0)** &mdash; Peak reported outages reached **{int(round(fut_max)):,}** "
                    f"(&lt; threshold {int(round(esc_target)):,}) across all {outcome['future_slots']}/12 future 15-minute slots."
                )
        elif status == 'incomplete_horizon':
            st.warning(
                f"**Verified Outcome: UNKNOWN / INCOMPLETE FUTURE HORIZON** &mdash; Only **{outcome['future_slots']} of 12** future 15-minute slots "
                'were observed in clean EAGLE-I records. Missing intervals cannot be treated as zero outages.'
            )
        else:
            st.warning('**Verified Outcome: PURGED AT 2022 HOLDOUT BOUNDARY** &mdash; Future 3-hour window crosses sealed 2022-01-01 UTC cutoff.')

        timeline = outcome['timeline']
        if not timeline.empty:
            thresh_line_df = pd.DataFrame({'threshold': [esc_target]})
            anchor_rule_df = pd.DataFrame({'anchor': [anchor_ts]})
            series_chart = (
                alt.Chart(timeline)
                .mark_line(point=True, strokeWidth=2.3)
                .encode(
                    x=alt.X('timestamp:T', title='UTC Timestamp'),
                    y=alt.Y('customers_out:Q', title='Reported Customers Out'),
                    color=alt.Color(
                        'window_side:N',
                        title='Window',
                        scale=alt.Scale(
                            domain=['Past context [-3h, 0]', 'Future outcome (0, +3h]', 'Future horizon (purged at 2022 boundary)'],
                            range=[TEAL_PRIMARY, RED_ALERT, AMBER_WARN],
                        ),
                    ),
                    tooltip=[alt.Tooltip('timestamp:T', format='%Y-%m-%d %H:%M UTC'), alt.Tooltip('customers_out:Q', format=','), 'window_side:N'],
                )
            )
            esc_rule = alt.Chart(thresh_line_df).mark_rule(strokeDash=[5, 4], color=AMBER_WARN, strokeWidth=1.8).encode(y='threshold:Q')
            anch_rule = alt.Chart(anchor_rule_df).mark_rule(strokeDash=[2, 2], color=SLATE_MUTED, strokeWidth=1.5).encode(x='anchor:T')
            st.altair_chart((series_chart + esc_rule + anch_rule).properties(height=300), width='stretch')
            st.caption(f'Dashed horizontal amber line marks the +3h escalation threshold ({int(round(esc_target)):,} customers); vertical dotted line marks prediction anchor t.')

    with st.expander('Inspect Exact Past-Only Input Features at Timestamp t', expanded=True):
        feats = result['features']
        rows = []
        for col in verified_spec.input_columns:
            val = feats.get(col)
            rows.append(
                {
                    'Feature': col,
                    'Value': 'Missing (NaN)' if (isinstance(val, float) and pd.isna(val)) else (f'{val:,.3f}' if isinstance(val, float) else str(val)),
                    'Scope': 'Extended (180m)' if col in ('lag_120m', 'lag_180m', 'delta_180m', 'rolling_max_180m', 'reporting_coverage_180m', 'trend_30m', 'relative_growth_180m') or col.startswith(('lag_120m', 'lag_180m', 'trend_30m', 'relative_growth')) else ('Geography' if col in ('state', 'fips_code') else 'Official 13-feature'),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        st.caption('Go to **Explainable AI & Research** in the left navigation to inspect full local feature attributions for this replayed instance.')


render()
