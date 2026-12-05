"""Shared visual theme, typography rules, and reusable UI components for GridRescue."""

from __future__ import annotations

from typing import Iterable

import altair as alt
import pandas as pd
import streamlit as st

TEAL_PRIMARY = '#17625B'
TEAL_ACCENT = '#2A8C82'
AMBER_WARN = '#B45309'
RED_ALERT = '#B91C1C'
SLATE_MUTED = '#64748B'
INK_DARK = '#0F1F1D'
BORDER_LIGHT = '#D8E0DE'
BG_SUBTLE = '#F4F7F6'

MODEL_COLOR_RANGE = [TEAL_PRIMARY, '#C2410C', '#1D4ED8', '#7C3AED', '#475569']


def inject_theme_css() -> None:
    """Apply restrained, high-contrast scientific UI styles aligned with .streamlit/config.toml."""
    st.markdown(
        f"""
        <style>
        .block-container {{
            padding-top: 3.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }}
        h1, h2, h3 {{
            color: {INK_DARK};
            letter-spacing: -0.015em;
        }}
        [data-testid="stMetricValue"] {{
            font-variant-numeric: tabular-nums;
            color: {INK_DARK};
            font-weight: 600;
        }}
        [data-testid="stMetricDelta"] {{
            font-variant-numeric: tabular-nums;
        }}
        [data-testid="stDataFrame"] {{
            font-variant-numeric: tabular-nums;
        }}
        .gr-page-header {{
            border-bottom: 1px solid {BORDER_LIGHT};
            padding-bottom: 0.75rem;
            margin-bottom: 1.15rem;
        }}
        .gr-page-title {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {INK_DARK};
            margin: 0 0 0.25rem 0;
            line-height: 1.2;
        }}
        .gr-page-sub {{
            font-size: 0.96rem;
            color: {SLATE_MUTED};
            margin: 0;
            line-height: 1.45;
        }}
        .gr-notice {{
            background: {BG_SUBTLE};
            border-left: 3px solid {TEAL_PRIMARY};
            border-radius: 4px;
            padding: 0.65rem 0.9rem;
            margin: 0.6rem 0 1.0rem 0;
            font-size: 0.9rem;
            color: {INK_DARK};
            line-height: 1.45;
        }}
        .gr-notice-warn {{
            background: #FFFBEB;
            border-left: 3px solid {AMBER_WARN};
            border-radius: 4px;
            padding: 0.65rem 0.9rem;
            margin: 0.6rem 0 1.0rem 0;
            font-size: 0.9rem;
            color: #451A03;
            line-height: 1.45;
        }}
        .gr-status-positive {{
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 4px solid {RED_ALERT};
            border-radius: 4px;
            padding: 0.85rem 1.0rem;
            color: #7F1D1D;
        }}
        .gr-status-negative {{
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-left: 4px solid {TEAL_PRIMARY};
            border-radius: 4px;
            padding: 0.85rem 1.0rem;
            color: #14532D;
        }}
        .gr-stat-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.75rem;
            margin: 0.6rem 0 1.1rem 0;
        }}
        .gr-stat-box {{
            background: #FFFFFF;
            border: 1px solid {BORDER_LIGHT};
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
        }}
        .gr-stat-label {{
            font-size: 0.78rem;
            color: {SLATE_MUTED};
            margin-bottom: 0.2rem;
        }}
        .gr-stat-val {{
            font-size: 1.2rem;
            font-weight: 700;
            color: {INK_DARK};
            font-variant-numeric: tabular-nums;
        }}
        .gr-stat-note {{
            font-size: 0.75rem;
            color: {SLATE_MUTED};
            margin-top: 0.15rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="gr-page-header">
            <div class="gr-page-title">{title}</div>
            <p class="gr-page-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice(text: str, warn: bool = False) -> None:
    cls = 'gr-notice-warn' if warn else 'gr-notice'
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def render_confusion_matrix_chart(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    title: str = 'Confusion Matrix',
) -> alt.Chart:
    """Render a high-contrast confusion matrix with counts and row shares."""
    total = max(tn + fp + fn + tp, 1)
    rows = [
        {'Actual': 'No Escalation (0)', 'Predicted': 'Not Flagged (0)', 'Count': int(tn), 'Share': tn / total, 'Outcome': 'True Negative'},
        {'Actual': 'No Escalation (0)', 'Predicted': 'Flagged (1)', 'Count': int(fp), 'Share': fp / total, 'Outcome': 'False Positive'},
        {'Actual': 'Escalation (1)', 'Predicted': 'Not Flagged (0)', 'Count': int(fn), 'Share': fn / total, 'Outcome': 'False Negative'},
        {'Actual': 'Escalation (1)', 'Predicted': 'Flagged (1)', 'Count': int(tp), 'Share': tp / total, 'Outcome': 'True Positive'},
    ]
    df = pd.DataFrame(rows)
    df['Label'] = df.apply(lambda r: f"{r['Count']:,} ({r['Share']:.1%})", axis=1)

    base = alt.Chart(df).encode(
        x=alt.X('Predicted:N', sort=['Not Flagged (0)', 'Flagged (1)'], axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Actual:N', sort=['No Escalation (0)', 'Escalation (1)']),
    )
    rect = base.mark_rect(stroke='#FFFFFF', strokeWidth=2).encode(
        color=alt.Color('Count:Q', scale=alt.Scale(scheme='tealblues'), legend=None),
        tooltip=['Outcome:N', alt.Tooltip('Count:Q', format=','), alt.Tooltip('Share:Q', format='.2%')],
    )
    text = base.mark_text(fontSize=13, fontWeight='bold').encode(
        text='Label:N',
        color=alt.condition(
            alt.datum.Count > (total * 0.35),
            alt.value('#FFFFFF'),
            alt.value(INK_DARK),
        ),
    )
    return (rect + text).properties(title=alt.TitleParams(title, fontSize=13), height=245)


def render_pr_curve_chart(
    pr_df: pd.DataFrame,
    prevalence_baseline: float,
    title: str = 'Precision-Recall Curve (Verified Saved Scores)',
    height: int = 330,
) -> alt.Chart:
    """Plot precision-recall curves with horizontal no-skill prevalence reference."""
    curve = (
        alt.Chart(pr_df)
        .mark_line(strokeWidth=2.2)
        .encode(
            x=alt.X('recall:Q', title='Recall', scale=alt.Scale(domain=[0.0, 1.0])),
            y=alt.Y('precision:Q', title='Precision', scale=alt.Scale(domain=[0.0, 1.0])),
            color=alt.Color('model:N', title='Model', scale=alt.Scale(range=MODEL_COLOR_RANGE)),
            tooltip=[
                alt.Tooltip('model:N', title='Model'),
                alt.Tooltip('recall:Q', title='Recall', format='.3f'),
                alt.Tooltip('precision:Q', title='Precision', format='.3f'),
            ],
        )
    )
    baseline_df = pd.DataFrame({'prevalence': [prevalence_baseline], 'label': [f'Prevalence ({prevalence_baseline:.1%})']})
    rule = (
        alt.Chart(baseline_df)
        .mark_rule(strokeDash=[5, 4], color=SLATE_MUTED, strokeWidth=1.5)
        .encode(y='prevalence:Q')
    )
    return (curve + rule).properties(title=title, height=height).interactive()
