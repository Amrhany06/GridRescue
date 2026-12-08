"""Visual system for the GridRescue app: dark operations-room style, one accent, red/amber/green kept for risk only.

Colours (all text pairs pass WCAG AA 4.5:1 on the page background #0B1220):
  text #E8EEF7, muted #9AA8BD, accent #38BDF8, alert #F87171, watch #FBBF24, calm #4ADE80.
"""
from __future__ import annotations

import html

import altair as alt
import streamlit as st

BG, CARD, CARD_2, BORDER = '#0B1220', '#131C30', '#18233B', '#25324A'
TEXT, MUTED, FAINT = '#E8EEF7', '#9AA8BD', '#64748B'
ACCENT, ACCENT_SOFT = '#38BDF8', 'rgba(56,189,248,0.12)'
ALERT, WATCH, CALM, VIOLET = '#F87171', '#FBBF24', '#4ADE80', '#A78BFA'
SERIES = [ACCENT, '#F59E0B', VIOLET, '#34D399', '#F472B6', '#94A3B8']

TONES = {'info': ACCENT, 'good': CALM, 'warn': WATCH, 'bad': ALERT, 'muted': FAINT}

CSS = f"""
<style>
:root {{ --gr-accent:{ACCENT}; --gr-card:{CARD}; --gr-border:{BORDER}; --gr-muted:{MUTED}; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 4rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
[data-testid="stMetricValue"], .gr-num {{ font-family: 'Fira Code', ui-monospace, monospace;
    font-variant-numeric: tabular-nums; }}
[data-testid="stHeader"] {{ background: rgba(11,18,32,0.85); backdrop-filter: blur(8px); }}
a, button, [role="tab"], [data-baseweb="select"] {{ cursor: pointer; }}
:focus-visible {{ outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}

/* hero */
.gr-hero {{ position: relative; padding: 2.2rem 2.2rem 2rem; border: 1px solid {BORDER}; border-radius: 18px;
    background: radial-gradient(1200px 300px at 10% -20%, rgba(56,189,248,0.18), transparent 60%),
                linear-gradient(180deg, {CARD_2}, {CARD}); margin-bottom: 1.6rem; overflow: hidden; }}
.gr-eyebrow {{ display: inline-flex; gap: .5rem; align-items: center; font-size: .78rem; font-weight: 600;
    letter-spacing: .08em; text-transform: uppercase; color: {ACCENT}; margin-bottom: .7rem; }}
.gr-dot {{ width: 8px; height: 8px; border-radius: 50%; background: {ACCENT}; box-shadow: 0 0 10px {ACCENT}; }}
.gr-hero h1 {{ font-size: 2.15rem; line-height: 1.15; margin: 0 0 .6rem; padding: 0; color: {TEXT}; }}
.gr-hero p {{ font-size: 1.05rem; line-height: 1.6; color: {MUTED}; max-width: 760px; margin: 0; }}

/* page header (inner pages) */
.gr-head {{ margin: 0 0 1.4rem; }}
.gr-head h1 {{ font-size: 1.85rem; margin: 0 0 .35rem; padding: 0; }}
.gr-head p {{ color: {MUTED}; font-size: 1.02rem; line-height: 1.55; margin: 0; max-width: 820px; }}

/* section */
.gr-section {{ margin: 2.2rem 0 .9rem; }}
.gr-section h2 {{ font-size: 1.3rem; margin: 0 0 .3rem; padding: 0; }}
.gr-section p {{ color: {MUTED}; margin: 0; line-height: 1.55; max-width: 860px; }}

/* KPI tiles */
.gr-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: .4rem 0 .4rem; }}
.gr-kpi {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 1rem 1.1rem 1.05rem;
    border-top: 3px solid var(--tone); }}
.gr-kpi-label {{ font-size: .82rem; color: {MUTED}; font-weight: 500; margin-bottom: .35rem; }}
.gr-kpi-value {{ font-family: 'Fira Code', ui-monospace, monospace; font-size: 1.75rem; font-weight: 600;
    color: {TEXT}; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.gr-kpi-note {{ font-size: .84rem; color: {MUTED}; margin-top: .45rem; line-height: 1.45; }}

/* cards and callouts */
.gr-card {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%; }}
.gr-card h3 {{ font-size: 1.02rem; margin: 0 0 .4rem; padding: 0; color: {TEXT}; }}
.gr-card p, .gr-card li {{ color: {MUTED}; font-size: .94rem; line-height: 1.55; margin: 0; }}
.gr-card ul {{ margin: .2rem 0 0 1.1rem; padding: 0; }}
.gr-callout {{ border: 1px solid {BORDER}; border-left: 4px solid var(--tone); background: {CARD};
    border-radius: 12px; padding: .85rem 1.05rem; margin: .7rem 0 1rem; color: {TEXT}; line-height: 1.55; font-size: .96rem; }}
.gr-callout b {{ color: var(--tone); }}

/* steps */
.gr-steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: .5rem 0; }}
.gr-step {{ background: {CARD}; border: 1px solid {BORDER}; border-radius: 14px; padding: 1rem 1.05rem; }}
.gr-step-n {{ font-family: 'Fira Code', monospace; font-size: .8rem; color: {ACCENT}; font-weight: 600; }}
.gr-step-t {{ font-weight: 600; color: {TEXT}; margin: .25rem 0 .3rem; }}
.gr-step-d {{ color: {MUTED}; font-size: .9rem; line-height: 1.5; }}

/* risk panel */
.gr-risk {{ border-radius: 16px; padding: 1.3rem 1.4rem; border: 1px solid {BORDER}; background: {CARD};
    border-top: 4px solid var(--tone); }}
.gr-risk-label {{ color: {MUTED}; font-size: .88rem; }}
.gr-risk-value {{ font-family: 'Fira Code', monospace; font-size: 3rem; font-weight: 600; color: var(--tone); line-height: 1.05; }}
.gr-badge {{ display: inline-block; padding: .22rem .7rem; border-radius: 999px; font-size: .82rem; font-weight: 600;
    background: color-mix(in srgb, var(--tone) 16%, transparent); color: var(--tone); border: 1px solid var(--tone); }}
.gr-meter {{ position: relative; height: 10px; border-radius: 999px; margin: .9rem 0 .35rem;
    background: linear-gradient(90deg, {CALM} 0%, {WATCH} 40%, {ALERT} 100%); }}
.gr-meter-pin {{ position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px; background: {TEXT};
    box-shadow: 0 0 0 2px {BG}; }}
.gr-meter-scale {{ position: relative; height: 1.1rem; color: {MUTED}; font-size: .75rem; }}
.gr-meter-scale span {{ position: absolute; transform: translateX(-50%); white-space: nowrap; }}
.gr-meter-scale span:first-child {{ transform: none; }}
.gr-meter-scale span:last-child {{ transform: translateX(-100%); }}

/* reasons list */
.gr-reason {{ display: grid; grid-template-columns: 1fr 140px 64px; gap: 10px; align-items: center;
    padding: .55rem 0; border-bottom: 1px solid {BORDER}; }}
.gr-reason:last-child {{ border-bottom: none; }}
.gr-reason-t {{ color: {TEXT}; font-size: .93rem; line-height: 1.35; }}
.gr-reason-v {{ color: {MUTED}; font-size: .8rem; }}
.gr-bar {{ height: 8px; border-radius: 4px; background: {BORDER}; position: relative; }}
.gr-bar > span {{ position: absolute; top: 0; bottom: 0; border-radius: 4px; }}
.gr-pts {{ font-family: 'Fira Code', monospace; font-size: .86rem; text-align: right; }}

/* tile map */
.gr-tiles {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 4px; max-width: 720px; }}
.gr-tile {{ aspect-ratio: 1; border-radius: 6px; display: flex; flex-direction: column; align-items: center;
    justify-content: center; font-size: .72rem; font-weight: 600; color: #0B1220; }}
.gr-tile small {{ font-weight: 500; font-size: .62rem; opacity: .85; }}
.gr-legend {{ display: flex; gap: 14px; flex-wrap: wrap; color: {MUTED}; font-size: .8rem; margin-top: .6rem; }}
.gr-legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }}

/* tabs */
[data-baseweb="tab-list"] {{ gap: 6px; }}
button[role="tab"] {{ padding: .4rem .9rem !important; }}
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)
    alt.theme.register('gridrescue', enable=True)(_altair_theme)


def _altair_theme():
    font = 'Fira Sans, sans-serif'
    return {'config': {
        'background': 'transparent', 'font': font,
        'view': {'stroke': 'transparent'},
        'axis': {'labelColor': MUTED, 'titleColor': MUTED, 'gridColor': '#1E2A40', 'domainColor': BORDER,
                 'tickColor': BORDER, 'labelFont': font, 'titleFont': font, 'labelFontSize': 12,
                 'titleFontSize': 12, 'titleFontWeight': 500},
        'legend': {'labelColor': MUTED, 'titleColor': MUTED, 'labelFont': font, 'titleFont': font,
                   'labelFontSize': 12, 'orient': 'bottom'},
        'title': {'color': TEXT, 'font': font, 'fontSize': 14, 'fontWeight': 600, 'anchor': 'start'},
        'range': {'category': SERIES},
        'text': {'color': TEXT, 'font': font},
    }}


def esc(text):
    return html.escape(str(text))


def hero(eyebrow, title, text):
    st.markdown(f'<div class="gr-hero"><div class="gr-eyebrow"><span class="gr-dot"></span>{esc(eyebrow)}</div>'
                f'<h1>{esc(title)}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def page_header(title, text):
    st.markdown(f'<div class="gr-head"><h1>{esc(title)}</h1><p>{text}</p></div>', unsafe_allow_html=True)


def section(title, text=''):
    body = f'<p>{text}</p>' if text else ''
    st.markdown(f'<div class="gr-section"><h2>{esc(title)}</h2>{body}</div>', unsafe_allow_html=True)


def kpis(items):
    """items: (label, value, note, tone) tuples; tone in TONES."""
    tiles = ''.join(
        f'<div class="gr-kpi" style="--tone:{TONES.get(tone, ACCENT)}"><div class="gr-kpi-label">{esc(label)}</div>'
        f'<div class="gr-kpi-value">{esc(value)}</div><div class="gr-kpi-note">{note}</div></div>'
        for label, value, note, tone in items)
    st.markdown(f'<div class="gr-kpis">{tiles}</div>', unsafe_allow_html=True)


def callout(text, tone='info'):
    st.markdown(f'<div class="gr-callout" style="--tone:{TONES[tone]}">{text}</div>', unsafe_allow_html=True)


def card(title, body):
    st.markdown(f'<div class="gr-card"><h3>{esc(title)}</h3>{body}</div>', unsafe_allow_html=True)


def steps(items):
    """items: (title, text) tuples, numbered in order."""
    tiles = ''.join(f'<div class="gr-step"><div class="gr-step-n">STEP {i}</div><div class="gr-step-t">{esc(t)}</div>'
                    f'<div class="gr-step-d">{d}</div></div>' for i, (t, d) in enumerate(items, 1))
    st.markdown(f'<div class="gr-steps">{tiles}</div>', unsafe_allow_html=True)


def risk_tone(probability, alert):
    if alert:
        return ALERT
    return WATCH if probability >= 0.07 else CALM


def risk_panel(probability, alert, usual_rate):
    tone = risk_tone(probability, alert)
    badge = 'ALERT: likely to escalate' if alert else ('Watch' if probability >= 0.07 else 'Calm')
    ratio = probability / usual_rate if usual_rate else 0
    pin = min(max(probability, 0), 0.6) / 0.6 * 100
    st.markdown(
        f'<div class="gr-risk" style="--tone:{tone}">'
        f'<div class="gr-risk-label">Chance the outage grows sharply in the next 3 hours</div>'
        f'<div class="gr-risk-value">{probability:.0%}</div>'
        f'<span class="gr-badge" style="--tone:{tone}">{badge}</span>'
        f'<div class="gr-meter" role="img" aria-label="Risk {probability:.0%} on a 0 to 60 percent scale">'
        f'<div class="gr-meter-pin" style="left:calc({pin:.1f}% - 2px)"></div></div>'
        f'<div class="gr-meter-scale"><span style="left:0">0%</span>'
        f'<span style="left:{usual_rate / 0.6 * 100:.1f}%">usual {usual_rate:.0%}</span>'
        f'<span style="left:50%">30%</span><span style="left:100%">60%+</span></div>'
        f'<div class="gr-kpi-note" style="margin-top:.8rem">That is <b style="color:{TEXT}">{ratio:.1f}x</b> the usual rate '
        f'for a county with an outage ({usual_rate:.1%}).</div></div>', unsafe_allow_html=True)


def reasons(rows):
    """rows: dicts with label, value_text, points (signed, in probability points)."""
    biggest = max([abs(r['points']) for r in rows] + [1e-9])
    out = []
    for r in rows:
        width = abs(r['points']) / biggest * 50
        colour = ALERT if r['points'] > 0 else CALM
        side = f'left:50%;width:{width:.1f}%' if r['points'] > 0 else f'right:50%;width:{width:.1f}%'
        out.append(f'<div class="gr-reason"><div><div class="gr-reason-t">{esc(r["label"])}</div>'
                   f'<div class="gr-reason-v">{esc(r["value_text"])}</div></div>'
                   f'<div class="gr-bar" aria-hidden="true"><span style="{side};background:{colour}"></span></div>'
                   f'<div class="gr-pts" style="color:{colour}">{r["points"]:+.1f}</div></div>')
    st.markdown(f'<div class="gr-card">{"".join(out)}</div>', unsafe_allow_html=True)


def legend(items):
    st.markdown('<div class="gr-legend">' + ''.join(f'<span><i style="background:{c}"></i>{esc(t)}</span>'
                                                    for t, c in items) + '</div>', unsafe_allow_html=True)
