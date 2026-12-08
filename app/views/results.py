"""How good is it? Scores in plain words, model comparison, where it works, calibration and honest limits."""
import altair as alt
import pandas as pd
import streamlit as st

from app import data, labels, theme
from app.tiles import tile_map

f = data.facts()
final = data.final_row()
usual = f['prevalence_2021']
cm = data.confusion(final)
test = data.test_2022()

theme.page_header('How good is it?',
                  'All numbers are from 2021, a full year the model never trained on (13.2 million outage moments '
                  'across the US). The one-time 2022 test is added when it finishes.')

tabs = st.tabs(['Scorecard', 'Against other models', 'Where it works', 'Can you trust the %?', 'Honest limits'])

# ---------------------------------------------------------------- scorecard
with tabs[0]:
    accuracy = (cm['tp'] + cm['tn']) / final.rows
    theme.kpis([
        ('Ranking quality (AP)', f'{final.ap:.3f}', f'{final.ap / usual:.1f}x better than guessing ({usual:.3f})', 'good'),
        ('Catches', f'{final.recall:.0%}', 'of all escalations get an alert', 'info'),
        ('Alerts that are right', f'{final.precision:.0%}', 'about 1 in 4 alerts is a real escalation', 'warn'),
        ('Accuracy', f'{accuracy:.1%}', 'see the warning below: accuracy alone misleads here', 'muted'),
    ])
    theme.callout('<b>Why not just use accuracy?</b> Only 7.3% of outage moments escalate, so a model that '
                  'always says "no" would be 92.7% accurate and completely useless. That is why we judge the model '
                  'by how well it <i>ranks</i> risky moments (AP) and by how many escalations it catches.', 'warn')

    theme.section('Out of 2021, what happened?', 'Each outage moment ends in one of four boxes.')
    c1, c2 = st.columns([1, 1], gap='large')
    with c1:
        boxes = pd.DataFrame([
            ('Alert', 'Escalated', cm['tp'], 'Caught it'), ('Alert', 'Did not', cm['fp'], 'False alarm'),
            ('No alert', 'Escalated', cm['fn'], 'Missed it'), ('No alert', 'Did not', cm['tn'], 'Correctly quiet')],
            columns=['Model said', 'Reality', 'Moments', 'Outcome'])
        boxes['text'] = boxes.Outcome + '\n' + boxes.Moments.map('{:,}'.format)
        tone = alt.Scale(domain=['Caught it', 'False alarm', 'Missed it', 'Correctly quiet'],
                         range=['#166534', '#7C2D12', '#7F1D1D', '#1E293B'])
        base = alt.Chart(boxes).encode(x=alt.X('Reality:N', sort=['Escalated', 'Did not'], title='What really happened',
                                               axis=alt.Axis(labelAngle=0, orient='top')),
                                       y=alt.Y('Model said:N', sort=['Alert', 'No alert'], title='Model said'))
        rect = base.mark_rect(cornerRadius=8, stroke=theme.BG, strokeWidth=4).encode(
            color=alt.Color('Outcome:N', scale=tone, legend=None),
            tooltip=['Outcome', alt.Tooltip('Moments:Q', format=',')])
        text = base.mark_text(fontSize=14, fontWeight=600, lineBreak='\n', color=theme.TEXT).encode(text='text:N')
        st.altair_chart((rect + text).properties(height=260), width='stretch')
    with c2:
        per = 1 / final.precision
        theme.card('In everyday words', f'''<ul>
            <li>For every <b>100 escalations</b>, the model warns about <b>{final.recall * 100:.0f}</b> in advance.</li>
            <li>For every <b>100 alerts</b>, <b>{final.precision * 100:.0f}</b> turn into real escalations, so
                about {per:.0f} alerts point to one real escalation.</li>
            <li>The <b>top 1%</b> riskiest moments are right <b>{data.table("ranked_alerts_2021").set_index("top_share").precision[0.01]:.0%}</b>
                of the time, so a short "worst first" list is very reliable.</li>
            <li>During <b>tornado and severe-thunderstorm warnings</b> it catches about <b>97%</b> of escalations.</li>
            </ul>''')

    ranked = data.table('ranked_alerts_2021')
    theme.section('Short list or long list?',
                  'If you only look at the riskiest moments, alerts are far more reliable. You choose the trade-off.')
    ranked['List'] = ranked.top_share.map(lambda x: f'Top {x:.1%}'.replace('.0%', '%'))
    long = ranked.melt(id_vars=['List', 'top_share'], value_vars=['precision', 'recall'], var_name='m', value_name='v')
    long['m'] = long.m.map({'precision': 'Alerts that are right', 'recall': 'Escalations caught'})
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('List:N', sort=list(ranked.List), title='How much of the riskiest list you act on', axis=alt.Axis(labelAngle=0)),
        xOffset='m:N', y=alt.Y('v:Q', title=None, axis=alt.Axis(format='%')),
        color=alt.Color('m:N', title=None, scale=alt.Scale(range=[theme.ACCENT, theme.VIOLET])),
        tooltip=['List', 'm', alt.Tooltip('v:Q', format='.1%')]).properties(height=280)
    st.altair_chart(chart, width='stretch')

    if test:
        theme.section('2021 vs the one-time 2022 test')
        side = pd.DataFrame(test['side_by_side']).T.reset_index(names='group')
        side['Group'] = side.group.map(labels.GROUPS).fillna(side.group)
        side['Better than guessing 2021'] = (side.ap_2021 / side.prevalence_2021).map('{:.1f}x'.format)
        side['Better than guessing 2022'] = (side.ap_2022 / side.prevalence_2022).map('{:.1f}x'.format)
        st.dataframe(side[['Group', 'ap_2021', 'ap_2022', 'Better than guessing 2021', 'Better than guessing 2022']]
                     .rename(columns={'ap_2021': 'AP 2021', 'ap_2022': 'AP 2022'}).round(3),
                     hide_index=True, width='stretch')

# ---------------------------------------------------------------- comparison
with tabs[1]:
    theme.section('Five ways to predict escalation, same 2021 test',
                  'A simple rule, three classic models trained the same way on a 1.5 million-row sample, and the final '
                  'GridRescue model trained on all 28 million training rows with every clue.')
    m21 = data.table('metrics_2021')
    cmp = data.table('model_comparison_2021')
    rows = [('Simple rule (hour + size + change)', data.final_row(name='lookup_hour_severity_change').ap, 'Rule'),
            *[(labels.MODELS[r.model] + ' (sample)', r.ap, 'Classic model') for r in cmp[cmp.group == 'all'].itertuples()],
            ('GridRescue final model', final.ap, 'Final')]
    board = pd.DataFrame(rows, columns=['Model', 'AP', 'Kind']).sort_values('AP', ascending=False)
    board['label'] = board.AP.map('{:.3f}'.format)
    y = alt.Y('Model:N', sort=list(board.Model), title=None, axis=alt.Axis(labelLimit=260))
    bars = alt.Chart(board).mark_bar(cornerRadiusEnd=4, height=26).encode(
        x=alt.X('AP:Q', title='Ranking quality (AP, higher is better)', scale=alt.Scale(domain=[0, 0.3])), y=y,
        color=alt.Color('Kind:N', scale=alt.Scale(domain=['Rule', 'Classic model', 'Final'],
                                                  range=['#475569', '#64748B', theme.ACCENT]), legend=None),
        tooltip=['Model', alt.Tooltip('AP:Q', format='.3f')])
    values = alt.Chart(board).mark_text(align='left', dx=6, color=theme.TEXT, fontWeight=600).encode(
        x='AP:Q', y=y, text='label:N')
    guess = alt.Chart(pd.DataFrame({'x': [usual]})).mark_rule(color=theme.WATCH, strokeDash=[4, 4]).encode(x='x:Q')
    st.altair_chart((bars + values + guess).properties(height=260), width='stretch')
    st.caption(f'Dashed line: guessing ({usual:.3f}).')

    cv = data.table('model_comparison_cv')
    best = cv.sort_values('cv_ap_mean', ascending=False).drop_duplicates('model')
    c1, c2, c3 = st.columns(3)
    for col, r in zip((c1, c2, c3), best.itertuples()):
        with col:
            theme.card(labels.MODELS[r.model],
                       f'<p>Cross-validated AP <b class="gr-num">{r.cv_ap_mean:.3f} ± {r.cv_ap_sd:.3f}</b><br>'
                       f'Training time {r.fit_seconds_mean:,.0f} s per fold<br>'
                       f'On its own training data: AP {r.train_ap_mean:.3f}</p>')
    theme.callout('<b>Why XGBoost won:</b> highest score in every time-based test, 5x faster to train than Random '
                  'Forest, and it handles missing reports natively. Random Forest was slightly better on the four '
                  'never-seen states (0.200 vs 0.189), which we report rather than hide.', 'info')

# ---------------------------------------------------------------- where it works
with tabs[2]:
    theme.section('Storm warnings make it sharper',
                  'When the National Weather Service has a warning out, escalations are more common and the model '
                  'sees them coming much better.')
    warn = data.table('errors_by_warning')
    warn['Warning'] = warn.warning_active.map(labels.WARNING_GROUPS)
    chart = alt.Chart(warn).mark_bar(cornerRadiusEnd=4, height=20).encode(
        x=alt.X('recall:Q', title='Escalations caught', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y('Warning:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition(alt.datum.warning_active == 'none', alt.value('#475569'), alt.value(theme.ACCENT)),
        tooltip=['Warning', alt.Tooltip('rows:Q', format=',', title='moments'), alt.Tooltip('recall:Q', format='.0%'),
                 alt.Tooltip('precision:Q', format='.0%', title='alerts right'), alt.Tooltip('ap:Q', format='.3f')])
    st.altair_chart(chart.properties(height=320), width='stretch')

    theme.section('Time of day', 'Best in the early morning, weakest in the middle of the night.')
    hour = data.table('errors_by_hour')
    line = alt.Chart(hour).mark_line(point=True, color=theme.ACCENT, strokeWidth=2.5).encode(
        x=alt.X('local_hour:O', title='Local hour'), y=alt.Y('ap:Q', title='Ranking quality (AP)'),
        tooltip=[alt.Tooltip('local_hour:O', title='hour'), alt.Tooltip('ap:Q', format='.3f'),
                 alt.Tooltip('prevalence:Q', format='.1%', title='escalation rate')])
    st.altair_chart(line.properties(height=240), width='stretch')

    theme.section('By state', 'How many times better than guessing, per state (2021). Grey: too few rows to measure.')
    states = data.table('errors_by_state').set_index('state')
    tile_map(states)

    theme.section('Places it has never seen', 'Four whole states and 5% of counties were kept out of training.')
    groups = ['seen_counties', 'unseen_counties_seen_states', 'unseen_states', 'unseen_state_New_York',
              'unseen_state_Iowa', 'unseen_state_Mississippi', 'unseen_state_Idaho']
    g = m21[(m21.model == 'context_all') & m21.group.isin(groups)].copy()
    g['Group'] = g.group.map(labels.GROUPS)
    g['Better than guessing'] = g.ap / g.prevalence
    g['label'] = g.ap.map('{:.3f}'.format)
    chart = alt.Chart(g).mark_bar(cornerRadiusEnd=4, height=20).encode(
        x=alt.X('ap:Q', title='Ranking quality (AP)', scale=alt.Scale(domain=[0, 0.3])),
        y=alt.Y('Group:N', sort=[labels.GROUPS[x] for x in groups], title=None, axis=alt.Axis(labelLimit=260)),
        color=alt.condition(alt.datum.group == 'seen_counties', alt.value('#64748B'), alt.value(theme.ACCENT)),
        tooltip=['Group', alt.Tooltip('ap:Q', format='.3f', title='AP'), alt.Tooltip('Better than guessing:Q', format='.1f')])
    st.altair_chart((chart + chart.mark_text(align='left', dx=6).encode(text='label:N', color=alt.value(theme.TEXT)))
                    .properties(height=250), width='stretch')
    seen, new = data.final_row('seen_counties'), data.final_row('unseen_states')
    st.caption(f'Score drops from {seen.ap:.3f} on familiar counties to {new.ap:.3f} on states it never saw, but there it '
               f'is still {new.ap / new.prevalence:.1f}x better than guessing (escalations are rarer in those states).')

# ---------------------------------------------------------------- calibration
with tabs[3]:
    theme.section('When it says 20%, does it happen 20% of the time?',
                  'We sorted all 2021 moments into ten equal groups by predicted risk and compared the average '
                  'prediction with what really happened. Points on the dashed line mean the % can be trusted.')
    rel = data.table('reliability_2021')
    rel = rel[rel.scores == 'calibrated']
    diag = alt.Chart(pd.DataFrame({'x': [0, 0.3], 'y': [0, 0.3]})).mark_line(color=theme.FAINT, strokeDash=[4, 4]).encode(x='x:Q', y='y:Q')
    pts = alt.Chart(rel).mark_line(point=alt.OverlayMarkDef(size=70), color=theme.ACCENT, strokeWidth=2.5).encode(
        x=alt.X('mean_predicted:Q', title='Predicted chance', axis=alt.Axis(format='%')),
        y=alt.Y('observed_rate:Q', title='Actually escalated', axis=alt.Axis(format='%')),
        tooltip=[alt.Tooltip('mean_predicted:Q', format='.1%', title='predicted'),
                 alt.Tooltip('observed_rate:Q', format='.1%', title='happened'), alt.Tooltip('rows:Q', format=',')])
    c1, c2 = st.columns([1.2, 0.8], gap='large')
    with c1:
        st.altair_chart((diag + pts).properties(height=340), width='stretch')
    with c2:
        theme.card('Verdict', f'<p>Yes. The average gap between predicted and real rates is '
                              f'<b>{f["ece_calibrated"] * 100:.2f} points</b> after a small correction fitted on late '
                              f'2020 (it was {f["ece_raw"] * 100:.2f} before). So a "30%" on the risk dial really '
                              'means roughly 3 in 10.</p>')

# ---------------------------------------------------------------- limits
with tabs[4]:
    size = data.table('county_size_check').set_index('group')
    theme.section('What the model cannot do, and what we found when we checked')
    c1, c2 = st.columns(2, gap='large')
    with c1:
        theme.card('It partly recognises counties by their size',
                   f'<p>County size is its strongest clue. When we shuffled sizes between counties of the same '
                   f'state, accuracy (AP) fell <b>{-size.relative_change_mean["seen_counties"]:.0%}</b> on counties it '
                   f'trained on, <b>{-size.relative_change_mean["unseen_counties_seen_states"]:.0%}</b> on new '
                   f'counties and only <b>{-size.relative_change_mean["unseen_states"]:.0%}</b> on new states. So it '
                   'partly memorises familiar counties, but its results on new places do not depend on that. '
                   'Future fix: use size bands instead of the exact number.</p>')
    with c2:
        theme.card('It sees reports, not the grid',
                   '<p>EAGLE-I counts what utilities report, every 15 minutes. Reports can lag, come in batches or '
                   'stop. The model predicts reported growth; it cannot see power lines, crews or repairs.</p>')
    c1, c2 = st.columns(2, gap='large')
    with c1:
        theme.card('Rare events stay hard',
                   '<p>Only 7.3% of moments escalate. Even a good model raises about 3 false alarms per real one '
                   'at the chosen setting. Shorter "worst first" lists are far more reliable.</p>')
    with c2:
        theme.card('Weaker in the Northeast and Puerto Rico',
                   '<p>In dense, frequently disrupted areas (PR, CT, NY, MA, NJ) escalations are common, so it '
                   'beats guessing by only 1.6-2.5x, against 10x or more in quiet plains states.</p>')
