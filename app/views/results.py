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
                  'Two years the model never trained on: 2021 (13.2 million outage moments, used to check the model '
                  'while building it) and 2022 (13.8 million, locked away and tested exactly once at the end).'
                  if test else
                  'All numbers are from 2021, a full year the model never trained on (13.2 million outage moments '
                  'across the US). The one-time 2022 test is added when it finishes.')

names = ['Scorecard', *(['Final 2022 test'] if test else []), 'Against other models', 'Where it works',
         'Can you trust the %?', 'Honest limits']
tab = dict(zip(names, st.tabs(names)))


def group_name(group):
    return 'Whole country' if group == 'all' else labels.GROUPS.get(group, group)


def f1_score(precision, recall):
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- scorecard
with tab['Scorecard']:
    accuracy = (cm['tp'] + cm['tn']) / final.rows
    specificity = cm['tn'] / (cm['tn'] + cm['fp'])
    theme.kpis([
        ('Ranking quality (AP)', f'{final.ap:.3f}',
         f'{final.ap / usual:.1f}x better than guessing ({usual:.3f})', 'good'),
        ('Catches (Recall)', f'{final.recall:.0%}', 'of all escalations get an alert', 'info'),
        ('Alerts that are right (Precision)', f'{final.precision:.0%}', 'about 1 in 4 alerts is a real escalation', 'warn'),
        ('Right overall (Accuracy)', f'{accuracy:.1%}', 'see the warning below: accuracy alone misleads here', 'muted'),
    ])
    theme.kpis([
        ('Balance (F1 score)', f'{f1_score(final.precision, final.recall):.2f}',
         'harmonic mean of precision and recall, 0 to 1', 'info'),
        ('Tells risky from calm (ROC-AUC)', f'{final.roc_auc:.3f}',
         'chance a real escalation is ranked above a calm moment; 0.5 = guessing', 'good'),
        ('Correctly quiet (Specificity)', f'{specificity:.0%}', 'of calm moments get no alert', 'muted'),
        ('Trust in the % (Calibration error)', f'{f["ece_calibrated"] * 100:.2f} pts',
         'average gap between predicted and real rates', 'good'),
    ])
    theme.callout('<b>Why not just use accuracy?</b> Only 7.3% of outage moments escalate, so a model that '
                  'always says "no" would be 92.7% accurate and completely useless. That is why we judge the model '
                  'by how well it <i>ranks</i> risky moments (AP) and by how many escalations it catches.', 'warn')

    theme.section('Out of 2021, what happened? (Confusion matrix)', 'Each outage moment ends in one of four boxes.')
    c1, c2 = st.columns([1, 1], gap='large')
    with c1:
        boxes = pd.DataFrame([
            ('Alert', 'Escalated', cm['tp'], 'Caught it (TP)'), ('Alert', 'Did not', cm['fp'], 'False alarm (FP)'),
            ('No alert', 'Escalated', cm['fn'], 'Missed it (FN)'), ('No alert', 'Did not', cm['tn'], 'Correctly quiet (TN)')],
            columns=['Model said', 'Reality', 'Moments', 'Outcome'])
        boxes['text'] = boxes.Outcome + '\n' + boxes.Moments.map('{:,}'.format)
        tone = alt.Scale(domain=['Caught it (TP)', 'False alarm (FP)', 'Missed it (FN)', 'Correctly quiet (TN)'],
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
    long['m'] = long.m.map({'precision': 'Alerts that are right (Precision)', 'recall': 'Escalations caught (Recall)'})
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X('List:N', sort=list(ranked.List), title='How much of the riskiest list you act on', axis=alt.Axis(labelAngle=0)),
        xOffset='m:N', y=alt.Y('v:Q', title=None, axis=alt.Axis(format='%')),
        color=alt.Color('m:N', title=None, scale=alt.Scale(range=[theme.ACCENT, theme.VIOLET])),
        tooltip=['List', 'm', alt.Tooltip('v:Q', format='.1%')]).properties(height=280)
    st.altair_chart(chart, width='stretch')

# ---------------------------------------------------------------- final 2022 test
if test:
    with tab['Final 2022 test']:
        m22 = data.table('metrics_2022')
        f22 = m22[m22.model.str.startswith('context_all')].set_index('group')
        m21 = data.table('metrics_2021')
        f21 = m21[m21.model == 'context_all'].set_index('group')
        p = test['parity_2021']
        theme.callout(
            f'<b>One shot, nothing changed afterwards.</b> 2022 stayed locked until the model, its alert cut-off and '
            f'its % correction were frozen. Before touching 2022, the job rebuilt 2021 from the raw files and checked '
            f'it against the original run: <b>{p["rows_rebuilt"]:,} of {p["rows_original"]:,}</b> rows identical, '
            f'same score ({p["ap_rebuilt"]:.3f}). Only then was 2022 scored, once.', 'good')

        options = [g for g in ['all', 'seen_counties', 'unseen_counties_seen_states', 'unseen_states',
                               'unseen_state_New_York', 'unseen_state_Iowa', 'unseen_state_Mississippi',
                               'unseen_state_Idaho', 'nws_warning_active', 'no_nws_warning'] if g in f22.index]
        pick = st.selectbox('Show results for', options, format_func=group_name, key='group22')
        r22, r21 = f22.loc[pick], f21.loc[pick]
        theme.kpis([
            ('Better than guessing', f'{r22.ap / r22.prevalence:.1f}x',
             f'2021: {r21.ap / r21.prevalence:.1f}x · AP {r22.ap:.3f} (2021: {r21.ap:.3f})', 'good'),
            ('Catches (Recall)', f'{r22.recall:.0%}', f'of escalations (2021: {r21.recall:.0%})', 'info'),
            ('Alerts that are right (Precision)', f'{r22.precision:.0%}', f'2021: {r21.precision:.0%}', 'warn'),
            ('Outage moments', f'{r22.rows / 1e6:.2f} M' if r22.rows >= 1e6 else f'{r22.rows:,.0f}',
             f'{r22.positives:,.0f} escalated ({r22.prevalence:.1%})', 'muted'),
        ])
        c21 = data.confusion(r21)
        theme.kpis([
            ('Balance (F1 score)', f'{r22.f1:.2f}', f'2021: {f1_score(r21.precision, r21.recall):.2f}', 'info'),
            ('Tells risky from calm (ROC-AUC)', f'{r22.roc_auc:.3f}', f'2021: {r21.roc_auc:.3f}', 'good'),
            ('Right overall (Accuracy)', f'{r22.accuracy:.1%}',
             f'2021: {(c21["tp"] + c21["tn"]) / r21.rows:.1%} · misleading alone', 'muted'),
            ('Correctly quiet (Specificity)', f'{r22.tn / (r22.tn + r22.fp):.0%}',
             f'2021: {c21["tn"] / (c21["tn"] + c21["fp"]):.0%}', 'muted'),
        ])

        theme.section('Did it hold up?', 'Times better than guessing, 2021 next to 2022, for the main groups.')
        groups = [g for g in ['all', 'seen_counties', 'unseen_counties_seen_states', 'unseen_states',
                              'nws_warning_active', 'no_nws_warning'] if g in f22.index]
        both = pd.concat([
            pd.DataFrame({'group': groups, 'Year': '2021', 'lift': [f21.loc[g].ap / f21.loc[g].prevalence for g in groups]}),
            pd.DataFrame({'group': groups, 'Year': '2022', 'lift': [f22.loc[g].ap / f22.loc[g].prevalence for g in groups]})])
        both['Group'] = both.group.map(group_name)
        both['label'] = both.lift.map('{:.1f}x'.format)
        y = alt.Y('Group:N', sort=[group_name(g) for g in groups], title=None, axis=alt.Axis(labelLimit=260))
        bars = alt.Chart(both).mark_bar(cornerRadiusEnd=3, height=12).encode(
            x=alt.X('lift:Q', title='Times better than guessing'), y=y, yOffset='Year:N',
            color=alt.Color('Year:N', scale=alt.Scale(domain=['2021', '2022'], range=['#64748B', theme.ACCENT]),
                            legend=alt.Legend(orient='top', title=None)),
            tooltip=['Group', 'Year', alt.Tooltip('lift:Q', format='.2f', title='x better than guessing')])
        text = bars.mark_text(align='left', dx=4, color=theme.TEXT, fontSize=11).encode(text='label:N')
        st.altair_chart((bars + text).properties(height=330), width='stretch')
        st.caption('Escalations were a little more common in 2022 (7.7% vs 7.3%), which makes "better than '
                   'guessing" slightly harder to reach even when the raw score (AP) is the same or higher.')

        c1, c2 = st.columns(2, gap='large')
        with c1:
            theme.section('Month by month')
            by21 = data.table('errors_by_month')[['local_month', 'ap_lift']].assign(Year='2021')
            months = [g for g in f22.index if g.startswith('month_')]
            by22 = pd.DataFrame({'local_month': [int(g[-2:]) for g in months], 'Year': '2022',
                                 'ap_lift': [f22.loc[g].ap / f22.loc[g].prevalence for g in months]})
            line = alt.Chart(pd.concat([by21, by22])).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X('local_month:O', title='Month', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('ap_lift:Q', title='Times better than guessing', scale=alt.Scale(zero=False)),
                color=alt.Color('Year:N', scale=alt.Scale(domain=['2021', '2022'], range=['#64748B', theme.ACCENT]),
                                legend=alt.Legend(orient='top', title=None)),
                tooltip=['Year', 'local_month', alt.Tooltip('ap_lift:Q', format='.2f')])
            st.altair_chart(line.properties(height=260), width='stretch')
        with c2:
            theme.section('Every model on 2022')
            refs = m22[m22.group == 'all'].copy()
            refs['Model'] = refs.model.map({
                'context_all (frozen)': 'GridRescue final', 'weather model (weather_all)': 'Without outage context',
                'history-only model (main_all)': 'Outage history only', 'lookup rule': 'Simple rule'})
            refs['label'] = refs.ap.map('{:.3f}'.format)
            yy = alt.Y('Model:N', sort='-x', title=None, axis=alt.Axis(labelLimit=200))
            bars = alt.Chart(refs).mark_bar(cornerRadiusEnd=4, height=22).encode(
                x=alt.X('ap:Q', title='Ranking quality (AP)', scale=alt.Scale(domain=[0, 0.3])), y=yy,
                color=alt.condition(alt.datum.Model == 'GridRescue final', alt.value(theme.ACCENT), alt.value('#64748B')),
                tooltip=['Model', alt.Tooltip('ap:Q', format='.3f')])
            vals = bars.mark_text(align='left', dx=6, color=theme.TEXT).encode(text='label:N')
            guess = alt.Chart(pd.DataFrame({'x': [test['prevalence_2022']]})).mark_rule(
                color=theme.WATCH, strokeDash=[4, 4]).encode(x='x:Q')
            st.altair_chart((bars + vals + guess).properties(height=260), width='stretch')
            st.caption(f'Dashed line: guessing ({test["prevalence_2022"]:.3f}). Each added data source still helps in 2022.')

        top = data.table('ranked_alerts_2022').set_index('top_share')
        cal = test['calibration_2022']
        c1, c2 = st.columns(2, gap='large')
        with c1:
            theme.card('Worst-first list', f'<p>The riskiest <b>1%</b> of 2022 moments escalated '
                                           f'<b>{top.precision[0.01]:.0%}</b> of the time, and the riskiest 0.1% '
                                           f'<b>{top.precision[0.001]:.0%}</b>, against {test["prevalence_2022"]:.1%} '
                                           'on average.</p>')
        with c2:
            theme.card('Can you still trust the %?', f'<p>Yes. In 2022 the average gap between '
                                                     f'predicted and real rates was <b>{cal["ece_calibrated"] * 100:.2f} points</b> '
                                                     f'(2021: {f["ece_calibrated"] * 100:.2f}).</p>')

# ---------------------------------------------------------------- comparison
with tab['Against other models']:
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

    theme.section('Every score, every model (2021)',
                  'Each model uses its own alert cut-off, set in advance on late 2020 to catch about half of '
                  'escalations. AP and ROC-AUC do not depend on a cut-off.')
    full = [(labels.MODELS[r.model] + ' (sample)', r.ap, r.roc_auc, r.at_threshold_precision, r.at_threshold_recall,
             r.at_threshold_f1, r.at_threshold_accuracy) for r in cmp[cmp.group == 'all'].itertuples()]
    full.append(('GridRescue final model', final.ap, final.roc_auc, final.precision, final.recall,
                 f1_score(final.precision, final.recall), (cm['tp'] + cm['tn']) / final.rows))
    st.dataframe(pd.DataFrame(full, columns=[
        'Model', 'Ranking quality (AP)', 'Tells risky from calm (ROC-AUC)', 'Alerts that are right (Precision)',
        'Catches (Recall)', 'Balance (F1 score)', 'Right overall (Accuracy)']).sort_values('Ranking quality (AP)',
        ascending=False).style.format({c: '{:.3f}' for c in ['Ranking quality (AP)', 'Tells risky from calm (ROC-AUC)',
                                                             'Balance (F1 score)']} |
                                      {c: '{:.1%}' for c in ['Alerts that are right (Precision)', 'Catches (Recall)',
                                                             'Right overall (Accuracy)']}),
                 hide_index=True, width='stretch')

    cv = data.table('model_comparison_cv')
    best = cv.sort_values('cv_ap_mean', ascending=False).drop_duplicates('model')
    c1, c2, c3 = st.columns(3)
    for col, r in zip((c1, c2, c3), best.itertuples()):
        with col:
            theme.card(labels.MODELS[r.model],
                       f'<p>Cross-validated AP '
                       f'<b class="gr-num">{r.cv_ap_mean:.3f} ± {r.cv_ap_sd:.3f}</b><br>'
                       f'Cross-validated ROC-AUC {r.cv_roc_auc_mean:.3f}<br>'
                       f'Training time {r.fit_seconds_mean:,.0f} s per fold<br>'
                       f'On its own training data: AP {r.train_ap_mean:.3f}</p>')
    theme.callout('<b>Why XGBoost won:</b> highest score in every time-based test, 5x faster to train than Random '
                  'Forest, and it handles missing reports natively. Random Forest was slightly better on the four '
                  'never-seen states (0.200 vs 0.189), which we report rather than hide.', 'info')

# ---------------------------------------------------------------- where it works
with tab['Where it works']:
    theme.section('Storm warnings make it sharper',
                  'When the National Weather Service has a warning out, escalations are more common and the model '
                  'sees them coming much better.')
    warn = data.table('errors_by_warning')
    warn['Warning'] = warn.warning_active.map(labels.WARNING_GROUPS)
    chart = alt.Chart(warn).mark_bar(cornerRadiusEnd=4, height=20).encode(
        x=alt.X('recall:Q', title='Escalations caught (Recall)', axis=alt.Axis(format='%'), scale=alt.Scale(domain=[0, 1])),
        y=alt.Y('Warning:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.condition(alt.datum.warning_active == 'none', alt.value('#475569'), alt.value(theme.ACCENT)),
        tooltip=['Warning', alt.Tooltip('rows:Q', format=',', title='moments'), alt.Tooltip('recall:Q', format='.0%'),
                 alt.Tooltip('precision:Q', format='.0%', title='alerts right (precision)'), alt.Tooltip('ap:Q', format='.3f')])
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
    state = st.selectbox('Look up one state', sorted(states.index), index=sorted(states.index).index('TX')
                         if 'TX' in states.index else 0, key='state21')
    s = states.loc[state]
    theme.kpis([
        ('Better than guessing', f'{s.ap / s.prevalence:.1f}x', f'AP {s.ap:.3f}', 'good'),
        ('Catches (Recall)', f'{s.recall:.0%}', 'of escalations', 'info'),
        ('Alerts that are right (Precision)', f'{s.precision:.0%}', 'at the national alert setting', 'warn'),
        ('Outage moments', f'{s.rows:,.0f}', f'{s.positives:,.0f} escalated ({s.prevalence:.1%})', 'muted'),
    ])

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
with tab['Can you trust the %?']:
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
with tab['Honest limits']:
    size = data.table('county_size_check').set_index('group')
    theme.section('What the model cannot do, and what we found when we checked')
    c1, c2 = st.columns(2, gap='large')
    with c1:
        theme.card('It partly recognises counties by their size',
                   f'<p>County size is its strongest clue. When we shuffled sizes between counties of the same '
                   f'state, ranking quality (AP) fell <b>{-size.relative_change_mean["seen_counties"]:.0%}</b> on counties it '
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
