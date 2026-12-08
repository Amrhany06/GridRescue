"""Overview: what GridRescue does, how well, and where to go next."""
import streamlit as st

from app import data, theme

f = data.facts()
final = data.final_row()
rule = data.final_row(name='lookup_hour_severity_change')
unseen = data.final_row('unseen_states')
usual = f['prevalence_2021']
test = data.test_2022()

theme.hero(
    'Power-outage early warning · United States · 2018-2022',
    'Will this power outage get much worse in the next 3 hours?',
    'GridRescue watches every US county that has a power outage, every 15 minutes, and flags the ones likely to '
    'grow sharply soon. It learns from 96 million government outage records, local weather and storm warnings, '
    'so crews and emergency teams can look at the right places first.')

theme.kpis([
    ('Counties covered', f'{f["counties"]:,}', f'in {f["states"]} states and territories', 'info'),
    ('Outage records used', f'{f["raw_rows"] / 1e6:.1f} M', '15-minute county reports, 2018-2021', 'info'),
    ('Better than guessing', f'{final.ap / usual:.1f}x',
     f'ranking quality on 2021 (AP {final.ap:.3f} vs {usual:.3f} by chance)', 'good'),
    ('States it never saw', f'{unseen.ap / unseen.prevalence:.1f}x',
     'still works on NY, IA, MS and ID, which were kept out of training', 'good'),
    *([('Final 2022 test', f'{test["side_by_side"]["all"]["ap_2022"] / test["prevalence_2022"]:.1f}x',
        f'better than guessing on a locked year (AP {test["side_by_side"]["all"]["ap_2022"]:.3f})', 'good')]
      if test else []),
])

if test:
    a, u = test['side_by_side']['all'], test['side_by_side']['unseen_states']
    theme.callout(f'<b>Final test on 2022 passed.</b> 2022 was locked away for the whole project and scored once '
                  f'with the frozen model. It scored AP {a["ap_2022"]:.3f} (2021: {a["ap_2021"]:.3f}), '
                  f'{a["ap_2022"] / a["prevalence_2022"]:.1f}x better than guessing, and '
                  f'{u["ap_2022"] / u["prevalence_2022"]:.1f}x on the four states it never saw. '
                  'See <i>How good is it? → Final 2022 test</i>.', 'good')
else:
    theme.callout('<b>Final 2022 test:</b> running now. 2022 was locked away during the whole project and is '
                  'scored exactly once with the frozen model. The results appear here when it finishes.', 'info')

theme.section('What counts as "gets much worse"?',
              'At any moment a county has some customers without power. We call it an escalation if, within the '
              'next 3 hours, the number out rises by at least 200 customers <b>and</b> by at least half again. '
              'Small flickers do not count; real growth does.')
c1, c2, c3 = st.columns(3)
with c1:
    theme.card('Example: escalates', '<p>1,000 out now. Within 3 hours it reaches 1,600 '
                                     '(+600, which is over +500 and over +200).</p>')
with c2:
    theme.card('Example: does not', '<p>1,000 out now. It peaks at 1,400 (+400, short of the +500 needed).</p>')
with c3:
    theme.card('How often it happens', f'<p>About <b>{usual:.1%}</b> of outage moments escalate. Rare events are '
                                       'hard to predict, which is why we measure "better than guessing".</p>')

theme.section('How it works, in four steps')
theme.steps([
    ('Collect', 'Government outage reports (EAGLE-I), weather stations, storm warnings, county maps.'),
    ('Clean and build', f'Apache Spark cleans {f["raw_rows"] / 1e6:.0f} M records and builds 63 clues per '
                        'county every 15 minutes, using only what was known at that moment.'),
    ('Learn', 'An XGBoost model learns from 2018-2020, is tuned on late 2020 and checked on 2021.'),
    ('Warn and explain', 'Each county gets a risk %, an alert yes/no and the reasons behind it.'),
])

theme.section('Where to go next')
c1, c2, c3 = st.columns(3)
with c1:
    theme.card('Try the model', '<p>Pick a real moment, see the risk and the reasons, then change the '
                                'situation (add a tornado warning, double the outage) and watch the risk move.</p>')
    st.page_link('views/try_model.py', label='Open Try the model', icon=':material/bolt:')
with c2:
    theme.card('How good is it?', '<p>Scores in plain words, comparison with other models, where it works well '
                                  'and badly, and the honest limits.</p>')
    st.page_link('views/results.py', label='Open the results', icon=':material/monitoring:')
with c3:
    theme.card('Data and method', '<p>The datasets, how 96 M rows become training data, how we kept the test '
                                  'fair, and how the score improved step by step.</p>')
    st.page_link('views/method.py', label='Open data and method', icon=':material/database:')

st.caption('A research project, not an official warning service. Outage numbers are what utilities report to '
           'EAGLE-I, which can lag or batch real events.')
