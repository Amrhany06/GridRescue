"""Data and method: the datasets, how raw records become training rows, how the test was kept fair, and progress."""
import altair as alt
import pandas as pd
import streamlit as st

from app import data, labels, theme

f = data.facts()
test = data.test_2022()

theme.page_header('Data and method',
                  'Where the data comes from, how 96 million raw records become something a model can learn from, '
                  'and how we made sure the scores are honest.')

theme.section('The datasets', 'Five public sources, joined by county and time.')
EAGLE_I = 'https://doi.org/10.6084/m9.figshare.24237376'
sources = pd.DataFrame([
    ('EAGLE-I power outages', 'US Department of Energy / Oak Ridge National Laboratory', EAGLE_I,
     f'{f["raw_rows"] / 1e6:.1f} M rows (2018-2021) + 2022 for the final test',
     'Customers without power per county, every 15 minutes. The thing we predict.'),
    ('Weather stations (ISD-Lite)', 'NOAA National Centers for Environmental Information',
     'https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/',
     f'{f["weather_stations"]:,} stations for {f["weather_counties"]:,} counties',
     'Temperature, humidity, wind, pressure and rain at the nearest station.'),
    ('Storm warnings', 'National Weather Service, via the Iowa Environmental Mesonet',
     'https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml', 'Every warning 2018-2022',
     'Tornado, thunderstorm, wind, winter, flood, heat and tropical warnings active in each county.'),
    ('Customers per county', 'EAGLE-I (same DOE release, MCC file)', EAGLE_I, '1 number per county',
     'Turns "1,000 out" into "2% of the county out".'),
    ('County borders', 'US Census Bureau',
     'https://www.census.gov/geographies/reference-files/time-series/geo/county-adjacency.html',
     'Adjacency lists 2010 and 2023', 'Which counties are neighbours, to see outages spreading.'),
], columns=['Dataset', 'From', 'Link', 'Size', 'Use'])
for start in range(0, len(sources), 3):
    for col, r in zip(st.columns(3), sources.iloc[start:start + 3].itertuples()):
        with col:
            theme.card(r.Dataset, f'<p style="margin-bottom:.45rem"><b class="gr-num" style="color:{theme.TEXT}">'
                                  f'{theme.esc(r.Size)}</b></p><p>{theme.esc(r.Use)}</p>'
                                  f'<p style="margin-top:.45rem;font-size:.8rem;color:{theme.FAINT}">'
                                  f'{theme.esc(r.From)} · <a href="{r.Link}" target="_blank">source</a></p>')
    st.write('')
st.caption('EAGLE-I citation: Brelsford, C. et al. (2024). A dataset of recorded electricity outages by United States '
           'county 2014-2022. Scientific Data 11, 271. https://doi.org/10.1038/s41597-024-03095-5')

theme.section('What the data shows', 'Patterns found while exploring the cleaned records (2021 moments with a known '
                                     'outcome). Pick a view.')
view = st.segmented_control('Escalation rate by', ['Hour of day', 'Month', 'Outage size', 'State'],
                            default='Hour of day', key='eda_view') or 'Hour of day'
usual = f['prevalence_2021']
if view == 'Hour of day':
    eda = data.table('errors_by_hour').rename(columns={'local_hour': 'x'})
    note = ('Outages grow most often at 7-8 am, when demand and reporting pick up, stay high into the afternoon '
            'storm hours, and are least likely to grow between midnight and 3 am.')
elif view == 'Month':
    eda = data.table('errors_by_month').rename(columns={'local_month': 'x'})
    note = 'The summer thunderstorm months (June-August) have the most escalations; January and November the fewest.'
elif view == 'Outage size':
    eda = data.table('size_groups_2021').query('population == "all"').rename(columns={'customers_out_band': 'x'})
    note = ('Most moments are tiny outages (under 100 customers) that rarely grow. Mid-size outages (100-2,000 out) '
            'escalate about twice as often.')
else:
    eda = data.table('errors_by_state').query('rows >= 20000').nlargest(15, 'prevalence').rename(columns={'state': 'x'})
    note = ('The 15 states (with enough data) where outages most often escalate: Puerto Rico by far, then Arizona, '
            'California and New England.')
sort = {'Hour of day': 'ascending', 'Month': 'ascending', 'State': '-y'}.get(view, list(eda.x))
bars = alt.Chart(eda).mark_bar(cornerRadiusEnd=3, color=theme.ACCENT).encode(
    x=alt.X('x:O', sort=sort, title=view, axis=alt.Axis(labelAngle=0)),
    y=alt.Y('prevalence:Q', title='Share of moments that escalate', axis=alt.Axis(format='%')),
    tooltip=[alt.Tooltip('x:O', title=view), alt.Tooltip('prevalence:Q', format='.1%', title='escalate'),
             alt.Tooltip('rows:Q', format=',', title='moments')])
avg = alt.Chart(pd.DataFrame({'y': [usual]})).mark_rule(color=theme.WATCH, strokeDash=[4, 4]).encode(y='y:Q')
st.altair_chart((bars + avg).properties(height=260), width='stretch')
st.caption(f'{note} Dashed line: the national average ({usual:.1%}). Only {usual:.1%} of moments escalate, so the '
           'classes are very unbalanced; that is why the model is judged on ranking (AP), not accuracy.')

theme.section('From raw records to training rows',
              'Built with Apache Spark on Kaggle. Each step keeps only what is valid and known at that moment.')
by_split = f['rows_by_split']
funnel = pd.DataFrame([
    ('Raw outage records', f['raw_rows'], 'Every row in the four yearly files'),
    ('Clean records', f['clean_rows'], f'{f["rejected_rows"] / 1e6:.1f} M rejected: bad counts or off-schedule times'),
    ('Outage moments with a known outcome', f['labelled_rows'], 'Needs all 12 following 15-minute reports'),
    ('Moments in the training years', by_split['train'], '28 M used for fitting after holding out states and counties'),
    ('2021 check moments', by_split['validation'], 'Never used for training'),
], columns=['Step', 'Rows', 'Note'])
funnel['label'] = (funnel.Rows / 1e6).map('{:.1f} M'.format)
bars = alt.Chart(funnel).mark_bar(cornerRadiusEnd=4, height=24, color=theme.ACCENT).encode(
    x=alt.X('Rows:Q', title=None, axis=None), y=alt.Y('Step:N', sort=None, title=None, axis=alt.Axis(labelLimit=280)),
    tooltip=['Step', alt.Tooltip('Rows:Q', format=','), 'Note'])
st.altair_chart((bars + bars.mark_text(align='left', dx=6, color=theme.TEXT).encode(text='label:N'))
                .properties(height=230), width='stretch')

theme.steps([
    ('Bronze: read', 'Load the yearly CSV files exactly as published and check them against their official checksums.'),
    ('Silver: clean', 'Fix the 15-minute grid, drop invalid counts, keep one record per county and time.'),
    ('Gold: features', 'For every county and moment, compute 63 clues from the past only, then the 3-hour outcome.'),
    ('Join context', 'Attach the nearest weather station, active warnings, neighbours and county size.'),
])
theme.card('Missing values: how they were handled', f'''<ul>
    <li><b>Broken records</b> ({f["rejected_rows"] / 1e6:.1f} M): negative or non-numeric counts and times off the
        15-minute grid are rejected and counted, never silently fixed.</li>
    <li><b>Missing 15-minute reports</b>: a gap is not treated as "zero customers out". Each history clue gets a
        yes/no "missing" flag, and XGBoost learns what a gap means.</li>
    <li><b>Unknown outcome</b>: a moment is only labelled when all 12 following reports exist; otherwise it is left out.</li>
    <li><b>Weather gaps</b>: each moment uses the nearest station's reading from the previous full hour. If the
        station did not report, the value stays empty (not guessed); distance to the station is a clue of its own.</li>
    </ul>''')

theme.section('Keeping the test honest', 'Three rules, fixed before any result was seen.')
c1, c2, c3 = st.columns(3)
with c1:
    theme.card('1 · Only the past', '<p>Every clue uses information available at that moment. Weather readings '
                                    'must be at least 30 minutes old. Nothing from the future leaks in.</p>')
with c2:
    theme.card('2 · Test on later years', '<p>Train on 2018-2020, tune on late 2020, check on 2021, and test once '
                                          'on 2022. Moments whose 3-hour window crosses a year boundary are dropped.</p>')
with c3:
    theme.card('3 · Places it never saw', '<p>New York, Iowa, Mississippi and Idaho, plus 5% of all other counties, '
                                          'were kept out of training to test whether the model travels.</p>')

years = data.table('rows_by_year').set_index('year').rows.to_dict()
roles = {2018: ('Learn', '#1D5F95'), 2019: ('Learn', '#1D5F95'), 2020: ('Learn + tune (Oct-Dec)', '#1D5F95'),
         2021: ('Check', theme.ACCENT), 2022: ('Final test, once', theme.WATCH)}
boxes = []
for year, (role, colour) in roles.items():
    rows = years.get(year) or (test['rows_2022'] if test and year == 2022 else None)
    size = f'{rows / 1e6:.1f} M moments' if rows else 'running now'
    boxes.append(f'<div class="gr-step" style="border-top:3px solid {colour}"><div class="gr-step-n">{year}</div>'
                 f'<div class="gr-step-t">{role}</div><div class="gr-step-d">{size}</div></div>')
st.markdown(f'<div class="gr-steps" style="grid-template-columns:repeat(5,1fr)">{"".join(boxes)}</div>',
            unsafe_allow_html=True)

theme.section('How the score improved', 'Each step added one kind of clue and was kept only if it helped on the '
                                        'tuning data. All scores are on the same 2021 national test.')
journey = pd.DataFrame([
    ('Simple rule', 0.140, 'Hour of day, outage size and recent change, from a lookup table.'),
    ('+ outage history (ML)', 0.233, 'XGBoost on 24 outage-history clues, 28 M rows.'),
    ('+ weather & warnings', data.final_row(name='weather_all').ap, 'Nearest station readings and NWS warnings.'),
    ('+ outage context', data.final_row().ap, '24-hour history, county size, neighbours, state totals.'),
], columns=['Step', 'AP', 'What changed'])
journey['order'] = range(len(journey))
journey['label'] = journey.AP.map('{:.3f}'.format)
line = alt.Chart(journey).mark_line(point=alt.OverlayMarkDef(size=110, filled=True), color=theme.ACCENT, strokeWidth=3).encode(
    x=alt.X('Step:N', sort=list(journey.Step), title=None, axis=alt.Axis(labelAngle=0, labelLimit=200)),
    y=alt.Y('AP:Q', title='Ranking quality (AP)', scale=alt.Scale(domain=[0, 0.3])),
    tooltip=['Step', alt.Tooltip('AP:Q', format='.3f'), 'What changed'])
st.altair_chart((line + line.mark_text(dy=-16, color=theme.TEXT, fontWeight=600).encode(text='label:N'))
                .properties(height=280), width='stretch')
theme.callout('<b>Before this:</b> the project started on a 400,000-row sample, then 3 large counties, then 20, '
              'before moving to all 3,036 counties on Kaggle. Those early scores were on easier, hand-picked '
              'counties, so they are not comparable with the national numbers above.', 'muted')

theme.section('The 63 clues, and how much the model relies on each kind',
              'Measured with SHAP on 100,000 moments from 2021: the share of all the pushes up and down that '
              'came from each group.')
fam = data.table('shap_families')
fam['What it is'] = fam.family.map(labels.FAMILY_HELP)
fam['Clues'] = fam.family.map(lambda x: len(labels.FAMILIES[x]))
chart = alt.Chart(fam).mark_bar(cornerRadiusEnd=4, height=20, color=theme.ACCENT).encode(
    x=alt.X('share_of_total:Q', title='Share of the model\'s reasoning', axis=alt.Axis(format='%')),
    y=alt.Y('family:N', sort='-x', title=None, axis=alt.Axis(labelLimit=240)),
    tooltip=[alt.Tooltip('family:N', title='Group'), 'What it is', 'Clues',
             alt.Tooltip('share_of_total:Q', format='.1%', title='share')])
st.altair_chart(chart.properties(height=300), width='stretch')
top = data.table('shap_features').head(10)
top['Clue'] = top.feature.map(labels.name)
st.caption('Top 10 single clues: ' + ', '.join(f'{c} ({s:.0%})' for c, s in zip(top.Clue, top.share_of_total)))
