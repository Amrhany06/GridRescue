"""Copy the small result tables the Streamlit app shows from kaggle/results (gitignored) into app/results (committed).

Run after downloading Kaggle outputs: python scripts/collect_app_results.py
Nothing here recomputes a metric; files are copied, or reduced to the few columns/rows the app needs.
"""
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'kaggle' / 'results'
OUT = ROOT / 'app' / 'results'

COPIES = {
    'job4_final/job4/comparison.csv': 'model_comparison_cv.csv',
    'job4_final/job4/final_2021.csv': 'model_comparison_2021.csv',
    'job5_train/job5/metrics.csv': 'metrics_2021.csv',
    'job6/job6/reliability_2021.csv': 'reliability_2021.csv',
    'job6/job6/ranked_alerts_2021.csv': 'ranked_alerts_2021.csv',
    'job6/job6/top_per_slot_2021.csv': 'top_per_slot_2021.csv',
    'job6/job6/size_groups_2021.csv': 'size_groups_2021.csv',
    'job7/job7/shap_features.csv': 'shap_features.csv',
    'job7/job7/shap_families.csv': 'shap_families.csv',
    'job7/job7/shap_dependence.csv': 'shap_dependence.csv',
    'job7/job7/county_size_check.csv': 'county_size_check.csv',
    'job7/job7/errors_by_state.csv': 'errors_by_state.csv',
    'job7/job7/errors_by_month.csv': 'errors_by_month.csv',
    'job7/job7/errors_by_hour.csv': 'errors_by_hour.csv',
    'job7/job7/errors_by_warning.csv': 'errors_by_warning.csv',
    'job7/job7/errors_by_outage_age.csv': 'errors_by_outage_age.csv',
}
# Optional: present only after Job 8 (the one-time 2022 test) has been downloaded.
JOB8 = {
    'summary.json': 'test_2022_summary.json',
    'metrics_2022.csv': 'metrics_2022.csv',
    'parity_2021.json': 'parity_2021.json',
    'reliability_2022.csv': 'reliability_2022.csv',
    'ranked_alerts_2022.csv': 'ranked_alerts_2022.csv',
    'size_groups_2022.csv': 'size_groups_2022.csv',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for source, target in COPIES.items():
        shutil.copyfile(SRC / source, OUT / target)
    job8 = next(iter(sorted(SRC.glob('job8*/**/metrics_2022.csv'))), None)
    if job8 is not None:
        for source, target in JOB8.items():
            if (job8.parent / source).exists():
                shutil.copyfile(job8.parent / source, OUT / target)

    national = json.loads((SRC / 'job1/national/summary.json').read_text(encoding='utf-8'))
    job6 = json.loads((SRC / 'job6/job6/summary.json').read_text(encoding='utf-8'))
    job7 = json.loads((SRC / 'job7/job7/summary.json').read_text(encoding='utf-8'))
    stations = pd.read_csv(SRC / 'job3/weather/county_station.csv', dtype=str)
    eligible = pd.read_csv(SRC / 'job1/national/eligible_counts.csv', dtype={'fips_code': str})
    by_year = eligible.groupby(['year', 'split'])[['rows', 'positives']].sum().reset_index()
    by_year.to_csv(OUT / 'rows_by_year.csv', index=False)
    facts = {
        'raw_rows': national['silver']['raw'], 'clean_rows': national['silver']['silver'],
        'rejected_rows': national['silver']['invalid'], 'states': national['states'],
        'counties': national['counties'], 'labelled_rows': national['eligible_rows'],
        'labelled_positives': national['eligible_positives'], 'rows_by_split': national['eligible_by_split'],
        'build_minutes': round(national['seconds'] / 60, 1),
        'weather_counties': int(stations['fips_code'].nunique()),
        'weather_stations': int(stations['station'].nunique()) if 'station' in stations else None,
        'prevalence_2021': job6['prevalence_2021'], 'ece_raw': job6['ece_raw'],
        'ece_calibrated': job6['ece_calibrated'], 'shap_rows': job7.get('shap_rows'),
    }
    (OUT / 'facts.json').write_text(json.dumps(facts, indent=2), encoding='utf-8')

    coverage = pd.read_csv(SRC / 'job1/national/coverage.csv', dtype={'fips_code': str},
                           usecols=['fips_code', 'state', 'county'])
    names = coverage.drop_duplicates('fips_code').sort_values('fips_code')
    zones = pd.read_csv(SRC / 'job1/national/county_time_zones.csv', dtype={'fips_code': str},
                        usecols=['fips_code', 'lat', 'lon'])
    names.merge(zones, on='fips_code', how='left').to_csv(OUT / 'counties.csv', index=False)
    print(f'Wrote {len(list(OUT.iterdir()))} files to {OUT}')


if __name__ == '__main__':
    main()
