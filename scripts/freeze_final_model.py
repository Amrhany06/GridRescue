"""Freeze the final national model into models/final/ (run once; re-running must reproduce the same files).

Usage (project root):
    .venv\\Scripts\\python.exe scripts\\freeze_final_model.py <pilot-gold-dir>

Inputs (downloaded Kaggle outputs, gitignored):
    kaggle/results/job5_train/job5/  fits.json, summary.json, metrics.csv, models/context_all.ubj   (Job 5b v6)
    kaggle/results/job6/job6/        calibrator.json, summary.json                                   (Job 6)
    kaggle/results/job1/national/county_time_zones.csv                                               (Job 1)
Outputs:
    models/final/context_all.ubj     booster cut to its early-stopping round (773 trees)
    models/final/metadata.json       features, threshold, calibrator, metrics, provenance, versions, hashes
    models/final/reference_rows.csv  500 pilot rows from 2018-2021 with their expected raw score (reload test)
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gridrescue import national_train as nt  # noqa: E402
from gridrescue.final_model import FinalModel, sha256  # noqa: E402

NAME = 'context_all'
JOB5 = ROOT / 'kaggle' / 'results' / 'job5_train' / 'job5'
JOB6 = ROOT / 'kaggle' / 'results' / 'job6' / 'job6'
ZONES = ROOT / 'kaggle' / 'results' / 'job1' / 'national' / 'county_time_zones.csv'
OUT = ROOT / 'models' / 'final'


def reference_rows(gold, features, rows=500):
    """Pilot Gold rows from 2018-2021 only (2022+ stays sealed), with coordinates joined as in training."""
    table = ds.dataset(str(gold), format='parquet', partitioning='hive').to_table(
        filter=ds.field('timestamp') < pd.Timestamp('2022-01-01')).to_pandas()
    zones = pd.read_csv(ZONES, dtype={'fips_code': str}).set_index('fips_code')
    table['lat'] = table.fips_code.map(zones.lat)
    table['lon'] = table.fips_code.map(zones.lon)
    picked = table.sample(rows, random_state=17).sort_values(['fips_code', 'timestamp'])
    frame = picked[['fips_code', 'timestamp', *features]].reset_index(drop=True)
    frame['timestamp'] = frame.timestamp.astype(str)
    return frame


def main(gold):
    fits = json.loads((JOB5 / 'fits.json').read_text(encoding='utf-8'))[NAME]
    job5 = json.loads((JOB5 / 'summary.json').read_text(encoding='utf-8'))
    calibrator = json.loads((JOB6 / 'calibrator.json').read_text(encoding='utf-8'))
    job6 = json.loads((JOB6 / 'summary.json').read_text(encoding='utf-8'))
    metrics = pd.read_csv(JOB5 / 'metrics.csv')
    metrics = metrics[metrics.model == NAME].drop(columns=['model', 'train_rows', 'threshold'])
    assert calibrator['model'] == NAME and np.isclose(job6['threshold'], fits['threshold'])

    source = JOB5 / 'models' / f'{NAME}.ubj'
    full = xgb.Booster()
    full.load_model(str(source))
    best = fits['best_iteration']
    assert int(full.attr('best_iteration')) == best and list(full.feature_names) == fits['features']
    frozen = full[: best + 1]
    frozen.set_attr(best_iteration=str(best))
    OUT.mkdir(parents=True, exist_ok=True)
    model_file = OUT / f'{NAME}.ubj'
    frozen.save_model(str(model_file))

    reference = reference_rows(gold, fits['features'])
    X = reference[fits['features']].to_numpy(np.float32)
    expected = full.inplace_predict(X, iteration_range=(0, best + 1))
    reloaded = xgb.Booster()
    reloaded.load_model(str(model_file))
    assert np.array_equal(reloaded.inplace_predict(X), expected), 'cut booster must score exactly like the original'

    metadata = {
        'model_name': NAME, 'model_file': model_file.name, 'model_sha256': sha256(model_file),
        'frozen_on': date.today().isoformat(), 'trees': best + 1, 'best_iteration': best,
        'task': 'Will this county outage escalate within 3 hours? Positive when the maximum customers out over the '
                'next 12 fifteen-minute slots is at least current + max(200, 0.5 x current).',
        'features': fits['features'],
        'missing_values': 'NaN is allowed in every feature except ' + ', '.join(
            ['customers_out_t', 'local_hour', 'local_weekday', 'local_month', 'lat', 'lon'])
                          + '; XGBoost routes NaN down the branch learned in training.',
        'threshold': fits['threshold'],
        'threshold_rule': 'raw score at 50% recall on the Q4 2020 tuning block (seen counties); alert = raw >= threshold',
        'calibration': {'method': 'isotonic regression, applied as linear interpolation between thresholds (np.interp)',
                        'fitted_on': calibrator['fitted_on'], 'rows': calibrator['rows'],
                        'x_thresholds': calibrator['x_thresholds'], 'y_thresholds': calibrator['y_thresholds']},
        'params': job5['params'],
        'training': {
            'rows': fits['train_rows'], 'years': '2018-2020, anchors before 2020-10-01 minus the 3-hour horizon',
            'tuning_block': '2020-10-01 to 2020-12-31 (early stopping, threshold, calibration)',
            'held_out_states': {'NY': 36, 'IA': 19, 'MS': 28, 'ID': 16},
            'held_out_counties': 'hashed 5% of counties in the other states', 'fit_seconds': fits['fit_seconds'],
            'device': job5['runtime']['device'], 'kaggle_kernel': 'amrhany06/gridrescue-job5-context-training (v6)',
            'bundle_sha256': job5['runtime']['bundle_sha256'],
            'context_build_bundle_sha256': job5['runtime']['job5a_bundle_sha256'],
            'source_model_sha256': sha256(source)},
        'data_sources': {
            'outages': 'EAGLE-I county outages, Figshare article 24237376 v4',
            'customers': 'EAGLE-I MCC.csv (Figshare file 42547708)',
            'adjacency': 'US Census county_adjacency2010.txt and county_adjacency2023.txt',
            'station_weather': 'NOAA ISD-Lite (AWS open data), nearest station within 150 km, hour ending >= 30 min '
                               'before the anchor',
            'warnings': 'Iowa Environmental Mesonet NWS VTEC archive, active at the anchor time; NWS zone-county '
                        'correlation files bp10nv20, bp30mr21, bp22mr22'},
        'results': {
            'tuning_ap_q4_2020': fits['tuning_aucpr'],
            'validation_2021': metrics.set_index('group').to_dict('index'),
            'calibration_2021': {k: job6[k] for k in ('brier_raw', 'brier_calibrated', 'ece_raw', 'ece_calibrated')},
            'ranked_alerts_2021': job6['ranked_alerts'], 'top_per_slot_2021': job6['top_per_slot'],
            'test_2022': 'not yet run: 2022+ stays sealed until the one-time final test'},
        'versions': {'xgboost_trained': job5['runtime']['xgboost'], 'python_trained': job5['runtime']['python'],
                     'xgboost_frozen': xgb.__version__, 'xgboost_supported': '>=2.0 (UBJSON model format)'},
    }
    (OUT / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=float) + '\n', encoding='utf-8')

    reference['expected_raw_score'] = expected.astype(np.float64)
    reference.to_csv(OUT / 'reference_rows.csv', index=False, float_format='%.9g')
    # The CSV round trip must not change any score: float32 values survive %.9g exactly.
    model = FinalModel.load(OUT)
    check = pd.read_csv(OUT / 'reference_rows.csv', dtype={'fips_code': str})
    assert np.array_equal(model.score(check).astype(np.float32), check.expected_raw_score.to_numpy(np.float32)),         'CSV round trip changed scores'
    print(f'Frozen {NAME}: {best + 1} trees, sha256 {metadata["model_sha256"][:12]}, '
          f'{len(reference)} reference rows, scores {expected.min():.4f}-{expected.max():.4f}')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
