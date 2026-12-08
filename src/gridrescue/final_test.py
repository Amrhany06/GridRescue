"""Job 8: the one-time 2022 test of the frozen model (approved by the project owner on 8 December 2026).

Protocol (fixed before 2022 is read; nothing is tuned, refitted or re-thresholded afterwards):
* Data: EAGLE-I 2021 and 2022 rebuilt with the unchanged Spark pipeline (2021 supplies the history behind early
  2022 anchors), the same county -> weather-station map as training, NWS warnings for 2021-2022 and the same
  outage-context code. 2022 anchors whose 3-hour window crosses into 2023 are purged by the pipeline.
* Parity gate (before any 2022 row is scored): the rebuilt 2021 rows from 1 March 2021 (well past the 24-hour
  history start-up) must match the Job 5a 2021 rows key for key, and the frozen model's AP on both must agree to
  0.002. If the gate fails, the job stops without scoring 2022, so the test is not used up.
* Model: Job 5b `context_all` (= models/final), its early-stopping round, its Q4 2020 alert threshold and the Job 6
  isotonic calibrator, all frozen. Reference models are scored on the same rows for context only: the history-only
  model (Job 3b `main_all`), the weather model (Job 5b `weather_all`) and the lookup rule rebuilt from 2018-2020.
* Reported on 2022: AP, ROC-AUC, accuracy, precision, recall, F1 and confusion counts by group (held-out states and
  counties, NWS warnings), by month, by outage size, ranked alerts, and calibration (raw and calibrated), next to
  the 2021 figures of the same model.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score

from . import national_train as nt
from . import reliability

PARITY_FROM = int(pd.Timestamp('2021-03-01', tz='UTC').timestamp())
PARITY_AP_TOLERANCE = 0.002
PARITY_KEY_SHARE = 0.99


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def keys(fips, epoch):
    return fips.astype(np.int64) * 10_000_000_000 + epoch.astype(np.int64)


def full_metrics(y, score, threshold):
    result = nt.metrics(y, score, threshold)
    flag = score >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    result.update(accuracy=float((flag == (y == 1)).mean()), f1=float(f1_score(y, flag, zero_division=0)),
                  tp=tp, fp=fp, fn=fn, tn=int(len(y) - tp - fp - fn))
    return result


def parity(rebuilt, original, booster, columns, iteration):
    """Compare rebuilt and original 2021 rows from 1 March; return the report and whether the gate passed."""
    late_new, late_old = rebuilt['epoch'] >= PARITY_FROM, original['epoch'] >= PARITY_FROM
    new_keys, old_keys = keys(rebuilt['fips'], rebuilt['epoch'])[late_new], keys(original['fips'],
                                                                                 original['epoch'])[late_old]
    common, new_at, old_at = np.intersect1d(new_keys, old_keys, assume_unique=True, return_indices=True)
    share = len(common) / max(len(old_keys), 1)
    index = [nt.COLUMNS.index(c) for c in columns]
    new_rows, old_rows = np.flatnonzero(late_new)[new_at], np.flatnonzero(late_old)[old_at]
    sample = np.sort(np.argsort(nt.uniform_hash(common))[:1_000_000])
    A, B = rebuilt['X'][new_rows[sample]][:, index], original['X'][old_rows[sample]][:, index]
    equal = (A == B) | (np.isnan(A) & np.isnan(B))
    columns_equal = dict(zip(columns, equal.mean(axis=0).round(6).tolist()))
    ap_new = float(average_precision_score(rebuilt['y'][late_new],
                                           nt.predict(booster, rebuilt['X'][late_new], columns)[:]))
    ap_old = float(average_precision_score(original['y'][late_old],
                                           nt.predict(booster, original['X'][late_old], columns)[:]))
    labels_equal = float((rebuilt['y'][new_rows] == original['y'][old_rows]).mean())
    report = {'from': '2021-03-01', 'rows_rebuilt': int(late_new.sum()), 'rows_original': int(late_old.sum()),
              'key_match_share': share, 'labels_equal_share': labels_equal, 'ap_rebuilt': ap_new,
              'ap_original': ap_old, 'ap_difference': ap_new - ap_old,
              'rows_fully_equal_share': float(equal.all(axis=1).mean()), 'column_equal_share': columns_equal}
    passed = share >= PARITY_KEY_SHARE and abs(ap_new - ap_old) <= PARITY_AP_TOLERANCE and labels_equal >= 0.999
    report['passed'] = bool(passed)
    return report, passed


def lookup_rule(old_gold, test):
    """Rebuild the Job 2 lookup baseline from 2018-2020 seen-county rows (only the three columns it uses)."""
    table = ds.dataset(str(old_gold), format='parquet', partitioning='hive').to_table(
        columns=['fips_code', 'timestamp', 'candidate_y', 'local_hour', 'customers_out_t', 'delta_60m'],
        filter=ds.field('split') == 'train').to_pandas()
    fips = table.fips_code.astype(int).to_numpy()
    epoch = table.timestamp.to_numpy().astype('datetime64[s]').astype(np.int64)
    keep = (nt.county_roles(fips) == 0) & (epoch + nt.HORIZON < nt.TUNING_START)
    tune = (nt.county_roles(fips) == 0) & (epoch >= nt.TUNING_START)

    def frame(mask):
        X = np.full((int(mask.sum()), len(nt.COLUMNS)), np.nan, np.float32)
        for name in ('local_hour', 'customers_out_t', 'delta_60m'):
            X[:, nt.COLUMNS.index(name)] = table[name].to_numpy(dtype=np.float32, na_value=np.nan)[mask]
        return {'X': X, 'y': table.candidate_y.to_numpy()[mask].astype(np.int8), 'fips': fips[mask],
                'epoch': epoch[mask]}

    fit, tuning = frame(keep), frame(tune)
    county_day = nt.uniform_hash(tuning['fips'].astype(np.int64) * 100_000 + tuning['epoch'] // 86_400)
    pick = np.argsort(county_day, kind='stable')[:nt.TUNING_MAX_ROWS]
    tuning = {k: v[pick] for k, v in tuning.items()}
    score, tuning_score = nt.lookup_baseline(fit, slice(None), test, tuning)
    threshold = nt.precision_at_recall(tuning['y'], tuning_score, nt.RECALL_TARGET)[1]
    return score, threshold


def run(national, gold22, old_gold, training, calibrator_path, references, out):
    """references: {name: (model .ubj path, fits dict)} scored on 2022 for context; never used to choose anything."""
    import xgboost as xgb

    out.mkdir(parents=True, exist_ok=True)
    fits = json.loads((training / 'fits.json').read_text(encoding='utf-8'))['context_all']
    columns, threshold, iteration = fits['features'], fits['threshold'], fits['best_iteration'] + 1
    booster = xgb.Booster()
    booster.load_model(str(training / 'models' / 'context_all.ubj'))
    booster.set_param({'device': 'cpu'})
    zones = pd.read_csv(national / 'county_time_zones.csv', dtype={'fips_code': str})

    rebuilt, original = nt.load(gold22, zones, 'validation'), nt.load(old_gold, zones, 'validation')
    report, passed = parity(rebuilt, original, booster, columns, iteration)
    (out / 'parity_2021.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    log(f'Parity on 2021 (from March): {json.dumps({k: v for k, v in report.items() if k != "column_equal_share"})}')
    del rebuilt, original
    if not passed:
        raise SystemExit('Parity gate FAILED: 2022 was not scored, so the one-time test is still unused')

    test = nt.load(gold22, zones, 'test')
    y, fips, epoch, X = test['y'], test['fips'], test['epoch'], test['X']
    log(f'2022 test rows: {len(y):,}, positive rate {y.mean():.4f}, counties {len(np.unique(fips)):,}')
    score = nt.predict(booster, X, columns)
    named = nt.groups(fips, X)
    month = pd.to_datetime(epoch, unit='s', utc=True).month.to_numpy()
    named.update({f'month_{m:02d}': month == m for m in range(1, 13) if (month == m).any()})
    records = [{'model': 'context_all (frozen)', 'group': g, 'threshold': threshold,
                **full_metrics(y[m], score[m], threshold)} for g, m in named.items() if 0 < y[m].sum() < m.sum()]
    pd.DataFrame({'fips_code': fips, 'epoch': epoch, 'y': y, 'score': score.astype(np.float32)}).to_parquet(
        out / 'predictions_2022_context_all.parquet')

    reference_scores = {}
    for name, (path, info) in references.items():
        other = xgb.Booster()
        other.load_model(str(path))
        other.set_param({'device': 'cpu'})
        reference_scores[name] = (nt.predict(other, X, info['features']), info['threshold'])
    reference_scores['lookup rule'] = lookup_rule(old_gold, test)
    for name, (other_score, other_threshold) in reference_scores.items():
        for group in ('all', 'unseen_states', 'nws_warning_active'):
            if group in named:
                m = named[group]
                records.append({'model': name, 'group': group, 'threshold': other_threshold,
                                **full_metrics(y[m], other_score[m], other_threshold)})
    metrics = pd.DataFrame(records)
    metrics.to_csv(out / 'metrics_2022.csv', index=False)

    calibration = json.loads(calibrator_path.read_text(encoding='utf-8'))
    calibrated = np.interp(score, calibration['x_thresholds'], calibration['y_thresholds'])
    tables = []
    for label, p in (('raw', score), ('calibrated', calibrated)):
        table, ece = reliability.reliability_table(y, p)
        table.insert(0, 'scores', label)
        tables.append((table, ece, float(brier_score_loss(y, p))))
    pd.concat([t for t, _, _ in tables]).to_csv(out / 'reliability_2022.csv', index=False)
    ranked = reliability.ranked_alerts(y, score)
    ranked.to_csv(out / 'ranked_alerts_2022.csv', index=False)
    per_slot = reliability.per_slot_top(epoch, y, score)
    per_slot.to_csv(out / 'top_per_slot_2022.csv', index=False)
    sizes = reliability.size_groups(pd.DataFrame({'fips': fips, 'y': y, 'score': score,
                                                  'customers_out_t': X[:, nt.COLUMNS.index('customers_out_t')]}),
                                    threshold)
    sizes.to_csv(out / 'size_groups_2022.csv', index=False)

    reference_2021 = pd.read_csv(training / 'metrics.csv')
    reference_2021 = reference_2021[reference_2021.model == 'context_all'].set_index('group')
    overall = metrics[(metrics.model == 'context_all (frozen)') & (metrics.group == 'all')].iloc[0].to_dict()
    side_by_side = {}
    for group in ('all', 'unseen_states', 'unseen_counties_seen_states', 'nws_warning_active'):
        row = metrics[(metrics.model == 'context_all (frozen)') & (metrics.group == group)]
        if len(row) and group in reference_2021.index:
            side_by_side[group] = {'ap_2021': float(reference_2021.loc[group, 'ap']),
                                   'ap_2022': float(row.ap.iloc[0]),
                                   'prevalence_2021': float(reference_2021.loc[group, 'prevalence']),
                                   'prevalence_2022': float(row.prevalence.iloc[0])}
    summary = {'protocol': __doc__, 'threshold': threshold, 'iteration_range': [0, iteration],
               'parity_2021': {k: v for k, v in report.items() if k != 'column_equal_share'},
               'rows_2022': int(len(y)), 'prevalence_2022': float(y.mean()), 'overall_2022': overall,
               'side_by_side': side_by_side,
               'calibration_2022': {'ece_raw': tables[0][1], 'ece_calibrated': tables[1][1],
                                    'brier_raw': tables[0][2], 'brier_calibrated': tables[1][2]},
               'ranked_alerts_2022': ranked.to_dict('records'), 'top_per_slot_2022': per_slot.to_dict('records'),
               'references_2022': metrics[metrics.model != 'context_all (frozen)'][
                   ['model', 'group', 'ap', 'roc_auc', 'accuracy', 'precision', 'recall', 'f1']].to_dict('records')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
    return summary
