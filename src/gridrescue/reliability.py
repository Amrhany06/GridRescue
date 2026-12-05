"""Job 6: reliability and operating-point analysis of the chosen national model (no retraining of the classifier).

* Calibration: raw XGBoost scores are not assumed to be probabilities. An isotonic calibrator is fitted only on the
  model's scores for the Q4 2020 tuning block (the same rows used for early stopping and the alert threshold) and
  applied unchanged to 2021. Reported on 2021: reliability table (10 equal-count bins), Brier score and expected
  calibration error, raw versus calibrated. Calibration is monotone, so ranking metrics (AP, ROC-AUC) are unchanged.
* Ranked alerts: precision, recall and lift of the riskiest 0.1/0.5/1/5/10% of all 2021 rows, and of the top 5/10/25
  counties in each 15-minute slot (how a control room would read a live list).
* Outage-size groups: the same 2021 predictions scored separately by customers already out at the anchor
  (1-99, 100-499, 500-1,999, 2,000+, and 500+), overall and for the held-out states.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from . import national_train as nt

TOP_SHARES = [0.001, 0.005, 0.01, 0.05, 0.10]
TOP_PER_SLOT = [5, 10, 25]
SIZE_BANDS = [('1-99', 1, 100), ('100-499', 100, 500), ('500-1,999', 500, 2000), ('2,000+', 2000, np.inf),
              ('500+', 500, np.inf)]


def reliability_table(y, p, bins=10):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    band = np.clip(np.searchsorted(edges, p, side='right') - 1, 0, len(edges) - 2)
    table = (pd.DataFrame({'band': band, 'y': y, 'p': p}).groupby('band')
             .agg(rows=('y', 'size'), mean_predicted=('p', 'mean'), observed_rate=('y', 'mean')).reset_index())
    ece = float((table.rows * (table.mean_predicted - table.observed_rate).abs()).sum() / len(y))
    return table, ece


def ranked_alerts(y, p):
    order = np.argsort(-p, kind='stable')
    hits = np.cumsum(y[order])
    rows = []
    for share in TOP_SHARES:
        n = max(1, int(round(share * len(y))))
        precision = hits[n - 1] / n
        rows.append({'top_share': share, 'alerts': n, 'precision': float(precision),
                     'recall': float(hits[n - 1] / hits[-1]), 'lift': float(precision / y.mean()),
                     'score_cutoff': float(p[order][n - 1])})
    return pd.DataFrame(rows)


def per_slot_top(epoch, y, p):
    """Precision of the k riskiest counties in each 15-minute slot, pooled over all slots of the year."""
    frame = pd.DataFrame({'epoch': epoch, 'y': y, 'p': p})
    frame['rank'] = frame.groupby('epoch').p.rank(method='first', ascending=False)
    rows = []
    for k in TOP_PER_SLOT:
        top = frame[frame['rank'] <= k]
        rows.append({'top_k_per_slot': k, 'alerts': int(len(top)), 'precision': float(top.y.mean()),
                     'recall': float(top.y.sum() / frame.y.sum()), 'slots': int(frame.epoch.nunique())})
    return pd.DataFrame(rows)


def size_groups(frame, threshold):
    rows = []
    roles = nt.county_roles(frame.fips.to_numpy())
    for population, mask in (('all', np.ones(len(frame), bool)), ('unseen_states', roles == 2)):
        for name, low, high in SIZE_BANDS:
            part = mask & (frame.customers_out_t.to_numpy() >= low) & (frame.customers_out_t.to_numpy() < high)
            if part.sum() == 0:
                continue
            rows.append({'population': population, 'customers_out_band': name,
                         **nt.metrics(frame.y.to_numpy()[part], frame.score.to_numpy()[part], threshold)})
    return pd.DataFrame(rows)


def run(national, gold, training, name, out, device='cpu'):
    import xgboost as xgb

    out.mkdir(parents=True, exist_ok=True)
    fits = json.loads((training / 'fits.json').read_text(encoding='utf-8'))[name]
    booster = xgb.Booster()
    booster.load_model(str(training / 'models' / f'{name}.ubj'))
    booster.set_param({'device': device})
    columns, threshold = fits['features'], fits['threshold']
    zones = pd.read_csv(national / 'county_time_zones.csv', dtype={'fips_code': str})

    data = nt.load(gold, zones, 'train')
    tuning = data['epoch'] >= nt.TUNING_START
    tune_y = data['y'][tuning]
    tune_p = nt.predict(booster, data['X'][tuning], columns)
    del data
    calibrator = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0).fit(tune_p, tune_y)

    frame = pd.read_parquet(training / f'predictions_2021_{name}.parquet').rename(columns={'fips_code': 'fips'})
    frame['fips'] = frame.fips.astype(int)
    extra = ds.dataset(str(gold), format='parquet', partitioning='hive').to_table(
        columns=['fips_code', 'timestamp', 'customers_out_t'], filter=ds.field('split') == 'validation').to_pandas()
    extra['fips'] = extra.fips_code.astype(int)
    extra['epoch'] = extra.timestamp.to_numpy().astype('datetime64[s]').astype(np.int64)
    frame = frame.merge(extra[['fips', 'epoch', 'customers_out_t']], on=['fips', 'epoch'], how='left')
    assert frame.customers_out_t.notna().all(), 'every 2021 prediction must match a Gold row'
    y, raw = frame.y.to_numpy().astype(np.int8), frame.score.to_numpy().astype(np.float64)
    calibrated = calibrator.predict(raw)

    tables = {}
    for label, p in (('raw', raw), ('calibrated', calibrated)):
        table, ece = reliability_table(y, p)
        table.insert(0, 'scores', label)
        tables[label] = (table, ece, float(brier_score_loss(y, p)))
    pd.concat([t for t, _, _ in tables.values()]).to_csv(out / 'reliability_2021.csv', index=False)
    tune_table, tune_ece = reliability_table(tune_y, calibrator.predict(tune_p))
    tune_table.to_csv(out / 'reliability_q4_2020_calibrated.csv', index=False)
    ranked_alerts(y, raw).to_csv(out / 'ranked_alerts_2021.csv', index=False)
    per_slot_top(frame.epoch.to_numpy(), y, raw).to_csv(out / 'top_per_slot_2021.csv', index=False)
    groups = size_groups(frame, threshold)
    groups.to_csv(out / 'size_groups_2021.csv', index=False)
    (out / 'calibrator.json').write_text(json.dumps({
        'model': name, 'fitted_on': 'Q4 2020 tuning block (seen counties)', 'rows': int(len(tune_y)),
        'x_thresholds': calibrator.X_thresholds_.tolist(), 'y_thresholds': calibrator.y_thresholds_.tolist()}),
        encoding='utf-8')
    summary = {
        'protocol': __doc__, 'model': name, 'threshold': threshold, 'evaluation_rows': int(len(y)),
        'prevalence_2021': float(y.mean()),
        'brier_raw': tables['raw'][2], 'brier_calibrated': tables['calibrated'][2],
        'ece_raw': tables['raw'][1], 'ece_calibrated': tables['calibrated'][1], 'ece_q4_2020_calibrated': tune_ece,
        'ranked_alerts': ranked_alerts(y, raw).to_dict('records'),
        'top_per_slot': per_slot_top(frame.epoch.to_numpy(), y, raw).to_dict('records'),
        'size_groups': groups[['population', 'customers_out_band', 'rows', 'prevalence', 'ap', 'precision', 'recall',
                               'precision_at_recall_50']].to_dict('records')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
    return summary
