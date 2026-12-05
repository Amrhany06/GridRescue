"""Job 2: national XGBoost baseline (no weather) with held-out states, a data-size curve and ablations.

Protocol (frozen before any score is seen):
* Training years 2018-2020. Rows from the four held-out states (NY, IA, MS, ID) and from 5% of the remaining
  counties (deterministic hash) are never used for fitting, early stopping or thresholds.
* Fit pool: anchors whose 3-hour label horizon ends before 2020-10-01. Tuning set: anchors from 2020-10-01 on
  (Q4 2020), used only for early stopping and the operating threshold.
* Data-size curve: nested whole county-day samples (same hash order) of 1M, 3M, 10M, 20M rows and the full pool.
* Ablations at 10M rows: UTC instead of local calendar, without change counts, without county coordinates.
* Evaluation: every eligible 2021 row, reported overall, for seen counties, unseen counties in seen states,
  all unseen states and each unseen state. 2022 and later are never read.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from sklearn.metrics import average_precision_score, roc_auc_score

from .context import HISTORY as CX_HISTORY, NEIGHBOURS as CX_NEIGHBOURS, SHARE as CX_SHARE
from .weather import STATION as WX_STATION, WARN as WX_WARN

HELD_OUT_STATES = {36: 'New York', 19: 'Iowa', 28: 'Mississippi', 16: 'Idaho'}
HELD_OUT_COUNTY_FRACTION = 0.05
TUNING_START = int(pd.Timestamp('2020-10-01', tz='UTC').timestamp())
HORIZON = 3 * 3600
TUNING_MAX_ROWS = 3_000_000
SIZES = [1_000_000, 3_000_000, 10_000_000, 20_000_000, None]
ABLATION_SIZE = 10_000_000
RECALL_TARGET = 0.5
PILOT_20 = {'06037', '06073', '06071', '06065', '12086', '12011', '12099', '12103', '48201', '48439', '48113',
            '48339', '42101', '42091', '42017', '42029', '36047', '36081', '36103', '36059'}

CORE = ['customers_out_t', 'lag_15m', 'lag_60m', 'delta_60m', 'rolling_mean_60m', 'rolling_variance_60m',
        'history_slots_60m', 'lag_15m_missing', 'lag_60m_missing', 'delta_60m_missing',
        'lag_120m', 'lag_180m', 'delta_180m', 'rolling_max_180m', 'reporting_coverage_180m', 'trend_30m',
        'relative_growth_180m', 'lag_120m_missing', 'lag_180m_missing', 'trend_30m_missing',
        'relative_growth_180m_missing']
LOCAL = ['local_hour', 'local_weekday', 'local_month']
UTC = ['hour_utc', 'weekday_utc', 'month_utc']
CHANGE = ['n_changes_180m', 'n_increases_180m', 'n_change_pairs_180m']
GEO = ['lat', 'lon']
COLUMNS = CORE + LOCAL + UTC + CHANGE + GEO + WX_STATION + WX_WARN + CX_HISTORY + CX_SHARE + CX_NEIGHBOURS
WEATHER = CORE + LOCAL + CHANGE + GEO + WX_STATION + WX_WARN
VARIANTS = {
    'main': CORE + LOCAL + CHANGE + GEO,
    'utc_calendar': CORE + UTC + CHANGE + GEO,
    'no_change_counts': CORE + LOCAL + GEO,
    'no_coordinates': CORE + LOCAL + CHANGE,
    'weather': CORE + LOCAL + CHANGE + GEO + WX_STATION + WX_WARN,
    'station_weather': CORE + LOCAL + CHANGE + GEO + WX_STATION,
    'nws_warnings': CORE + LOCAL + CHANGE + GEO + WX_WARN,
    'context': WEATHER + CX_HISTORY + CX_SHARE + CX_NEIGHBOURS,
    'weather_history': WEATHER + CX_HISTORY,
    'weather_share': WEATHER + CX_SHARE,
    'weather_neighbours': WEATHER + CX_NEIGHBOURS,
}
# Job 3 (weather) compares variants on identical rows; Job 2 runs are rebuilt from SIZES and the ablations.
WEATHER_RUNS = [('main', 10_000_000), ('weather', 10_000_000), ('station_weather', 10_000_000),
                ('nws_warnings', 10_000_000), ('main', None), ('weather', None)]
# Job 5 adds outage context to the weather model; adoption is judged on the Q4 2020 tuning block, not on 2021.
CONTEXT_RUNS = [('weather', 10_000_000), ('context', 10_000_000), ('weather_history', 10_000_000),
                ('weather_share', 10_000_000), ('weather_neighbours', 10_000_000), ('context', None), ('weather', None)]
# The 10M comparison above finished twice with identical results (Job 5b v2 and v4 logs); the final run fits only the
# two full-pool models, building their training matrices in GPU memory.
CONTEXT_FULL_RUNS = [('context', None), ('weather', None)]
PARAMS = {'objective': 'binary:logistic', 'eval_metric': 'aucpr', 'tree_method': 'hist', 'max_depth': 8,
          'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 20,
          'reg_lambda': 1.0, 'max_bin': 256, 'seed': 17}
ROUNDS, PATIENCE = 3000, 100


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def uniform_hash(keys):
    """Deterministic splitmix64 hash of int64 keys to floats in [0, 1)."""
    z = keys.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over='ignore'):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def county_roles(fips):
    """0 = seen county, 1 = held-out county in a seen state, 2 = held-out state."""
    state = fips // 1000
    role = np.where(uniform_hash(fips.astype(np.int64) * 7919 + 17) < HELD_OUT_COUNTY_FRACTION, 1, 0)
    return np.where(np.isin(state, list(HELD_OUT_STATES)), 2, role).astype(np.int8)


def load(gold, zones, split):
    """Stream one split into float32 features plus row metadata, keeping only rows the protocol can use."""
    dataset = ds.dataset(str(gold), format='parquet', partitioning='hive')
    present = set(dataset.schema.names)
    wanted = [c for c in COLUMNS if c not in GEO and c in present]
    coords = zones.set_index(zones.fips_code.astype(int))[['lat', 'lon']].astype('float32')
    parts = {k: [] for k in ('X', 'y', 'fips', 'epoch')}
    scanner = dataset.scanner(columns=['fips_code', 'timestamp', 'candidate_y', *wanted],
                              filter=ds.field('split') == split, batch_size=1 << 21)
    for batch in scanner.to_batches():
        if batch.num_rows == 0:
            continue
        fips = pc.cast(batch.column('fips_code'), pa.int32()).to_numpy()
        epoch = batch.column('timestamp').to_numpy(zero_copy_only=False).astype('datetime64[s]').astype(np.int64)
        keep = np.ones(len(fips), bool)
        if split == 'train':
            keep = (county_roles(fips) == 0) & ((epoch >= TUNING_START) | (epoch + HORIZON < TUNING_START))
        if not keep.any():
            continue
        X = np.empty((int(keep.sum()), len(COLUMNS)), np.float32)
        for j, name in enumerate(COLUMNS):
            if name in GEO:
                X[:, j] = coords[name].reindex(fips[keep]).to_numpy()
            elif name not in present:
                X[:, j] = np.nan
            else:
                X[:, j] = batch.column(name).to_numpy(zero_copy_only=False)[keep]
        parts['X'].append(X)
        parts['y'].append(batch.column('candidate_y').to_numpy(zero_copy_only=False)[keep].astype(np.int8))
        parts['fips'].append(fips[keep])
        parts['epoch'].append(epoch[keep])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    log(f'Loaded {split}: {len(out["y"]):,} rows, {out["y"].mean():.4f} positive')
    return out


def precision_at_recall(y, score, target):
    order = np.argsort(-score, kind='stable')
    hits = np.cumsum(y[order])
    index = int(np.searchsorted(hits, target * hits[-1]))
    return float(hits[index] / (index + 1)), float(score[order][index])


def metrics(y, score, threshold):
    flag = score >= threshold
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    positives = int(y.sum())
    result = {'rows': int(len(y)), 'positives': positives, 'prevalence': positives / len(y)}
    if 0 < positives < len(y):
        ap = float(average_precision_score(y, score))
        result.update(ap=ap, ap_lift=ap / result['prevalence'], roc_auc=float(roc_auc_score(y, score)),
                      precision_at_recall_50=precision_at_recall(y, score, .5)[0])
    result.update(precision=tp / max(tp + fp, 1), recall=tp / max(positives, 1), fp_per_1000=1000 * fp / len(y))
    return result


def groups(fips, X=None):
    role = county_roles(fips)
    state = fips // 1000
    named = {'all': np.ones(len(fips), bool), 'seen_counties': role == 0, 'unseen_counties_seen_states': role == 1,
             'unseen_states': role == 2}
    named.update({f'unseen_state_{name.replace(" ", "_")}': state == code for code, name in HELD_OUT_STATES.items()})
    named['pilot_20_reference'] = np.isin(fips, [int(c) for c in PILOT_20])
    if X is not None and not np.isnan(X[:, COLUMNS.index('warn_count')]).all():
        warned = X[:, COLUMNS.index('warn_count')] > 0
        named['nws_warning_active'], named['no_nws_warning'] = warned, ~warned
    return {name: mask for name, mask in named.items() if mask.any()}


def lookup_cells(X, rows=slice(None)):
    hour = X[rows, COLUMNS.index('local_hour')]
    severity = np.digitize(X[rows, COLUMNS.index('customers_out_t')], [50, 200, 400, 1000])
    delta = X[rows, COLUMNS.index('delta_60m')]
    sign = np.where(np.isnan(delta), 3, np.sign(np.nan_to_num(delta)) + 1)
    return (np.nan_to_num(hour, nan=99) * 100 + severity * 10 + sign).astype(np.int64)


def lookup_baseline(data, rows, *targets):
    """Training-only positive rate by local hour x severity band x sign of 60-minute change (smoothed)."""
    y = data['y'][rows]
    prior = y.mean()
    table = pd.DataFrame({'cell': lookup_cells(data['X'], rows), 'y': y}).groupby('cell').y.agg(['sum', 'count'])
    rate = (table['sum'] + 20 * prior) / (table['count'] + 20)
    return [pd.Series(lookup_cells(t['X'])).map(rate).fillna(prior).to_numpy() for t in targets]


def device_array(device):
    """On CUDA, hand XGBoost CuPy batches so the quantile matrix is built in GPU memory, not host RAM."""
    if device == 'cuda':
        try:
            import cupy

            return cupy.asarray
        except ImportError:
            log('CuPy not available; building the training matrix in host memory')
    return lambda values: values


def fit(xgb, data, rows, tuning, columns, device, chunk=2_000_000):
    started = time.time()
    index = [COLUMNS.index(c) for c in columns]
    to_device = device_array(device)

    class Batches(xgb.DataIter):
        """Feed training rows in chunks so the full-pool feature copy never has to fit in host RAM at once."""

        def __init__(self):
            self.start = 0
            super().__init__()

        def next(self, input_data):
            if self.start >= len(rows):
                return False
            part = rows[self.start:self.start + chunk]
            input_data(data=to_device(data['X'][np.ix_(part, index)]), label=to_device(data['y'][part]),
                       feature_names=columns)
            self.start += chunk
            return True

        def reset(self):
            self.start = 0

    train = xgb.QuantileDMatrix(Batches(), max_bin=PARAMS['max_bin'])
    valid = xgb.QuantileDMatrix(tuning['X'][:, index], tuning['y'], ref=train, feature_names=columns)
    booster = xgb.train({**PARAMS, 'device': device}, train, ROUNDS, evals=[(valid, 'tuning')],
                        early_stopping_rounds=PATIENCE, verbose_eval=100)
    del train, valid
    return booster, {'best_iteration': int(booster.best_iteration), 'tuning_aucpr': float(booster.best_score),
                     'fit_seconds': round(time.time() - started, 1)}


def predict(booster, X, columns, chunk=2_000_000):
    index = [COLUMNS.index(c) for c in columns]
    rounds = (0, booster.best_iteration + 1)
    return np.concatenate([booster.inplace_predict(X[i:i + chunk][:, index], iteration_range=rounds)
                           for i in range(0, len(X), chunk)]).astype(np.float64)


def run(national, out, device='cuda', sizes=SIZES, ablation_size=ABLATION_SIZE, runs=None, gold=None, spill=None):
    import xgboost as xgb

    out.mkdir(parents=True, exist_ok=True)
    (out / 'models').mkdir(exist_ok=True)
    zones = pd.read_csv(national / 'county_time_zones.csv', dtype={'fips_code': str})
    gold = gold or national / 'gold'
    data = load(gold, zones, 'train')
    tuning_mask = data['epoch'] >= TUNING_START
    county_day = uniform_hash(data['fips'].astype(np.int64) * 100_000 + data['epoch'] // 86_400)
    tuning_rows = np.flatnonzero(tuning_mask)
    tuning_rows = tuning_rows[np.argsort(county_day[tuning_rows], kind='stable')[:TUNING_MAX_ROWS]]
    tuning = {k: v[tuning_rows] for k, v in data.items()}
    pool = np.flatnonzero(~tuning_mask)
    pool = pool[np.argsort(county_day[pool], kind='stable')]
    del county_day
    log(f'Fit pool {len(pool):,} rows; tuning {len(tuning_rows):,} rows (Q4 2020)')
    evaluation = load(gold, zones, 'validation')
    if spill:
        # Keep the 2021 matrix on local disk (read sequentially in chunks) so full-pool fits have host RAM to spare.
        spill.mkdir(parents=True, exist_ok=True)
        np.save(spill / 'evaluation_X.npy', evaluation['X'])
        evaluation['X'] = np.load(spill / 'evaluation_X.npy', mmap_mode='r')
    named = groups(evaluation['fips'], evaluation['X'])
    ablations = ['utc_calendar', 'no_change_counts', 'no_coordinates']
    runs = runs or [('main', n) for n in sizes] + [(v, ablation_size) for v in ablations]
    records, fits = [], {}
    baseline, tuning_baseline = lookup_baseline(data, pool, evaluation, tuning)
    threshold = precision_at_recall(tuning['y'], tuning_baseline, RECALL_TARGET)[1]
    for group, mask in named.items():
        records.append({'model': 'lookup_hour_severity_change', 'train_rows': len(pool), 'group': group,
                        'threshold': threshold, **metrics(evaluation['y'][mask], baseline[mask], threshold)})
    for variant, size in runs:
        rows = pool[:size] if size else pool
        name = f'{variant}_{len(rows) / 1e6:g}M' if size else f'{variant}_all'
        if size and size > len(pool):
            log(f'Skipping {name}: pool has only {len(pool):,} rows')
            continue
        log(f'Fitting {name} on {len(rows):,} rows ({data["y"][rows].mean():.4f} positive)')
        columns = VARIANTS[variant]
        booster, info = fit(xgb, data, rows, tuning, columns, device)
        booster.save_model(str(out / 'models' / f'{name}.ubj'))
        threshold = precision_at_recall(tuning['y'], predict(booster, tuning['X'], columns), RECALL_TARGET)[1]
        score = predict(booster, evaluation['X'], columns)
        fits[name] = {**info, 'variant': variant, 'train_rows': int(len(rows)), 'threshold': threshold,
                      'features': columns}
        for group, mask in named.items():
            records.append({'model': name, 'train_rows': int(len(rows)), 'group': group, 'threshold': threshold,
                            **metrics(evaluation['y'][mask], score[mask], threshold)})
        frame = pd.DataFrame(records)
        frame.to_csv(out / 'metrics.csv', index=False)
        (out / 'fits.json').write_text(json.dumps(fits, indent=2), encoding='utf-8')
        overall = frame[(frame.model == name) & (frame.group == 'all')].iloc[0]
        unseen = frame[(frame.model == name) & (frame.group == 'unseen_states')].iloc[0]
        log(f'{name}: 2021 AP {overall.ap:.4f} (lift {overall.ap_lift:.2f}), unseen states AP {unseen.ap:.4f}, '
            f'{info["best_iteration"]} rounds, {info["fit_seconds"]:.0f}s')
        if size is None:
            importance = booster.get_score(importance_type='gain')
            pd.Series(importance).sort_values(ascending=False).to_csv(out / f'importance_{name}.csv')
            pd.DataFrame({'fips_code': evaluation['fips'], 'epoch': evaluation['epoch'], 'y': evaluation['y'],
                          'score': score.astype(np.float32)}).to_parquet(out / f'predictions_2021_{name}.parquet')
    summary = {'protocol': __doc__, 'held_out_states': HELD_OUT_STATES, 'fit_pool_rows': int(len(pool)),
               'tuning_rows': int(len(tuning_rows)), 'evaluation_rows': int(len(evaluation['y'])),
               'evaluation_prevalence': float(evaluation['y'].mean()), 'params': PARAMS, 'device': device,
               'runs': [[v, n] for v, n in runs], 'gold': str(gold), 'fits': fits}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary
