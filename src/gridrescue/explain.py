"""Job 7: explain the frozen national model and analyse where it fails, on 2021 only (2022+ stays sealed).

Protocol (fixed before any output is seen; the classifier is not retrained):
* Identity check: the Job 5b `context_all` booster is scored on every eligible 2021 row, using its early-stopping
  round, and must reproduce the 2021 AP that Job 5b reported (to 1e-4; Job 5b scored on GPU, this job on CPU) before anything else runs.
* SHAP: exact TreeSHAP contributions (XGBoost `pred_contribs`, log-odds scale) on a deterministic hashed sample of
  2021 rows. Reported as mean |SHAP| per feature and per feature family, for all rows, the held-out states, true
  escalations and non-escalations; binned dependence tables for the top features; and the five largest
  contributions behind example true alerts, false alarms and missed escalations.
* County-size check: `county_customers` takes one value per county, so the model could use it as a county ID. The
  mapping county -> customers is shuffled among counties of the same state (3 seeds) and the AP change is compared
  between counties seen in training and held-out counties and states. Memorisation would hurt seen counties far
  more than unseen ones; a genuine size effect hurts both alike.
* Error analysis: every 2021 row scored once, then AP, lift, accuracy, precision and recall at the frozen alert
  threshold by state, month, local hour, active NWS warning type and outage age, plus the weakest and strongest
  counties with enough escalations to measure.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from . import national_train as nt
from .context import HISTORY as CX_HISTORY, NEIGHBOURS as CX_NEIGHBOURS, SHARE as CX_SHARE
from .weather import STATION as WX_STATION, WARN as WX_WARN

NAME = 'context_all'
SHAP_ROWS = 100_000
PERMUTATION_SEEDS = (1, 2, 3)
PERMUTATION_SEEN_ROWS = 2_000_000
FAMILIES = {
    'Outage now and last 3 hours': nt.CORE, 'Local time and season': nt.LOCAL, 'Recent change counts': nt.CHANGE,
    'County location': nt.GEO, 'Station weather': WX_STATION, 'NWS warnings': WX_WARN,
    'Last 24 hours': CX_HISTORY, 'County size and share out': CX_SHARE, 'Neighbours and state': CX_NEIGHBOURS}
STATES = {1: 'AL', 2: 'AK', 4: 'AZ', 5: 'AR', 6: 'CA', 8: 'CO', 9: 'CT', 10: 'DE', 11: 'DC', 12: 'FL', 13: 'GA',
          15: 'HI', 16: 'ID', 17: 'IL', 18: 'IN', 19: 'IA', 20: 'KS', 21: 'KY', 22: 'LA', 23: 'ME', 24: 'MD',
          25: 'MA', 26: 'MI', 27: 'MN', 28: 'MS', 29: 'MO', 30: 'MT', 31: 'NE', 32: 'NV', 33: 'NH', 34: 'NJ',
          35: 'NM', 36: 'NY', 37: 'NC', 38: 'ND', 39: 'OH', 40: 'OK', 41: 'OR', 42: 'PA', 44: 'RI', 45: 'SC',
          46: 'SD', 47: 'TN', 48: 'TX', 49: 'UT', 50: 'VT', 51: 'VA', 53: 'WA', 54: 'WV', 55: 'WI', 56: 'WY',
          60: 'AS', 66: 'GU', 69: 'MP', 72: 'PR', 78: 'VI'}
EPISODE_BANDS = [('under 1 hour', 0, 60), ('1-6 hours', 60, 360), ('6-24 hours', 360, 1440),
                 ('over 24 hours', 1440, np.inf)]


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def family(feature):
    return next(name for name, members in FAMILIES.items() if feature in members)


def score_rows(booster, X, iteration, chunk=1_000_000):
    return np.concatenate([booster.inplace_predict(X[i:i + chunk], iteration_range=(0, iteration))
                           for i in range(0, len(X), chunk)]).astype(np.float64)


def shap_values(xgb, booster, X, columns, iteration, chunk=10_000):
    parts = []
    for i in range(0, len(X), chunk):
        matrix = xgb.DMatrix(X[i:i + chunk], feature_names=columns)
        parts.append(booster.predict(matrix, pred_contribs=True, iteration_range=(0, iteration)))
    return np.concatenate(parts)


def rates(y, score, threshold):
    """nt.metrics plus accuracy at the frozen threshold."""
    result = nt.metrics(y, score, threshold)
    result['accuracy'] = float(((score >= threshold) == (y == 1)).mean())
    return result


def grouped(y, score, threshold, keys, name, min_positives=1):
    rows = []
    for key in pd.unique(keys):
        mask = keys == key
        if y[mask].sum() >= min_positives and y[mask].sum() < mask.sum():
            rows.append({name: key, **rates(y[mask], score[mask], threshold)})
    return pd.DataFrame(rows)


def shap_tables(contribs, X, y, roles, columns):
    values = contribs[:, :-1]
    populations = {'all': np.ones(len(y), bool), 'unseen_states': roles == 2, 'escalated': y == 1,
                   'did_not_escalate': y == 0}
    table = pd.DataFrame({'feature': columns, 'family': [family(c) for c in columns]})
    for label, mask in populations.items():
        table[f'mean_abs_shap_{label}'] = np.abs(values[mask]).mean(axis=0)
    table['mean_shap_all'] = values.mean(axis=0)
    table['share_of_total'] = table.mean_abs_shap_all / table.mean_abs_shap_all.sum()
    table = table.sort_values('mean_abs_shap_all', ascending=False, ignore_index=True)
    table.insert(0, 'rank', np.arange(1, len(table) + 1))
    families = (table.drop(columns=['rank', 'feature']).groupby('family').sum()
                .sort_values('mean_abs_shap_all', ascending=False).reset_index())
    return table, families


def dependence(contribs, X, y, columns, features, bins=10):
    rows = []
    for feature in features:
        j = columns.index(feature)
        value, effect = X[:, j], contribs[:, j]
        present = ~np.isnan(value)
        if (~present).any():
            rows.append({'feature': feature, 'bin': 'missing', 'rows': int((~present).sum()), 'value_low': np.nan,
                         'value_high': np.nan, 'mean_shap': float(effect[~present].mean()),
                         'escalation_rate': float(y[~present].mean())})
        edges = np.unique(np.quantile(value[present], np.linspace(0, 1, bins + 1)))
        band = np.clip(np.searchsorted(edges, value[present], side='right') - 1, 0, max(len(edges) - 2, 0))
        for b in np.unique(band):
            part = band == b
            rows.append({'feature': feature, 'bin': int(b), 'rows': int(part.sum()),
                         'value_low': float(value[present][part].min()),
                         'value_high': float(value[present][part].max()),
                         'mean_shap': float(effect[present][part].mean()),
                         'escalation_rate': float(y[present][part].mean())})
    return pd.DataFrame(rows)


def examples(contribs, X, y, score, fips, epoch, columns, threshold, each=5, top=5):
    """Largest contributions behind the riskiest true alerts, riskiest false alarms and the most-missed escalations."""
    flag = score >= threshold
    cases = {'true_alert': np.flatnonzero(flag & (y == 1)), 'false_alarm': np.flatnonzero(flag & (y == 0)),
             'missed_escalation': np.flatnonzero(~flag & (y == 1))}
    order = {'true_alert': -score, 'false_alarm': -score, 'missed_escalation': score}
    rows = []
    for case, index in cases.items():
        for rank, i in enumerate(index[np.argsort(order[case][index], kind='stable')][:each]):
            strongest = np.argsort(-np.abs(contribs[i, :-1]), kind='stable')[:top]
            for j in strongest:
                rows.append({'case': case, 'example': rank + 1, 'fips': f'{int(fips[i]):05d}',
                             'time_utc': str(pd.Timestamp(int(epoch[i]), unit='s')), 'score': float(score[i]),
                             'escalated': int(y[i]), 'feature': columns[j], 'value': float(X[i, j]),
                             'shap': float(contribs[i, j])})
    return pd.DataFrame(rows)


def county_size_check(booster, X, y, fips, roles, columns, iteration, seen_rows=PERMUTATION_SEEN_ROWS):
    j = columns.index('county_customers')
    seen = np.flatnonzero(roles == 0)
    keep = np.sort(np.concatenate([seen[np.argsort(nt.uniform_hash(seen.astype(np.int64) + 99))[:seen_rows]],
                                   np.flatnonzero(roles != 0)]))
    Xs, ys, fs, rs = X[keep], y[keep], fips[keep], roles[keep]
    base = score_rows(booster, Xs, iteration)
    counties = pd.DataFrame({'fips': fs, 'customers': Xs[:, j]}).groupby('fips').customers.first()
    rows = []
    for seed in PERMUTATION_SEEDS:
        rng = np.random.default_rng(seed)
        shuffled = counties.copy()
        for _, members in counties.groupby(counties.index // 1000):
            shuffled[members.index] = rng.permutation(members.to_numpy())
        Xp = Xs.copy()
        Xp[:, j] = shuffled.reindex(fs).to_numpy()
        permuted = score_rows(booster, Xp, iteration)
        for label, mask in (('seen_counties', rs == 0), ('unseen_counties_seen_states', rs == 1),
                            ('unseen_states', rs == 2)):
            if not 0 < ys[mask].sum() < mask.sum():
                continue
            ap =float(average_precision_score(ys[mask], base[mask]))
            ap_shuffled = float(average_precision_score(ys[mask], permuted[mask]))
            rows.append({'seed': seed, 'group': label, 'rows': int(mask.sum()), 'ap': ap,
                         'ap_shuffled': ap_shuffled, 'ap_change': ap_shuffled - ap,
                         'relative_change': (ap_shuffled - ap) / ap})
        log(f'county-size shuffle seed {seed} done')
    detail = pd.DataFrame(rows)
    summary = detail.groupby('group', sort=False).agg(rows=('rows', 'first'), ap=('ap', 'first'),
                                                       ap_change_mean=('ap_change', 'mean'),
                                                       ap_change_sd=('ap_change', 'std'),
                                                       relative_change_mean=('relative_change', 'mean')).reset_index()
    return detail, summary


def run(national, gold, training, out, shap_rows=SHAP_ROWS, seen_rows=PERMUTATION_SEEN_ROWS, expected_ap=None,
        device='cpu'):
    import xgboost as xgb

    out.mkdir(parents=True, exist_ok=True)
    fits = json.loads((training / 'fits.json').read_text(encoding='utf-8'))[NAME]
    columns, threshold, iteration = fits['features'], fits['threshold'], fits['best_iteration'] + 1
    booster = xgb.Booster()
    booster.load_model(str(training / 'models' / f'{NAME}.ubj'))
    booster.set_param({'device': device})
    zones = pd.read_csv(national / 'county_time_zones.csv', dtype={'fips_code': str})
    data = nt.load(gold, zones, 'validation')
    index = [nt.COLUMNS.index(c) for c in columns]
    X = np.ascontiguousarray(data['X'][:, index])
    y, fips, epoch = data['y'], data['fips'], data['epoch']
    del data
    roles = nt.county_roles(fips)

    began = time.time()
    score = score_rows(booster, X, iteration)
    ap = float(average_precision_score(y, score))
    log(f'Scored {len(y):,} rows in {time.time() - began:.0f}s: AP {ap:.6f}')
    if expected_ap is not None and abs(ap - expected_ap) > 1e-4:
        raise SystemExit(f'2021 AP {ap} does not reproduce Job 5b ({expected_ap}); stopping')

    pick = np.sort(np.argsort(nt.uniform_hash(fips.astype(np.int64) * 1_000_003 + epoch // 900), kind='stable')
                   [:shap_rows])
    began = time.time()
    contribs = shap_values(xgb, booster, X[pick], columns, iteration)
    log(f'SHAP for {len(pick):,} rows in {time.time() - began:.0f}s')
    margin = np.log(score[pick] / (1 - score[pick]))
    additivity = float(np.abs(contribs.sum(axis=1) - margin).max())
    features, families = shap_tables(contribs, X[pick], y[pick], roles[pick], columns)
    features.to_csv(out / 'shap_features.csv', index=False)
    families.to_csv(out / 'shap_families.csv', index=False)
    dependence(contribs, X[pick], y[pick], columns, features.feature.head(10).tolist()).to_csv(
        out / 'shap_dependence.csv', index=False)
    examples(contribs, X[pick], y[pick], score[pick], fips[pick], epoch[pick], columns, threshold).to_csv(
        out / 'shap_examples.csv', index=False)

    began = time.time()
    detail, size_check = county_size_check(booster, X, y, fips, roles, columns, iteration, seen_rows)
    detail.to_csv(out / 'county_size_check_detail.csv', index=False)
    size_check.to_csv(out / 'county_size_check.csv', index=False)
    log(f'County-size check in {time.time() - began:.0f}s\n{size_check.to_string()}')

    state = fips // 1000
    errors = {
        'state': grouped(y, score, threshold, np.array([STATES.get(int(s), str(s)) for s in state]), 'state'),
        'month': grouped(y, score, threshold, X[:, columns.index('local_month')].astype(int), 'local_month'),
        'hour': grouped(y, score, threshold, X[:, columns.index('local_hour')].astype(int), 'local_hour'),
    }
    warn_rows = []
    for warning in [c for c in WX_WARN if c not in ('warn_count', 'warn_windtag_max')]:
        mask = X[:, columns.index(warning)] == 1
        if mask.sum() and 0 < y[mask].sum() < mask.sum():
            warn_rows.append({'warning_active': warning, **rates(y[mask], score[mask], threshold)})
    quiet = X[:, columns.index('warn_count')] == 0
    warn_rows.append({'warning_active': 'none', **rates(y[quiet], score[quiet], threshold)})
    errors['warning'] = pd.DataFrame(warn_rows)
    minutes = X[:, columns.index('episode_minutes')]
    band = np.full(len(y), 'unknown', dtype=object)
    for label, low, high in EPISODE_BANDS:
        band[(minutes >= low) & (minutes < high)] = label
    errors['outage_age'] = grouped(y, score, threshold, band, 'outage_age')
    counties = grouped(y, score, threshold, fips, 'fips', min_positives=100)
    counties = counties[counties.rows >= 2_000].copy()
    counties['fips'] = counties.fips.map(lambda f: f'{int(f):05d}')
    counties['role'] = nt.county_roles(counties.fips.astype(int).to_numpy())
    errors['county'] = counties.sort_values('ap_lift', ignore_index=True)
    for name, table in errors.items():
        table.to_csv(out / f'errors_by_{name}.csv', index=False)

    summary = {
        'protocol': __doc__, 'model': NAME, 'threshold': threshold, 'iteration_range': [0, iteration],
        'device': device, 'rows_2021': int(len(y)), 'ap_2021': ap, 'expected_ap': expected_ap,
        'shap_rows': int(len(pick)),
        'shap_additivity_max_error': additivity,
        'top_features': features.head(15)[['rank', 'feature', 'family', 'mean_abs_shap_all',
                                           'share_of_total']].to_dict('records'),
        'families': families[['family', 'mean_abs_shap_all', 'share_of_total']].to_dict('records'),
        'county_size_check': size_check.to_dict('records'),
        'weakest_states': errors['state'].sort_values('ap_lift').head(5)[['state', 'rows', 'ap',
                                                                          'ap_lift']].to_dict('records'),
        'strongest_states': errors['state'].sort_values('ap_lift').tail(5)[['state', 'rows', 'ap',
                                                                            'ap_lift']].to_dict('records'),
        'counties_measured': int(len(counties))}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
    return summary
