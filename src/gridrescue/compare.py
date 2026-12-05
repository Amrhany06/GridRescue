"""Job 4: fair three-model comparison (Task 3) on a national sample with the final feature set.

The first run (5 December 2026) used the weather features; the final run uses the frozen model's features
(weather + outage history + customer share + neighbouring counties), so the comparison matches the final model.

Protocol (fixed before any score is seen):
* Models: Logistic Regression (linear), Random Forest (bagged trees), XGBoost (boosted trees), each in a
  scikit-learn Pipeline. Learned preprocessing (median imputation with missing indicators, scaling for the linear
  model) is fitted inside each training fold only. XGBoost handles missing values natively.
* Data: the same seen-county, 2018-2020 training rows as Jobs 2-3 (held-out states and the hashed 5% of counties
  never enter), sampled as whole county-days by the same deterministic hash, so every model sees identical rows.
* Validation: expanding-window time-series CV with two folds (train 2018 -> validate 2019; train 2018-2019 ->
  validate 2020), purging training anchors whose 3-hour horizon reaches into the validation year. The main metric
  is average precision (AP), reported as mean +- SD over folds, with train AP to check over/underfitting.
* Tuning: each model's library defaults first (config 0), then a small documented grid; the best config per model
  is the one with the highest mean CV AP. The winner is the model with the highest tuned mean CV AP.
* Selection check on 2021: every model's best config is refitted on the sample before 2020-10-01, its alert
  threshold is set at 50% recall on the purged Q4 2020 sample rows, and it is scored once on all eligible 2021
  rows. 2022 and later are never read.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from . import national_train as nt

SAMPLE_ROWS = 1_500_000
FEATURES = nt.VARIANTS['context']
GRIDS = {
    'logistic_regression': [
        {}, {'C': 0.1}, {'C': 10.0}, {'class_weight': 'balanced'}],
    'random_forest': [
        {}, {'max_depth': 16, 'min_samples_leaf': 50}, {'max_depth': 24, 'min_samples_leaf': 20, 'max_features': 0.5},
        {'n_estimators': 300, 'max_depth': 20, 'min_samples_leaf': 20}],
    'xgboost': [
        {}, {'n_estimators': 600, 'learning_rate': 0.05, 'max_depth': 8, 'subsample': 0.8, 'colsample_bytree': 0.8,
             'min_child_weight': 20},
        {'n_estimators': 300, 'learning_rate': 0.1, 'max_depth': 10, 'min_child_weight': 50},
        {'n_estimators': 1000, 'learning_rate': 0.03, 'max_depth': 6, 'subsample': 0.8}],
}
FOLDS = [((2018,), 2019), ((2018, 2019), 2020)]


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def make(name, params, device='cpu'):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    impute = ('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))
    if name == 'logistic_regression':
        # max_iter is raised only so the default solver converges on 1M+ rows; everything else is default.
        return Pipeline([impute, ('scale', StandardScaler()),
                         ('model', LogisticRegression(max_iter=2000, random_state=17, **params))])
    if name == 'random_forest':
        return Pipeline([impute, ('model', RandomForestClassifier(n_jobs=-1, random_state=17, **params))])
    if name == 'xgboost':
        from xgboost import XGBClassifier

        return Pipeline([('model', XGBClassifier(tree_method='hist', device=device, random_state=17, n_jobs=-1,
                                                 **params))])
    raise ValueError(name)


def score(pipeline, X):
    return pipeline.predict_proba(X)[:, 1].astype(np.float64)


def scores(y, p, threshold=None):
    """AP and ROC-AUC, plus threshold metrics at 0.5 and at the given operating threshold."""
    result = {'ap': float(average_precision_score(y, p)), 'roc_auc': float(roc_auc_score(y, p))}
    for label, cut in (('at_0.5', 0.5), ('at_threshold', threshold)):
        if cut is None:
            continue
        flag = p >= cut
        tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
        result.update({f'{label}_accuracy': (tp + tn) / len(y), f'{label}_precision': tp / max(tp + fp, 1),
                       f'{label}_recall': tp / max(tp + fn, 1), f'{label}_f1': float(f1_score(y, flag)),
                       f'{label}_confusion': [int(tn), int(fp), int(fn), int(tp)]})
    return result


def years(epoch):
    return epoch.astype('datetime64[s]').astype('datetime64[Y]').astype(int) + 1970


def sample(data, rows):
    """Identical whole-county-day sample for every model (same hash as the Job 2-3 size curve)."""
    order = np.argsort(nt.uniform_hash(data['fips'].astype(np.int64) * 100_000 + data['epoch'] // 86_400),
                       kind='stable')
    picked = np.sort(order[:rows])
    index = [nt.COLUMNS.index(c) for c in FEATURES]
    return {'X': data['X'][np.ix_(picked, index)], 'y': data['y'][picked], 'fips': data['fips'][picked],
            'epoch': data['epoch'][picked]}


def run(national, out, gold, device='cpu', sample_rows=SAMPLE_ROWS, grids=GRIDS):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'models').mkdir(exist_ok=True)
    zones = pd.read_csv(national / 'county_time_zones.csv', dtype={'fips_code': str})
    data = sample(nt.load(gold, zones, 'train'), sample_rows)
    year = years(data['epoch'])
    log(f'Sample {len(data["y"]):,} rows by year: {dict(zip(*np.unique(year, return_counts=True)))}')

    cv = []
    for name, grid in grids.items():
        for config, params in enumerate(grid):
            for train_years, valid_year in FOLDS:
                start = int(pd.Timestamp(f'{valid_year}-01-01', tz='UTC').timestamp())
                train = np.isin(year, train_years) & (data['epoch'] + nt.HORIZON < start)
                valid = year == valid_year
                began = time.time()
                pipeline = make(name, params, device).fit(data['X'][train], data['y'][train])
                fit_seconds = time.time() - began
                p_valid = score(pipeline, data['X'][valid])
                operating = nt.precision_at_recall(data['y'][valid], p_valid, nt.RECALL_TARGET)[1]
                fit_rows = np.flatnonzero(train)[:300_000]
                cv.append({'model': name, 'config': config, 'params': json.dumps(params), 'fold': valid_year,
                           'train_rows': int(train.sum()), 'valid_rows': int(valid.sum()),
                           'fit_seconds': round(fit_seconds, 1),
                           'train_ap': float(average_precision_score(data['y'][fit_rows],
                                                                     score(pipeline, data['X'][fit_rows]))),
                           **scores(data['y'][valid], p_valid, operating)})
                log(f'{name} config {config} fold {valid_year}: AP {cv[-1]["ap"]:.4f} '
                    f'(train {cv[-1]["train_ap"]:.4f}), {fit_seconds:.0f}s')
            pd.DataFrame(cv).to_csv(out / 'cv_results.csv', index=False)

    frame = pd.DataFrame(cv)
    table = (frame.groupby(['model', 'config', 'params'], sort=False)
             .agg(cv_ap_mean=('ap', 'mean'), cv_ap_sd=('ap', 'std'), train_ap_mean=('train_ap', 'mean'),
                  cv_roc_auc_mean=('roc_auc', 'mean'), cv_f1_at_threshold=('at_threshold_f1', 'mean'),
                  cv_precision_at_threshold=('at_threshold_precision', 'mean'),
                  cv_recall_at_0_5=('at_0.5_recall', 'mean'), fit_seconds_mean=('fit_seconds', 'mean'))
             .reset_index())
    table['role'] = np.where(table.config == 0, 'default', 'tuned_candidate')
    best = table.loc[table.groupby('model').cv_ap_mean.idxmax()]
    table.loc[best.index, 'role'] = np.where(best.config == 0, 'default_and_best', 'best')
    table.to_csv(out / 'comparison.csv', index=False)
    winner = best.sort_values('cv_ap_mean', ascending=False).iloc[0].model
    log(f'CV winner: {winner}\n{table.to_string()}')

    zones_eval = nt.load(gold, zones, 'validation')
    index = [nt.COLUMNS.index(c) for c in FEATURES]
    X_eval, y_eval = zones_eval['X'][:, index], zones_eval['y']
    named = nt.groups(zones_eval['fips'], zones_eval['X'])
    tuning_start = nt.TUNING_START
    fit_mask = data['epoch'] + nt.HORIZON < tuning_start
    threshold_mask = data['epoch'] >= tuning_start
    final = []
    for row in best.itertuples():
        params = json.loads(row.params)
        began = time.time()
        pipeline = make(row.model, params, device).fit(data['X'][fit_mask], data['y'][fit_mask])
        fit_seconds = time.time() - began
        threshold = nt.precision_at_recall(data['y'][threshold_mask], score(pipeline, data['X'][threshold_mask]),
                                           nt.RECALL_TARGET)[1]
        p_eval = np.concatenate([score(pipeline, X_eval[i:i + 2_000_000]) for i in range(0, len(y_eval), 2_000_000)])
        joblib.dump({'pipeline': pipeline, 'features': FEATURES, 'threshold': threshold, 'params': params},
                    out / 'models' / f'{row.model}.joblib', compress=3)
        for group, mask in named.items():
            final.append({'model': row.model, 'config': row.config, 'params': row.params, 'group': group,
                          'threshold': threshold, 'fit_seconds': round(fit_seconds, 1),
                          **scores(y_eval[mask], p_eval[mask], threshold)})
        overall = final[-len(named)]
        log(f'{row.model} on 2021: AP {overall["ap"]:.4f}, F1 {overall["at_threshold_f1"]:.4f}, '
            f'precision {overall["at_threshold_precision"]:.4f}, recall {overall["at_threshold_recall"]:.4f}')
        pd.DataFrame(final).to_csv(out / 'final_2021.csv', index=False)
    summary = {'protocol': __doc__, 'sample_rows': int(len(data['y'])), 'features': FEATURES, 'grids': grids,
               'cv_winner': winner, 'device': device,
               'best_configs': best[['model', 'config', 'params', 'cv_ap_mean', 'cv_ap_sd']].to_dict('records')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    return summary
