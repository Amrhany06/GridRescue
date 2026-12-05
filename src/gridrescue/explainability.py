"""Verified local explainability adapters for GridRescue saved pipelines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gridrescue.model_registry import ModelSpec, align_features_for_pipeline


def _has_shap_package() -> bool:
    import importlib.util

    return importlib.util.find_spec('shap') is not None


def _parent_feature_name(transformed_name: str, spec: ModelSpec) -> str:
    if transformed_name.startswith('numeric__'):
        return transformed_name[len('numeric__'):]
    if transformed_name.startswith('geography__'):
        raw = transformed_name[len('geography__'):]
        if raw.startswith('state_'):
            return 'state'
        if raw.startswith('fips_code_'):
            return 'fips_code'
        if spec.uses_state and not spec.uses_fips:
            return 'state'
        if spec.uses_fips and not spec.uses_state:
            return 'fips_code'
        return raw
    return transformed_name


def _raw_display_value(row: pd.Series, feature: str) -> str:
    val = row.get(feature, np.nan)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 'Missing (NaN)'
    if isinstance(val, (int, float, np.floating, np.integer)):
        if feature.endswith('_missing') or feature in ('history_slots_60m', 'hour_utc', 'weekday_utc', 'month_utc'):
            return f'{int(round(float(val)))}'
        return f'{float(val):,.3f}' if abs(float(val)) < 10 else f'{float(val):,.1f}'
    return str(val)


def _saabas_tree_path_contributions(tree_estimator: Any, x_row: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact Saabas path decomposition for a binary sklearn DecisionTreeClassifier on P(y=1)."""
    tree = tree_estimator.tree_
    values = tree.value[:, 0, :]
    row_sums = values.sum(axis=1)
    # Normalize probability safely in case weighted or raw counts are stored
    probs_1 = np.where(row_sums > 0, values[:, 1] / row_sums, 0.0)

    node_id = 0
    contribs = np.zeros(x_row.shape[0], dtype=float)
    base_val = float(probs_1[0])

    while tree.feature[node_id] >= 0:
        feat_idx = int(tree.feature[node_id])
        threshold = float(tree.threshold[node_id])
        child_id = int(tree.children_left[node_id] if x_row[feat_idx] <= threshold else tree.children_right[node_id])
        contribs[feat_idx] += float(probs_1[child_id] - probs_1[node_id])
        node_id = child_id

    return base_val, contribs


def _aggregate_contributions(
    transformed_names: list[str],
    contribs: np.ndarray,
    raw_row: pd.Series,
    spec: ModelSpec,
) -> pd.DataFrame:
    grouped: dict[str, float] = {}
    for name, val in zip(transformed_names, contribs):
        parent = _parent_feature_name(name, spec)
        grouped[parent] = grouped.get(parent, 0.0) + float(val)

    rows = []
    for feature, contrib in grouped.items():
        rows.append(
            {
                'feature': feature,
                'feature_value': _raw_display_value(raw_row, feature),
                'contribution': float(contrib),
                'abs_contribution': float(abs(contrib)),
                'direction': 'Increases risk' if contrib > 0 else ('Decreases risk' if contrib < 0 else 'Neutral'),
            }
        )
    df = pd.DataFrame(rows).sort_values('abs_contribution', ascending=False).reset_index(drop=True)
    return df


def explain_prediction(
    pipeline: Any,
    spec: ModelSpec,
    feature_row: pd.DataFrame,
) -> dict[str, Any]:
    """Compute model-specific local feature contributions for a single feature row."""
    aligned = align_features_for_pipeline(pipeline, spec, feature_row)
    if len(aligned) != 1:
        raise ValueError(f'explain_prediction expects exactly 1 row, got {len(aligned)}.')

    prep = pipeline.named_steps['prepare']
    clf = pipeline.named_steps['classifier']
    x_trans = prep.transform(aligned)
    if hasattr(x_trans, 'toarray'):
        x_trans = x_trans.toarray()
    x_trans = np.asarray(x_trans, dtype=float)
    transformed_names = [str(name) for name in prep.get_feature_names_out()]
    prob = float(pipeline.predict_proba(aligned)[0, 1])
    raw_row = feature_row.iloc[0]
    shap_installed = _has_shap_package()

    clf_type = type(clf).__name__
    if clf_type == 'XGBClassifier':
        import xgboost as xgb

        booster = clf.get_booster()
        dmat = xgb.DMatrix(x_trans)
        contribs_full = booster.predict(dmat, pred_contribs=True)[0]
        contribs = contribs_full[:-1]
        base_value = float(contribs_full[-1])
        margin = float(booster.predict(dmat, output_margin=True)[0])
        df = _aggregate_contributions(transformed_names, contribs, raw_row, spec)
        return {
            'method': 'Native XGBoost TreeSHAP (pred_contribs=True)',
            'is_exact_shap': True,
            'scale': 'log_odds_margin',
            'scale_note': 'Exact log-odds margin contributions before logistic transform; base_value + sum(contributions) = margin.',
            'base_value': base_value,
            'margin': margin,
            'probability': prob,
            'contributions': df,
            'shap_package_installed': shap_installed,
            'additivity_error': float(abs((base_value + df['contribution'].sum()) - margin)),
        }

    if clf_type == 'LogisticRegression':
        coefs = np.asarray(clf.coef_[0], dtype=float)
        base_value = float(clf.intercept_[0])
        contribs = x_trans[0] * coefs
        margin = float(base_value + contribs.sum())
        df = _aggregate_contributions(transformed_names, contribs, raw_row, spec)
        return {
            'method': 'Exact Standardized Logistic Log-Odds Decomposition',
            'is_exact_shap': False,
            'scale': 'log_odds_margin',
            'scale_note': 'Exact linear log-odds terms after imputation and standard scaling; intercept + sum(contributions) = logit score.',
            'base_value': base_value,
            'margin': margin,
            'probability': prob,
            'contributions': df,
            'shap_package_installed': shap_installed,
            'additivity_error': float(abs((base_value + df['contribution'].sum()) - margin)),
        }

    if clf_type == 'DecisionTreeClassifier':
        base_value, contribs = _saabas_tree_path_contributions(clf, x_trans[0])
        df = _aggregate_contributions(transformed_names, contribs, raw_row, spec)
        return {
            'method': 'Exact Decision-Tree Path Decomposition (Saabas, Not Exact SHAP)',
            'is_exact_shap': False,
            'scale': 'probability',
            'scale_note': 'Heuristic Saabas root-to-leaf probability deltas along the activated tree path (not exact Shapley values); base_value + sum(contributions) = predicted score.',
            'base_value': base_value,
            'margin': None,
            'probability': prob,
            'contributions': df,
            'shap_package_installed': shap_installed,
            'additivity_error': float(abs((base_value + df['contribution'].sum()) - prob)),
        }

    if clf_type == 'RandomForestClassifier':
        bases = []
        agg_contribs = np.zeros(x_trans.shape[1], dtype=float)
        for est in clf.estimators_:
            b, c = _saabas_tree_path_contributions(est, x_trans[0])
            bases.append(b)
            agg_contribs += c
        n_trees = float(len(clf.estimators_))
        base_value = float(np.mean(bases))
        contribs = agg_contribs / n_trees
        df = _aggregate_contributions(transformed_names, contribs, raw_row, spec)
        return {
            'method': f'Mean Tree-Path Decomposition (Saabas across {int(n_trees)} trees, Not Exact SHAP)',
            'is_exact_shap': False,
            'scale': 'probability',
            'scale_note': 'Heuristic Saabas mean root-to-leaf probability deltas across forest trees (not exact Shapley values); base_value + sum(contributions) = predicted score.',
            'base_value': base_value,
            'margin': None,
            'probability': prob,
            'contributions': df,
            'shap_package_installed': shap_installed,
            'additivity_error': float(abs((base_value + df['contribution'].sum()) - prob)),
        }

    raise ValueError(f'Unsupported classifier type for local explanation: {clf_type}')
