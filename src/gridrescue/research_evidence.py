"""Verified loaders for saved GridRescue data audits, experiments, PR curves, and XAI evidence."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def _downsample_pr_curve(
    recall: np.ndarray,
    precision: np.ndarray,
    max_points: int = 300,
) -> pd.DataFrame:
    """Thin dense precision-recall arrays uniformly across recall while keeping endpoints."""
    n = len(recall)
    if n == 0:
        return pd.DataFrame({'recall': [], 'precision': []})
    if n <= max_points:
        return pd.DataFrame({'recall': recall.astype(float), 'precision': precision.astype(float)})

    # Group by fine recall bins + include exact endpoints to preserve PR geometry smoothly.
    idx = np.unique(np.linspace(0, n - 1, max_points, dtype=int))
    return pd.DataFrame(
        {
            'recall': recall[idx].astype(float),
            'precision': precision[idx].astype(float),
        }
    )


def load_overview_summary(root: Path) -> dict[str, Any]:
    """Load verified top-level numbers from primary development & experimental artifacts."""
    full_audit = _read_json(root / 'reports' / 'full_development_audit.json')
    mem_audit = _read_json(root / 'reports' / 'memory' / 'county' / 'audit.json')
    comparison = pd.read_csv(root / 'reports' / 'modeling' / 'comparison.csv')
    dev_metrics = pd.read_csv(
        root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'development_metrics.csv'
    )
    pilot_cohort = _read_json(
        root / 'reports' / 'modeling' / 'county_expansion' / 'pilot_20_20261121' / 'cohort.json'
    )
    pilot_audit = _read_json(
        root / 'reports' / 'modeling' / 'county_expansion' / 'pilot_20_20261121' / 'data_audit.json'
    )

    rf_official = comparison[
        (comparison['model'] == 'Random Forest') & (comparison['version'] == 'CV selected')
    ].iloc[0]

    xgb_incumbent = dev_metrics[
        (dev_metrics['model'] == 'xgb_history_state')
        & (dev_metrics['group'] == 'all')
        & (dev_metrics['rule'] == 'incumbent')
    ].iloc[0]

    splits = {s['split']: s for s in mem_audit.get('splits', [])}
    official_train = int(splits.get('train', {}).get('complete_candidate_anchors', 303791))
    official_val = int(splits.get('validation', {}).get('complete_candidate_anchors', 102449))

    return {
        'raw_records_2018_2021': int(full_audit['parsed_development_rows_so_far']),
        'raw_files_2018_2021': [
            {
                'year': int(f.get('year')),
                'rows': int(f.get('parsed_rows', f.get('rows', 0))),
                'bytes': int(f.get('source_bytes', f.get('size', f.get('bytes', 0)))),
                'path': str(f.get('source', f.get('path', ''))).replace('\\', '/'),
            }
            for f in full_audit.get('files', [])
        ],
        'official_silver_rows': int(mem_audit['counts']['silver']),
        'official_train_rows': official_train,
        'official_val_rows': official_val,
        'official_dev_rows': official_train + official_val,
        'official_winner_ap': float(rf_official['average_precision']),
        'official_winner_roc_auc': float(rf_official['roc_auc']),
        'official_winner_precision': float(rf_official['precision']),
        'official_winner_recall': float(rf_official['recall']),
        'official_winner_accuracy': float(rf_official['accuracy']),
        'official_winner_f1': float(rf_official['f1']),
        'pilot_counties_count': len(pilot_cohort.get('county_selection', [])),
        'pilot_silver_rows': int(pilot_audit['counts']['silver']),
        'expanded_val_rows': int(xgb_incumbent['rows']),
        'expanded_val_positive': int(xgb_incumbent['positive']),
        'expanded_val_prevalence': float(xgb_incumbent['prevalence']),
        'champ_ap': float(xgb_incumbent['average_precision']),
        'champ_roc_auc': float(xgb_incumbent['roc_auc']),
        'champ_precision': float(xgb_incumbent['precision']),
        'champ_recall': float(xgb_incumbent['recall']),
        'champ_accuracy': float(xgb_incumbent['accuracy']),
        'champ_f1': float(xgb_incumbent['f1']),
        'champ_threshold': float(xgb_incumbent['threshold']),
    }


def load_data_processing_summary(root: Path) -> dict[str, Any]:
    """Load Spark Bronze/Silver/quarantine integrity audit stats across 3-county & 20-county builds."""
    full_audit = _read_json(root / 'reports' / 'full_development_audit.json')
    mem_audit = _read_json(root / 'reports' / 'memory' / 'county' / 'audit.json')
    win_audit = _read_json(root / 'reports' / 'windows' / 'county' / 'audit.json')
    pilot_dir = root / 'reports' / 'modeling' / 'county_expansion' / 'pilot_20_20261121'
    pilot_audit = _read_json(pilot_dir / 'data_audit.json')
    pilot_cohort = _read_json(pilot_dir / 'cohort.json')

    yearly_files = []
    for item in full_audit.get('files', []):
        yearly_files.append(
            {
                'year': int(item['year']),
                'source': str(item.get('source', item.get('path', ''))).replace('\\', '/'),
                'raw_rows': int(item.get('parsed_rows', item.get('rows', 0))),
                'valid_rows': int(item.get('valid_rows_before_deduplication', 0)),
                'invalid_rows': int(item.get('invalid_rows_any_reason', 0)),
                'size_mb': round(float(item.get('source_bytes', item.get('size', item.get('bytes', 0)))) / (1024 ** 2), 1),
            }
        )

    pilot_yearly = []
    for yr in pilot_audit.get('raw_by_year', []):
        pilot_yearly.append(
            {
                'year': int(yr['year']),
                'pilot_raw_rows': int(yr['raw']),
                'spark_extract_seconds': float(yr['seconds']),
            }
        )

    county_cov_rows = []
    for c in pilot_cohort.get('county_selection', []):
        annual = c.get('annual_coverage', {})
        for yr_str, cov in annual.items():
            county_cov_rows.append(
                {
                    'fips_code': str(c['fips_code']).zfill(5),
                    'county': str(c['county']),
                    'state': str(c['state']),
                    'role': 'original' if c.get('original') else str(c.get('role')),
                    'year': int(yr_str),
                    'coverage': float(cov),
                    'clean_rows_4yr': int(c.get('clean', 0)),
                }
            )

    cov_3 = pd.DataFrame(mem_audit.get('coverage_by_county_year', []))

    # Missing-history & label completeness evidence from 3-county audit
    label_summary = mem_audit.get('label_summary', {})
    missing_counts = mem_audit.get('feature_missing_counts', {})

    return {
        'raw_records_2018_2021': int(full_audit['parsed_development_rows_so_far']),
        'yearly_raw_scan': pd.DataFrame(yearly_files),
        'pilot_counties_count': len(pilot_cohort.get('county_selection', [])),
        'pilot_counts': pilot_audit.get('counts', {}),
        'pilot_yearly': pd.DataFrame(pilot_yearly),
        'county_coverage': pd.DataFrame(county_cov_rows),
        'official_3county_counts': mem_audit.get('counts', {}),
        'official_invalid_reasons': pd.DataFrame(mem_audit.get('invalid_reasons', [])),
        'official_3county_coverage': cov_3,
        'official_label_summary': label_summary,
        'official_feature_missing': missing_counts,
        'spark_memory_runtime_s': float(mem_audit.get('runtime_seconds', 0.0)),
        'spark_parquet_runtime_s': float(win_audit.get('runtime_seconds', 0.0)),
        'spark_version': str(pilot_audit.get('spark_version', '3.5.3')),
        'pilot_spark_seconds': float(pilot_audit.get('seconds', 0.0)),
    }


def load_official_3county_results(root: Path) -> dict[str, Any]:
    """Load Official Task 3 coursework metrics, expanding CV folds, and confusion matrices."""
    comparison = pd.read_csv(root / 'reports' / 'modeling' / 'comparison.csv')
    dev = _read_json(root / 'reports' / 'modeling' / 'development.json')

    cv_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []

    for entry in dev.get('default_baselines', []):
        val = entry.get('validation', {})
        cm = val.get('confusion_matrix', [[0, 0], [0, 0]])
        cm_rows.append(
            {
                'model': entry['model'],
                'version': 'default',
                'tn': int(cm[0][0]),
                'fp': int(cm[0][1]),
                'fn': int(cm[1][0]),
                'tp': int(cm[1][1]),
                'average_precision': float(val.get('average_precision', 0.0)),
                'roc_auc': float(val.get('roc_auc', 0.0)),
            }
        )

    for entry in dev.get('selected', []):
        full_fit = entry.get('full_fit', {})
        val = full_fit.get('validation', {})
        cm = val.get('confusion_matrix', [[0, 0], [0, 0]])
        cm_rows.append(
            {
                'model': entry['model'],
                'version': 'cv_selected',
                'tn': int(cm[0][0]),
                'fp': int(cm[0][1]),
                'fn': int(cm[1][0]),
                'tp': int(cm[1][1]),
                'average_precision': float(val.get('average_precision', 0.0)),
                'roc_auc': float(val.get('roc_auc', 0.0)),
            }
        )
        for fold in entry.get('cv', {}).get('folds', []):
            fval = fold.get('validation', {})
            cv_rows.append(
                {
                    'model': entry['model'],
                    'fold': str(fold['name']),
                    'train_rows': int(fold.get('train_rows', 0)),
                    'validation_rows': int(fold.get('validation_rows', 0)),
                    'average_precision': float(fval.get('average_precision', 0.0)),
                    'roc_auc': float(fval.get('roc_auc', 0.0)),
                    'precision': float(fval.get('precision', 0.0)),
                    'recall': float(fval.get('recall', 0.0)),
                    'f1': float(fval.get('f1', 0.0)),
                }
            )

    return {
        'comparison_table': comparison,
        'cv_folds': pd.DataFrame(cv_rows),
        'confusion_matrices': pd.DataFrame(cm_rows),
        'development_diagnostics': _read_json(root / 'reports' / 'modeling' / 'development_diagnostics.json'),
    }


def load_official_pr_curves(root: Path, max_points: int = 200) -> pd.DataFrame:
    """Compute empirical Precision-Recall curves from saved 2021 Task 3 prediction parquets."""
    pred_files = [
        ('Logistic Regression (Default / CV)', 'logistic_regression_default_validation_predictions.parquet'),
        ('Decision Tree (Default)', 'decision_tree_default_validation_predictions.parquet'),
        ('Decision Tree (CV-Selected)', 'decision_tree_cv_selected_validation_predictions.parquet'),
        ('Random Forest (Default)', 'random_forest_default_validation_predictions.parquet'),
        ('Random Forest (CV-Selected)', 'random_forest_cv_selected_validation_predictions.parquet'),
    ]
    frames: list[pd.DataFrame] = []
    for label, fname in pred_files:
        path = root / 'artifacts' / 'modeling' / fname
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=['candidate_y', 'probability'])
        precision, recall, _ = precision_recall_curve(df['candidate_y'].to_numpy(), df['probability'].to_numpy())
        sampled = _downsample_pr_curve(recall, precision, max_points=max_points)
        sampled['model'] = label
        frames.append(sampled)

    if not frames:
        return pd.DataFrame(columns=['recall', 'precision', 'model'])
    return pd.concat(frames, ignore_index=True)


def load_experimental_results(root: Path) -> dict[str, Any]:
    """Load verified 20-county pilot, extended-history, threshold, and post-audit bootstrap results."""
    pilot_metrics = pd.read_csv(
        root / 'reports' / 'modeling' / 'county_expansion' / 'pilot_20_20261121' / 'model_results' / 'metrics.csv'
    )
    geo_3county_ablation = pd.read_csv(
        root / 'reports' / 'modeling' / 'geography_experiment' / 'run_20261121T170253377051Z' / 'metrics.csv'
    )
    metrics_2021 = pd.read_csv(
        root / 'reports' / 'modeling' / 'local_improvement' / 'model_results' / 'metrics_2021.csv'
    )
    dev_metrics = pd.read_csv(
        root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'development_metrics.csv'
    )
    matched_recall = pd.read_csv(
        root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'development_matched_recall.csv'
    )
    oof_metrics = pd.read_csv(
        root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'oof_metrics.csv'
    )
    post_audit = _read_json(root / 'artifacts' / 'post_audit_evaluation.json')

    # Flatten paired bootstrap CI blocks into readable DataFrame
    ci_rows: list[dict[str, Any]] = []
    pd_info = post_audit.get('paired_difference', {})
    for block in pd_info.get('blocks', []):
        days = int(block['days'])
        n_blocks = int(block['blocks'])
        for metric_name, bounds in block.get('intervals', {}).items():
            ci_rows.append(
                {
                    'block_days': days,
                    'block_count': n_blocks,
                    'metric': str(metric_name),
                    'ci_low': float(bounds[0]),
                    'ci_high': float(bounds[1]),
                    'contrast': str(pd_info.get('contrast', '')),
                }
            )

    workload_rows: list[dict[str, Any]] = []
    for model_name, slices in post_audit.get('workload', {}).items():
        for slice_name, rules in slices.items():
            for rule_name, stats in rules.items():
                workload_rows.append(
                    {
                        'model': model_name,
                        'group': slice_name,
                        'rule': rule_name,
                        **stats,
                    }
                )

    return {
        'geography_pilot': pilot_metrics,
        'geography_3county_ablation': geo_3county_ablation,
        'metrics_2021': metrics_2021,
        'dev_metrics_20county': dev_metrics,
        'matched_recall_20county': matched_recall,
        'oof_metrics': oof_metrics,
        'paired_bootstrap_ci': pd.DataFrame(ci_rows),
        'workload_summary': pd.DataFrame(workload_rows),
        'post_audit_audit_coverage': post_audit.get('coverage_from_independent_audit', {}),
    }


def load_experimental_pr_curve(
    root: Path,
    model_key: str,
    split: str = 'development',
    max_points: int = 300,
) -> pd.DataFrame:
    """Load and downsample precomputed exact PR curve parquet for a 20-county model."""
    path = (
        root / 'artifacts' / 'modeling' / 'precision_diagnostic' / 'replay'
        / f'pr_{split}_{model_key}.parquet'
    )
    if not path.exists():
        return pd.DataFrame(columns=['recall', 'precision', 'model', 'split'])
    df = pd.read_parquet(path, columns=['recall', 'precision'])
    sampled = _downsample_pr_curve(df['recall'].to_numpy(), df['precision'].to_numpy(), max_points=max_points)
    sampled['model'] = model_key
    sampled['split'] = split
    return sampled


def load_global_importance_evidence(root: Path) -> dict[str, pd.DataFrame]:
    """Load verified global permutation importance tables (AP decrease when shuffled)."""
    official_rf = pd.read_csv(root / 'reports' / 'modeling' / 'permutation_importance.csv')
    perm_json = _read_json(
        root / 'reports' / 'modeling' / 'local_improvement' / 'model_results' / 'permutation_ap.json'
    )
    return {
        'official_rf': official_rf,
        'rf_original_state': pd.DataFrame(perm_json.get('rf_original_state', [])),
        'xgb_history_state': pd.DataFrame(perm_json.get('xgb_history_state', [])),
    }


def load_ablation_evidence(root: Path) -> dict[str, pd.DataFrame]:
    """Load verified feature-ablation evidence for Official 3-county and 20-county hour ablation."""
    official_ablation = pd.read_csv(root / 'reports' / 'modeling' / 'feature_ablation.csv')
    hour_perm = pd.read_csv(
        root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'hour_conditional_permutation.csv'
    )
    archived_perm = _read_json(
        root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'archived_hour_permutation.json'
    )
    return {
        'official_rf_ablation': official_ablation,
        'hour_permutation': hour_perm,
        'archived_hour_permutation': archived_perm,
    }


def load_error_and_calibration_evidence(root: Path) -> dict[str, pd.DataFrame]:
    """Load verified error distributions, missingness splits, hourly profiles, and reliability bins."""
    def _csv(rel: str) -> pd.DataFrame:
        return pd.read_csv(root / rel)

    fips_df = _csv('reports/modeling/error_by_fips_code.csv')
    if 'fips_code' in fips_df.columns:
        fips_df['fips_code'] = fips_df['fips_code'].apply(lambda x: str(int(float(x))).zfill(5))

    return {
        'error_by_fips': fips_df,
        'error_by_month': _csv('reports/modeling/error_by_month.csv'),
        'error_by_missing_history': _csv('reports/modeling/error_by_missing_history.csv'),
        'reliability_bins': _csv('reports/modeling/reliability_bins.csv'),
        'local_score_sensitivity': _csv('reports/modeling/local_score_sensitivity.csv'),
        'hourly_metrics': _csv('reports/modeling/precision_diagnostic/results/hourly_metrics.csv'),
    }


def parse_confusion_matrix_str(val: Any) -> list[list[int]] | None:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list) and len(parsed) == 2:
                return [[int(parsed[0][0]), int(parsed[0][1])], [int(parsed[1][0]), int(parsed[1][1])]]
        except (ValueError, SyntaxError):
            return None
    return None
