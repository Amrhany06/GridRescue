"""Verified model registry, SHA-256 verification, threshold loading, and schema alignment."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gridrescue.modeling import FEATURE_COLUMNS

COHORT_OFFICIAL_3 = 'official_3county'
COHORT_EXPERIMENTAL_20 = 'experimental_20county'

OFFICIAL_3_FIPS = ('06037', '12086', '48201')
EXPERIMENTAL_20_FIPS = (
    '06037', '06065', '06071', '06073',
    '12011', '12086', '12099', '12103',
    '36047', '36059', '36081', '36103',
    '42017', '42029', '42091', '42101',
    '48113', '48201', '48339', '48439',
)

EXTENDED_HISTORY_COLUMNS = (
    'lag_120m',
    'lag_180m',
    'delta_180m',
    'rolling_max_180m',
    'reporting_coverage_180m',
    'trend_30m',
    'relative_growth_180m',
    'lag_120m_missing',
    'lag_180m_missing',
    'trend_30m_missing',
    'relative_growth_180m_missing',
)
ALL_24_NUMERIC_COLUMNS = tuple(FEATURE_COLUMNS) + EXTENDED_HISTORY_COLUMNS
DIAGNOSTIC_NUMERIC_WITHOUT_HOUR = tuple(c for c in ALL_24_NUMERIC_COLUMNS if c != 'hour_utc')


class ModelVerificationError(RuntimeError):
    """Raised when a serialized model fails existence, SHA-256, or schema checks."""


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    family: str
    cohort_id: str
    cohort_label: str
    train_scope: str
    eval_status_2021: str
    artifact_relpath: str
    artifact_path: Path
    input_columns: tuple[str, ...]
    active_numeric_columns: tuple[str, ...]
    uses_state: bool
    uses_fips: bool
    requires_xgboost: bool
    default_threshold_rule: str
    compatible_fips: tuple[str, ...]
    expected_sha256: str | None
    actual_sha256: str | None
    verified_sha256: bool
    bytes_on_disk: int | None
    description: str

    @property
    def feature_count_numeric(self) -> int:
        return len(self.active_numeric_columns)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def _load_expected_sha_map(root: Path) -> dict[str, str]:
    sha_map: dict[str, str] = {}

    frozen_meta = root / 'reports' / 'modeling' / 'frozen_pipeline.json'
    if frozen_meta.exists():
        data = _read_json(frozen_meta)
        if 'artifact_sha256' in data:
            sha_map['frozen_development_pipeline'] = data['artifact_sha256']

    dev_meta = root / 'reports' / 'modeling' / 'development.json'
    if dev_meta.exists():
        data = _read_json(dev_meta)
        baseline_keys = {
            'Logistic Regression': 'logistic_regression_default',
            'Decision Tree': 'decision_tree_default',
            'Random Forest': 'random_forest_default',
        }
        for item in data.get('default_baselines', []):
            key = baseline_keys.get(item.get('model'))
            if key and 'artifact_sha256' in item:
                sha_map[key] = item['artifact_sha256']
        selected_keys = {
            'Logistic Regression': 'logistic_regression_default',
            'Decision Tree': 'decision_tree_cv_selected',
            'Random Forest': 'random_forest_cv_selected',
        }
        for item in data.get('selected', []):
            key = selected_keys.get(item.get('model'))
            full_fit = item.get('full_fit', {})
            if key and 'artifact_sha256' in full_fit:
                sha_map[key] = full_fit['artifact_sha256']

    for variant in ('numeric', 'state', 'fips', 'both'):
        ev_path = (
            root / 'reports' / 'modeling' / 'county_expansion' / 'pilot_20_20261121'
            / 'model_results' / f'evidence_2021_{variant}.json'
        )
        if ev_path.exists():
            fit = _read_json(ev_path).get('fit', {})
            if 'model_sha256' in fit:
                sha_map[f'pilot_{variant}'] = fit['model_sha256']

    full_fits_path = root / 'reports' / 'modeling' / 'local_improvement' / 'model_results' / 'full_fits.json'
    if full_fits_path.exists():
        full_fits = _read_json(full_fits_path)
        for key in ('rf_history_state', 'rf_history_both', 'xgb_original_state', 'xgb_history_state'):
            if key in full_fits and 'sha256' in full_fits[key]:
                sha_map[key] = full_fits[key]['sha256']

    run_ev_path = root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'run_evidence.json'
    if run_ev_path.exists():
        run_ev = _read_json(run_ev_path)
        if 'ablation_sha256' in run_ev:
            sha_map['xgb_history_without_hour_state'] = run_ev['ablation_sha256']

    return sha_map


def _catalog_definitions() -> list[dict[str, Any]]:
    state_13 = tuple(FEATURE_COLUMNS) + ('state',)
    fips_13 = tuple(FEATURE_COLUMNS) + ('fips_code',)
    both_13 = tuple(FEATURE_COLUMNS) + ('state', 'fips_code')
    state_24 = ALL_24_NUMERIC_COLUMNS + ('state',)
    both_24 = ALL_24_NUMERIC_COLUMNS + ('state', 'fips_code')

    return [
        {
            'model_id': 'logistic_regression_default',
            'display_name': 'Logistic Regression (Official 3-County, L2 Balanced)',
            'family': 'Logistic Regression',
            'cohort_id': COHORT_OFFICIAL_3,
            'cohort_label': 'Official 3-County Coursework',
            'train_scope': '2018-2020 (3 counties, 303,791 rows)',
            'eval_status_2021': 'Out-of-sample 2021 validation (102,449 rows)',
            'artifact_relpath': 'artifacts/modeling/logistic_regression_default.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': OFFICIAL_3_FIPS,
            'description': 'Scaled regularized logistic baseline with balanced class weights.',
        },
        {
            'model_id': 'decision_tree_default',
            'display_name': 'Decision Tree (Official 3-County, Default)',
            'family': 'Decision Tree',
            'cohort_id': COHORT_OFFICIAL_3,
            'cohort_label': 'Official 3-County Coursework',
            'train_scope': '2018-2020 (3 counties, 303,791 rows)',
            'eval_status_2021': 'Out-of-sample 2021 validation (102,449 rows)',
            'artifact_relpath': 'artifacts/modeling/decision_tree_default.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': OFFICIAL_3_FIPS,
            'description': 'Default unconstrained DecisionTreeClassifier baseline on 13 numeric features.',
        },
        {
            'model_id': 'decision_tree_cv_selected',
            'display_name': 'Decision Tree (Official 3-County, CV-Selected)',
            'family': 'Decision Tree',
            'cohort_id': COHORT_OFFICIAL_3,
            'cohort_label': 'Official 3-County Coursework',
            'train_scope': '2018-2020 (3 counties, 303,791 rows)',
            'eval_status_2021': 'Out-of-sample 2021 validation (102,449 rows)',
            'artifact_relpath': 'artifacts/modeling/decision_tree_cv_selected.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': OFFICIAL_3_FIPS,
            'description': 'Expanding-CV regularized decision tree (max_depth=12, min_samples_leaf=10).',
        },
        {
            'model_id': 'random_forest_default',
            'display_name': 'Random Forest (Official 3-County, Default)',
            'family': 'Random Forest',
            'cohort_id': COHORT_OFFICIAL_3,
            'cohort_label': 'Official 3-County Coursework',
            'train_scope': '2018-2020 (3 counties, 303,791 rows)',
            'eval_status_2021': 'Out-of-sample 2021 validation (102,449 rows)',
            'artifact_relpath': 'artifacts/modeling/random_forest_default.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': OFFICIAL_3_FIPS,
            'description': 'Default RandomForestClassifier (100 trees, unpruned depth).',
        },
        {
            'model_id': 'random_forest_cv_selected',
            'display_name': 'Random Forest (Official 3-County Champion, CV-Selected)',
            'family': 'Random Forest',
            'cohort_id': COHORT_OFFICIAL_3,
            'cohort_label': 'Official 3-County Coursework',
            'train_scope': '2018-2020 (3 counties, 303,791 rows)',
            'eval_status_2021': 'Out-of-sample 2021 validation (102,449 rows)',
            'artifact_relpath': 'artifacts/modeling/random_forest_cv_selected.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': OFFICIAL_3_FIPS,
            'description': 'Task 3 official winner (max_depth=12, min_samples_leaf=10, 100 trees, AP 0.5625).',
        },
        {
            'model_id': 'frozen_development_pipeline',
            'display_name': 'Frozen Official RF (Refit 2018-2021 Development)',
            'family': 'Random Forest',
            'cohort_id': COHORT_OFFICIAL_3,
            'cohort_label': 'Official 3-County Coursework (Refit)',
            'train_scope': '2018-2021 full development refit (3 counties, 406,240 rows)',
            'eval_status_2021': 'IN-SAMPLE on 2018-2021 (refit for held-out 2022 interface)',
            'artifact_relpath': 'artifacts/modeling/frozen_development_pipeline.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': OFFICIAL_3_FIPS,
            'description': 'Frozen pipeline prepared for holdout; 2018-2021 rows are inside its training fit.',
        },
        {
            'model_id': 'pilot_numeric',
            'display_name': 'Random Forest (20-County Pilot, Numeric Only)',
            'family': 'Random Forest',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/county_expansion/pilot_20_20261121/models/numeric.joblib',
            'input_columns': tuple(FEATURE_COLUMNS),
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'fixed_050',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': '12-county Random Forest using only the 13 numeric features without geography.',
        },
        {
            'model_id': 'pilot_state',
            'display_name': 'Random Forest (20-County Pilot, + State)',
            'family': 'Random Forest',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/county_expansion/pilot_20_20261121/models/state.joblib',
            'input_columns': state_13,
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': True,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'accuracy_recall_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': '12-county Random Forest with 13 features + one-hot state indicator.',
        },
        {
            'model_id': 'pilot_fips',
            'display_name': 'Random Forest (20-County Pilot, + County FIPS)',
            'family': 'Random Forest',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/county_expansion/pilot_20_20261121/models/fips.joblib',
            'input_columns': fips_13,
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': False,
            'uses_fips': True,
            'requires_xgboost': False,
            'default_threshold_rule': 'accuracy_recall_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': '12-county Random Forest with 13 features + county FIPS indicator.',
        },
        {
            'model_id': 'pilot_both',
            'display_name': 'Random Forest (20-County Pilot, + State & FIPS)',
            'family': 'Random Forest',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/county_expansion/pilot_20_20261121/models/both.joblib',
            'input_columns': both_13,
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': True,
            'uses_fips': True,
            'requires_xgboost': False,
            'default_threshold_rule': 'accuracy_recall_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': '12-county Random Forest with 13 features + state and county FIPS indicators.',
        },
        {
            'model_id': 'rf_history_state',
            'display_name': 'Random Forest (Extended 24-Feature History + State)',
            'family': 'Random Forest',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/local_improvement/models/rf_history_state.joblib',
            'input_columns': state_24,
            'active_numeric_columns': ALL_24_NUMERIC_COLUMNS,
            'uses_state': True,
            'uses_fips': False,
            'requires_xgboost': False,
            'default_threshold_rule': 'accuracy_recall_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': 'Random Forest trained with 3-hour extended history features + state encoding.',
        },
        {
            'model_id': 'rf_history_both',
            'display_name': 'Random Forest (Extended 24-Feature History + State & FIPS)',
            'family': 'Random Forest',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/local_improvement/models/rf_history_both.joblib',
            'input_columns': both_24,
            'active_numeric_columns': ALL_24_NUMERIC_COLUMNS,
            'uses_state': True,
            'uses_fips': True,
            'requires_xgboost': False,
            'default_threshold_rule': 'accuracy_recall_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': 'Random Forest trained with 24 extended-history features + state and FIPS encodings.',
        },
        {
            'model_id': 'xgb_original_state',
            'display_name': 'XGBoost (13 Original Features + State, Depth 6)',
            'family': 'XGBoost',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/local_improvement/models/xgb_original_state.joblib',
            'input_columns': state_13,
            'active_numeric_columns': tuple(FEATURE_COLUMNS),
            'uses_state': True,
            'uses_fips': False,
            'requires_xgboost': True,
            'default_threshold_rule': 'accuracy_recall_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': 'Depth-6 histogram XGBoost baseline on 13 original numeric features + state.',
        },
        {
            'model_id': 'xgb_history_state',
            'display_name': 'XGBoost Champion (24 Extended-History Features + State, Depth 6)',
            'family': 'XGBoost',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Research',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 evaluation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/local_improvement/models/xgb_history_state.joblib',
            'input_columns': state_24,
            'active_numeric_columns': ALL_24_NUMERIC_COLUMNS,
            'uses_state': True,
            'uses_fips': False,
            'requires_xgboost': True,
            'default_threshold_rule': 'incumbent',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': 'Experimental 20-county champion (AP 0.411168, ROC-AUC 0.700933, cutoff 0.2670).',
        },
        {
            'model_id': 'xgb_history_without_hour_state',
            'display_name': 'XGBoost Diagnostic Ablation (23 Features Without hour_utc + State)',
            'family': 'XGBoost',
            'cohort_id': COHORT_EXPERIMENTAL_20,
            'cohort_label': 'Expanded 20-County Diagnostic',
            'train_scope': '2018-2020 (12 seen counties, 1,053,328 rows)',
            'eval_status_2021': 'Out-of-sample 2021 ablation (20 counties, 582,532 rows)',
            'artifact_relpath': 'artifacts/modeling/precision_diagnostic/replay/ablation.joblib',
            'input_columns': DIAGNOSTIC_NUMERIC_WITHOUT_HOUR + ('state',),
            'active_numeric_columns': DIAGNOSTIC_NUMERIC_WITHOUT_HOUR,
            'uses_state': True,
            'uses_fips': False,
            'requires_xgboost': True,
            'default_threshold_rule': 'target_60',
            'compatible_fips': EXPERIMENTAL_20_FIPS,
            'description': 'Precision-diagnostic ablation removing hour_utc to measure diurnal prior dependence.',
        },
    ]


def discover_model_registry(root: Path, verify_hashes: bool = True) -> dict[str, ModelSpec]:
    """Inventory all saved model binaries and verify their SHA-256 manifests."""
    sha_map = _load_expected_sha_map(root)
    registry: dict[str, ModelSpec] = {}
    for entry in _catalog_definitions():
        model_id = entry['model_id']
        path = root / entry['artifact_relpath']
        expected_sha = sha_map.get(model_id)
        actual_sha: str | None = None
        verified = False
        size_bytes: int | None = None
        if path.exists():
            size_bytes = path.stat().st_size
            if verify_hashes:
                actual_sha = file_sha256(path)
                verified = expected_sha is not None and actual_sha == expected_sha
        registry[model_id] = ModelSpec(
            expected_sha256=expected_sha,
            actual_sha256=actual_sha,
            verified_sha256=verified,
            bytes_on_disk=size_bytes,
            artifact_path=path,
            **entry,
        )
    return registry


def is_county_compatible(spec: ModelSpec, fips_code: str) -> bool:
    return str(fips_code).zfill(5) in spec.compatible_fips


def ensure_xgboost_importable(root: Path) -> None:
    """Make bundled CPU xgboost wheel importable without touching unreadable dirs."""
    deps_dir = str((root / 'artifacts' / 'modeling' / 'local_improvement' / 'deps').resolve())
    if deps_dir not in sys.path:
        sys.path.insert(0, deps_dir)


def resolve_model_threshold(
    root: Path,
    spec: ModelSpec,
    rule: str | None = None,
) -> tuple[float, str]:
    """Resolve verified decision threshold and descriptive rule label for a model."""
    chosen_rule = rule or spec.default_threshold_rule
    if spec.cohort_id == COHORT_OFFICIAL_3 or chosen_rule == 'fixed_050':
        return 0.5, 'Official fixed cutoff (score > 0.5000)'

    diag_path = root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'frozen_thresholds.json'
    if diag_path.exists():
        diag = _read_json(diag_path).get('models', {})
        if spec.model_id in diag:
            model_cuts = diag[spec.model_id]
            alias_map = {
                'accuracy_recall_40': 'target_40',
                'accuracy_recall_50': 'target_50',
                'accuracy_recall_60': 'target_60',
            }
            mapped = alias_map.get(chosen_rule, chosen_rule)
            if mapped in model_cuts:
                cutoff = float(model_cuts[mapped])
                return cutoff, f'OOF frozen {chosen_rule} (score > {cutoff:.4f})'

    local_path = root / 'reports' / 'modeling' / 'local_improvement' / 'threshold_results' / 'frozen_thresholds.json'
    if local_path.exists():
        local_cuts = _read_json(local_path)
        local_key = spec.model_id.removeprefix('pilot_')
        if local_key in local_cuts and chosen_rule in local_cuts[local_key]:
            cutoff = float(local_cuts[local_key][chosen_rule])
            return cutoff, f'OOF frozen {chosen_rule} (score > {cutoff:.4f})'

    if spec.model_id == 'xgb_history_state' and chosen_rule == 'incumbent':
        diag_inc = _read_json(diag_path)['models']['xgb_history_state']['incumbent']
        return float(diag_inc), f'Experimental incumbent (score > {float(diag_inc):.4f})'

    # Fall back cleanly to documented local_improvement thresholds from metrics_2021.csv if present
    metrics_2021 = root / 'reports' / 'modeling' / 'local_improvement' / 'model_results' / 'metrics_2021.csv'
    if metrics_2021.exists():
        df = pd.read_csv(metrics_2021)
        var_col = 'variant' if 'variant' in df.columns else 'model'
        matched = df[(df[var_col] == spec.model_id) & (df['rule'] == chosen_rule)]
        if not matched.empty:
            cutoff = float(matched['threshold'].iloc[0])
            return cutoff, f'OOF frozen {chosen_rule} (score > {cutoff:.4f})'

    raise ModelVerificationError(f'No verified threshold rule {chosen_rule!r} found for {spec.model_id}.')


def available_threshold_rules(root: Path, spec: ModelSpec) -> list[str]:
    if spec.cohort_id == COHORT_OFFICIAL_3:
        return ['fixed_050']

    rules: list[str] = []
    diag_path = root / 'reports' / 'modeling' / 'precision_diagnostic' / 'results' / 'frozen_thresholds.json'
    if diag_path.exists():
        diag = _read_json(diag_path).get('models', {})
        if spec.model_id in diag:
            rules.extend(list(diag[spec.model_id].keys()))

    metrics_2021 = root / 'reports' / 'modeling' / 'local_improvement' / 'model_results' / 'metrics_2021.csv'
    if metrics_2021.exists():
        df = pd.read_csv(metrics_2021)
        var_col = 'variant' if 'variant' in df.columns else 'model'
        extra = df.loc[df[var_col] == spec.model_id, 'rule'].drop_duplicates().tolist()
        for item in extra:
            if item not in rules:
                rules.append(str(item))

    local_path = root / 'reports' / 'modeling' / 'local_improvement' / 'threshold_results' / 'frozen_thresholds.json'
    if local_path.exists():
        local_cuts = _read_json(local_path)
        local_key = spec.model_id.removeprefix('pilot_')
        if local_key in local_cuts:
            for item in local_cuts[local_key].keys():
                if item not in rules:
                    rules.append(str(item))

    if 'fixed_050' not in rules:
        rules.append('fixed_050')
    return rules


def align_features_for_pipeline(
    pipeline: Any,
    spec: ModelSpec,
    features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate active inputs and construct a leak-free frame aligned to pipeline.feature_names_in_."""
    missing_active = [col for col in spec.input_columns if col not in features_df.columns]
    if missing_active:
        raise ModelVerificationError(
            f'Missing required input columns for {spec.model_id}: {missing_active}'
        )

    expected_order = list(getattr(pipeline, 'feature_names_in_', spec.input_columns))
    prep = pipeline.named_steps.get('prepare') if hasattr(pipeline, 'named_steps') else None
    dropped_cols: set[str] = set()
    active_cols: set[str] = set()
    if prep is not None and hasattr(prep, 'transformers_'):
        for _, transformer, cols in prep.transformers_:
            col_list = list(cols) if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else [cols]
            if transformer == 'drop':
                dropped_cols.update(col_list)
            else:
                active_cols.update(col_list)

    if 'candidate_y' in active_cols or 'timestamp' in active_cols:
        raise ModelVerificationError(
            f'Pipeline {spec.model_id} unexpectedly uses target/timestamp column inside active transformer.'
        )

    aligned = pd.DataFrame(index=features_df.index)
    for col in expected_order:
        if col == 'candidate_y':
            # Scrub or supply verified-dropped target column to preclude any target leakage.
            aligned[col] = np.nan
        elif col in features_df.columns:
            aligned[col] = features_df[col]
        elif col in dropped_cols:
            # Verified-unused remainder column explicitly ignored by ColumnTransformer('drop').
            aligned[col] = pd.NaT if col == 'timestamp' else (pd.NA if col in ('fips_code', 'state') else np.nan)
        else:
            raise ModelVerificationError(
                f'Pipeline {spec.model_id} expects column {col!r} missing from input.'
            )

    for num_col in spec.active_numeric_columns:
        aligned[num_col] = pd.to_numeric(aligned[num_col], errors='raise').astype(float)
    if spec.uses_state:
        aligned['state'] = aligned['state'].astype(str)
    if spec.uses_fips:
        aligned['fips_code'] = aligned['fips_code'].astype(str).str.zfill(5)

    return aligned


def load_verified_model(
    root: Path,
    model_id: str,
    override_artifact_path: Path | None = None,
) -> tuple[Any, ModelSpec]:
    """Load a verified model binary after checking existence, SHA-256 checksum, and schema."""
    import joblib

    registry = discover_model_registry(root, verify_hashes=False)
    if model_id not in registry:
        raise ModelVerificationError(f'Unknown model_id {model_id!r}.')

    spec = registry[model_id]
    target_path = override_artifact_path or spec.artifact_path
    if not target_path.exists():
        raise ModelVerificationError(f'Model artifact missing on disk: {target_path}')

    if spec.expected_sha256 is None:
        raise ModelVerificationError(f'No verified manifest SHA-256 recorded for {model_id}.')

    actual_sha = file_sha256(target_path)
    if actual_sha != spec.expected_sha256:
        raise ModelVerificationError(
            f'SHA-256 mismatch for {model_id}: expected {spec.expected_sha256}, got {actual_sha}.'
        )

    if spec.requires_xgboost:
        ensure_xgboost_importable(root)

    try:
        pipeline = joblib.load(target_path)
    except Exception as exc:
        raise ModelVerificationError(f'Failed to deserialize {model_id}: {exc}') from exc

    if not hasattr(pipeline, 'predict_proba') or not hasattr(pipeline, 'named_steps'):
        raise ModelVerificationError(f'{model_id} is not a scikit-learn Pipeline with predict_proba.')

    prep = pipeline.named_steps.get('prepare')
    if prep is None or not hasattr(prep, 'transformers_'):
        raise ModelVerificationError(f'{model_id} is missing a fitted ColumnTransformer prepare step.')

    active_cols: set[str] = set()
    for _, transformer, cols in prep.transformers_:
        if transformer != 'drop':
            active_cols.update(cols)

    expected_active = set(spec.input_columns)
    if active_cols != expected_active:
        raise ModelVerificationError(
            f'{model_id} active schema mismatch: expected {sorted(expected_active)}, got {sorted(active_cols)}'
        )

    verified_spec = ModelSpec(
        **{
            **spec.__dict__,
            'actual_sha256': actual_sha,
            'verified_sha256': True,
            'bytes_on_disk': target_path.stat().st_size,
        }
    )
    return pipeline, verified_spec
