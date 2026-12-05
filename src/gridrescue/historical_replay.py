"""Past-only feature construction, bounded historical replay, and outcome reveal (<= 2021 UTC)."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from gridrescue.model_registry import (
    ALL_24_NUMERIC_COLUMNS,
    align_features_for_pipeline,
    discover_model_registry,
    is_county_compatible,
    load_verified_model,
    resolve_model_threshold,
)
from gridrescue.modeling import FEATURE_COLUMNS

HOLDOUT_CUTOFF_UTC = pd.Timestamp('2022-01-01T00:00:00Z')
FIFTEEN_MINUTES = timedelta(minutes=15)
THREE_HOURS = timedelta(hours=3)


class HoldoutBoundaryError(ValueError):
    """Raised whenever an operation attempts to access >= 2022-01-01 UTC."""


class UnavailableAnchorError(ValueError):
    """Raised when an anchor timestamp is absent from verified clean Silver records."""


class CohortMismatchError(ValueError):
    """Raised when a model is invoked on a county outside its verified cohort."""


def _ensure_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize('UTC')
    else:
        stamp = stamp.tz_convert('UTC')
    return stamp


def _assert_pre_holdout(ts: pd.Timestamp | str) -> pd.Timestamp:
    stamp = _ensure_utc(ts)
    if stamp >= HOLDOUT_CUTOFF_UTC:
        raise HoldoutBoundaryError(
            f'Holdout data from {HOLDOUT_CUTOFF_UTC.isoformat()} onward is sealed; requested {stamp.isoformat()}.'
        )
    return stamp


def list_replay_counties(root: Path) -> pd.DataFrame:
    """Load the 20 verified historical counties and their experimental generalization roles."""
    cohort_path = (
        root / 'reports' / 'modeling' / 'county_expansion' / 'pilot_20_20261121' / 'cohort.json'
    )
    cohort = json.loads(cohort_path.read_text(encoding='utf-8'))
    rows: list[dict[str, Any]] = []
    for item in cohort.get('county_selection', []):
        fips = str(item['fips_code']).zfill(5)
        raw_role = str(item.get('role', ''))
        is_orig = bool(item.get('original', False))
        role = 'original' if is_orig else ('other_seen' if raw_role == 'seen' else raw_role)
        rows.append(
            {
                'fips_code': fips,
                'county': str(item['county']),
                'state': str(item['state']),
                'bucket': f's{fips[:2]}',
                'role': role,
                'seen_in_12county_train': raw_role == 'seen',
                'official_3county_member': is_orig,
                'county_label': f"{item['county']}, {item['state']} ({fips})",
                'annual_coverage': item.get('annual_coverage', {}),
                'min_annual_coverage': float(item.get('min_annual_coverage', 0.0)),
                'min_month_coverage': float(item.get('min_month_coverage', 0.0)),
                'clean_rows': int(item.get('clean', 0)),
            }
        )
    df = pd.DataFrame(rows).sort_values(['state', 'county', 'fips_code']).reset_index(drop=True)
    return df


def _bucket_silver_dir(root: Path, fips_code: str) -> Path:
    fips = str(fips_code).zfill(5)
    bucket = f's{fips[:2]}'
    return (
        root / 'artifacts' / 'modeling' / 'county_expansion' / 'pilot_20_20261121' / 'silver' / bucket
    )


def query_county_silver_window(
    root: Path,
    fips_code: str,
    start_utc: pd.Timestamp | str,
    end_utc: pd.Timestamp | str,
) -> pd.DataFrame:
    """Query clean 15-minute Silver records for a single county inside [start_utc, end_utc] < 2022."""
    fips = str(fips_code).zfill(5)
    start_ts = _assert_pre_holdout(start_utc)
    end_ts = _assert_pre_holdout(end_utc)
    if end_ts < start_ts:
        raise ValueError(f'end_utc ({end_ts}) must not precede start_utc ({start_ts}).')

    bucket_dir = _bucket_silver_dir(root, fips)
    if not bucket_dir.exists():
        return pd.DataFrame(columns=['fips_code', 'timestamp', 'county', 'state', 'run_start_time', 'customers_out'])

    # Pilot Silver parquet files store timestamps as naive UTC timestamp[ns]
    start_naive = start_ts.tz_localize(None).to_datetime64()
    end_naive = end_ts.tz_localize(None).to_datetime64()
    table = pq.read_table(
        str(bucket_dir),
        columns=['fips_code', 'timestamp', 'county', 'state', 'run_start_time', 'customers_out'],
        filters=[
            ('fips_code', '==', fips),
            ('timestamp', '>=', start_naive),
            ('timestamp', '<=', end_naive),
        ],
    )
    df = table.to_pandas()
    if df.empty:
        return df
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df[df['timestamp'] < HOLDOUT_CUTOFF_UTC].sort_values('timestamp').reset_index(drop=True)
    return df


def list_county_available_dates(
    root: Path,
    fips_code: str,
    year: int | None = None,
) -> list[pd.Timestamp]:
    """Return sorted distinct UTC dates observed in clean Silver (< 2022) for a county."""
    if year is not None and year >= 2022:
        raise HoldoutBoundaryError(f'Holdout year {year} is sealed and cannot be listed.')
    fips = str(fips_code).zfill(5)
    bucket_dir = _bucket_silver_dir(root, fips)
    filters: list[tuple[str, str, Any]] = [('fips_code', '==', fips)]
    if year is not None:
        filters.append(('timestamp', '>=', pd.Timestamp(f'{year}-01-01T00:00:00').to_datetime64()))
        filters.append(('timestamp', '<', pd.Timestamp(f'{year + 1}-01-01T00:00:00').to_datetime64()))
    else:
        filters.append(('timestamp', '<', HOLDOUT_CUTOFF_UTC.tz_localize(None).to_datetime64()))

    table = pq.read_table(str(bucket_dir), columns=['timestamp'], filters=filters)
    if table.num_rows == 0:
        return []
    ts = pd.to_datetime(table.column('timestamp').to_pandas(), utc=True)
    ts = ts[ts < HOLDOUT_CUTOFF_UTC]
    dates = sorted(ts.dt.normalize().unique().tolist())
    return [pd.Timestamp(d) for d in dates]


def list_date_timestamps(
    root: Path,
    fips_code: str,
    date_value: Any,
) -> list[pd.Timestamp]:
    """Return sorted observed UTC 15-minute timestamps for a county on a single pre-2022 UTC day."""
    day_start = _assert_pre_holdout(pd.Timestamp(date_value).strftime('%Y-%m-%dT00:00:00Z'))
    day_end = min(day_start + timedelta(hours=23, minutes=45), HOLDOUT_CUTOFF_UTC - FIFTEEN_MINUTES)
    win = query_county_silver_window(root, fips_code, day_start, day_end)
    return [pd.Timestamp(ts).tz_convert('UTC') for ts in win['timestamp'].tolist()]


def _spark_dayofweek(ts_utc: pd.Timestamp) -> float:
    # Spark dayofweek(): Sunday=1, Monday=2, ..., Saturday=7; pandas dayofweek: Mon=0..Sun=6
    return float(((ts_utc.dayofweek + 1) % 7) + 1)


def build_past_only_features(
    silver_df: pd.DataFrame,
    fips_code: str,
    anchor_ts: pd.Timestamp | str,
    include_extended_history: bool = True,
) -> dict[str, Any]:
    """Compute exact past-only 13 or 24 predictors matching PySpark Silver->Gold feature parity."""
    anchor = _assert_pre_holdout(anchor_ts)
    fips = str(fips_code).zfill(5)

    if silver_df is None or silver_df.empty:
        raise UnavailableAnchorError(f'No Silver observations supplied for county {fips} at {anchor.isoformat()}.')

    df = silver_df.copy()
    df['fips_code'] = df['fips_code'].astype(str).str.zfill(5)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    # Strict past-only isolation: discard any observation strictly after anchor before engineering.
    past = df[(df['fips_code'] == fips) & (df['timestamp'] <= anchor)].sort_values('timestamp')
    anchor_rows = past[past['timestamp'] == anchor]
    if anchor_rows.empty:
        raise UnavailableAnchorError(
            f'Anchor timestamp {anchor.isoformat()} has no clean EAGLE-I Silver record for county {fips}.'
        )

    anchor_row = anchor_rows.iloc[-1]
    customers_t = float(anchor_row['customers_out'])

    by_ts = {pd.Timestamp(r.timestamp): float(r.customers_out) for r in past.itertuples(index=False)}

    def _lag(minutes: int) -> tuple[float, float]:
        val = by_ts.get(anchor - timedelta(minutes=minutes))
        if val is None or np.isnan(val):
            return np.nan, 1.0
        return float(val), 0.0

    lag_15m, lag_15m_missing = _lag(15)
    lag_30m, lag_30m_missing = _lag(30)
    lag_60m, lag_60m_missing = _lag(60)
    delta_60m = customers_t - lag_60m if not np.isnan(lag_60m) else np.nan
    delta_60m_missing = lag_60m_missing

    win_60_start = anchor - timedelta(minutes=60)
    win_60_vals = past.loc[past['timestamp'] >= win_60_start, 'customers_out'].astype(float).to_numpy()
    history_slots_60m = float(len(win_60_vals))
    rolling_mean_60m = float(np.mean(win_60_vals))
    # PySpark var_pop computes population variance (ddof=0), returning 0.0 for single-slot windows.
    rolling_variance_60m = float(np.var(win_60_vals, ddof=0))

    features: dict[str, Any] = {
        'fips_code': fips,
        'county': str(anchor_row.get('county', '')),
        'state': str(anchor_row.get('state', '')),
        'timestamp': anchor,
        'customers_out_t': customers_t,
        'lag_15m': lag_15m,
        'lag_60m': lag_60m,
        'delta_60m': delta_60m,
        'rolling_mean_60m': rolling_mean_60m,
        'rolling_variance_60m': rolling_variance_60m,
        'history_slots_60m': history_slots_60m,
        'hour_utc': float(anchor.hour),
        'weekday_utc': _spark_dayofweek(anchor),
        'month_utc': float(anchor.month),
        'lag_15m_missing': lag_15m_missing,
        'lag_60m_missing': lag_60m_missing,
        'delta_60m_missing': delta_60m_missing,
    }

    if include_extended_history:
        lag_120m, lag_120m_missing = _lag(120)
        lag_180m, lag_180m_missing = _lag(180)
        delta_180m = customers_t - lag_180m if not np.isnan(lag_180m) else np.nan

        win_180_start = anchor - timedelta(minutes=180)
        win_180_vals = past.loc[past['timestamp'] >= win_180_start, 'customers_out'].astype(float).to_numpy()
        rolling_max_180m = float(np.max(win_180_vals))
        reporting_coverage_180m = float(len(win_180_vals) / 13.0)

        trend_30m = (customers_t - lag_30m) / 30.0 if not np.isnan(lag_30m) else np.nan
        trend_30m_missing = lag_30m_missing

        if not np.isnan(lag_180m) and lag_180m > 0.0:
            relative_growth_180m = float((customers_t - lag_180m) / lag_180m)
            relative_growth_180m_missing = 0.0
        else:
            relative_growth_180m = np.nan
            relative_growth_180m_missing = 1.0

        features.update(
            {
                'lag_120m': lag_120m,
                'lag_180m': lag_180m,
                'delta_180m': delta_180m,
                'rolling_max_180m': rolling_max_180m,
                'reporting_coverage_180m': reporting_coverage_180m,
                'trend_30m': trend_30m,
                'relative_growth_180m': relative_growth_180m,
                'lag_120m_missing': lag_120m_missing,
                'lag_180m_missing': lag_180m_missing,
                'trend_30m_missing': trend_30m_missing,
                'relative_growth_180m_missing': relative_growth_180m_missing,
            }
        )

    return features


def reveal_historical_outcome(
    root: Path,
    fips_code: str,
    anchor_ts: pd.Timestamp | str,
    silver_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Separately verify the +15m..+180m future horizon outcome without contaminating features."""
    anchor = _assert_pre_holdout(anchor_ts)
    fips = str(fips_code).zfill(5)
    horizon_end = anchor + THREE_HOURS

    past_start = anchor - THREE_HOURS
    if silver_df is not None:
        df = silver_df.copy()
        df['fips_code'] = df['fips_code'].astype(str).str.zfill(5)
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
        win = df[(df['fips_code'] == fips) & (df['timestamp'] >= past_start) & (df['timestamp'] <= min(horizon_end, HOLDOUT_CUTOFF_UTC - timedelta(seconds=1)))]
    else:
        query_end = min(horizon_end, HOLDOUT_CUTOFF_UTC - timedelta(seconds=1))
        win = query_county_silver_window(root, fips, past_start, query_end)

    anchor_rows = win[win['timestamp'] == anchor]
    if anchor_rows.empty:
        raise UnavailableAnchorError(
            f'Anchor timestamp {anchor.isoformat()} has no clean EAGLE-I Silver record for county {fips}.'
        )
    customers_t = float(anchor_rows['customers_out'].iloc[-1])
    escalation_threshold = customers_t + max(200.0, 0.5 * customers_t)

    past_series = win[win['timestamp'] <= anchor].copy()
    past_series['window_side'] = 'Past context [-3h, 0]'

    if horizon_end >= HOLDOUT_CUTOFF_UTC:
        future_obs = win[win['timestamp'] > anchor].copy()
        future_obs['window_side'] = 'Future horizon (purged at 2022 boundary)'
        return {
            'status': 'purged_holdout_boundary',
            'actual_y': None,
            'future_slots': int(len(future_obs)),
            'expected_slots': 12,
            'customers_out_t': customers_t,
            'escalation_threshold': escalation_threshold,
            'future_max': float(future_obs['customers_out'].max()) if not future_obs.empty else None,
            'timeline': pd.concat([past_series, future_obs], ignore_index=True),
        }

    future_obs = win[(win['timestamp'] > anchor) & (win['timestamp'] <= horizon_end)].copy()
    future_slots = int(len(future_obs))
    future_max = float(future_obs['customers_out'].max()) if not future_obs.empty else None
    future_obs['window_side'] = 'Future outcome (0, +3h]'
    timeline = pd.concat([past_series, future_obs], ignore_index=True).sort_values('timestamp').reset_index(drop=True)

    if future_slots < 12:
        return {
            'status': 'incomplete_horizon',
            'actual_y': None,
            'future_slots': future_slots,
            'expected_slots': 12,
            'customers_out_t': customers_t,
            'escalation_threshold': escalation_threshold,
            'future_max': future_max,
            'timeline': timeline,
        }

    actual_y = int(future_max >= escalation_threshold)
    return {
        'status': 'complete',
        'actual_y': actual_y,
        'future_slots': future_slots,
        'expected_slots': 12,
        'customers_out_t': customers_t,
        'escalation_threshold': escalation_threshold,
        'future_max': future_max,
        'timeline': timeline,
    }


def classify_replay_provenance(
    spec: Any,
    county_meta: dict[str, Any],
    anchor_ts: pd.Timestamp | str,
) -> dict[str, Any]:
    """Classify whether (model, county, anchor_ts) is in-sample or out-of-sample."""
    anchor = _ensure_utc(anchor_ts)
    seen_in_train = (
        bool(county_meta.get('official_3county_member'))
        if spec.cohort_id == 'official_3county'
        else bool(county_meta.get('seen_in_12county_train'))
    )

    if spec.model_id == 'frozen_development_pipeline':
        return {
            'is_in_sample': True,
            'badge': 'IN-SAMPLE (2018-2021 Refit)',
            'detail': 'frozen_development_pipeline was refit across all 2018-2021 development rows (406,240 rows); this anchor lies inside its training fit.',
        }

    if anchor.year <= 2020:
        if seen_in_train:
            return {
                'is_in_sample': True,
                'badge': f'IN-SAMPLE ({anchor.year} Training Fit)',
                'detail': f'This model was fit on 2018-2020 observations including county {county_meta.get("fips_code")}; {anchor.year} anchors are in-sample (though earlier expanding CV folds excluded future dates).',
            }
        return {
            'is_in_sample': False,
            'badge': f'SPATIAL OUT-OF-SAMPLE ({anchor.year} Unseen Jurisdiction)',
            'detail': f'County {county_meta.get("fips_code")} ({county_meta.get("role")}) was excluded from 2018-2020 training fits.',
        }

    if seen_in_train:
        return {
            'is_in_sample': False,
            'badge': 'OUT-OF-SAMPLE (2021 Temporal Validation)',
            'detail': f'2021 anchor evaluated strictly out-of-sample after the 2018-2020 training cutoff.',
        }
    return {
        'is_in_sample': False,
        'badge': f'OUT-OF-SAMPLE (2021 + {county_meta.get("role")})',
        'detail': f'2021 anchor in unseen jurisdiction ({county_meta.get("role")}) — unseen in both time and geography.',
    }


def score_historical_anchor(
    root: Path,
    model_id: str,
    fips_code: str,
    anchor_ts: pd.Timestamp | str,
    threshold_rule: str | None = None,
    silver_window: pd.DataFrame | None = None,
    loaded_model: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Build past-only features for (fips_code, anchor_ts), enforce cohort contract, and score."""
    anchor = _assert_pre_holdout(anchor_ts)
    fips = str(fips_code).zfill(5)

    if loaded_model is not None:
        pipeline, spec = loaded_model
        if spec.model_id != model_id:
            pipeline, spec = load_verified_model(root, model_id)
    else:
        pipeline, spec = load_verified_model(root, model_id)

    if not is_county_compatible(spec, fips):
        raise CohortMismatchError(
            f'Model {spec.display_name} ({spec.cohort_label}) is only compatible with the 3 official counties '
            f'{spec.compatible_fips}, not county FIPS {fips}.'
        )

    if silver_window is None:
        silver_window = query_county_silver_window(root, fips, anchor - THREE_HOURS, anchor)

    features = build_past_only_features(
        silver_window,
        fips_code=fips,
        anchor_ts=anchor,
        include_extended_history=any(c in ALL_24_NUMERIC_COLUMNS[len(FEATURE_COLUMNS):] for c in spec.active_numeric_columns),
    )
    feature_row = pd.DataFrame([features])
    aligned = align_features_for_pipeline(pipeline, spec, feature_row)
    score = float(pipeline.predict_proba(aligned)[0, 1])

    cutoff, threshold_label = resolve_model_threshold(root, spec, threshold_rule)
    decision = int(score > cutoff)

    counties_df = list_replay_counties(root)
    county_meta = counties_df.loc[counties_df['fips_code'] == fips].iloc[0].to_dict()
    provenance = classify_replay_provenance(spec, county_meta, anchor)

    return {
        'model_spec': spec,
        'county_meta': county_meta,
        'provenance': provenance,
        'anchor_utc': anchor,
        'features': features,
        'feature_row': feature_row,
        'aligned_input': aligned,
        'score': score,
        'threshold': cutoff,
        'threshold_rule': threshold_rule or spec.default_threshold_rule,
        'threshold_label': threshold_label,
        'decision': decision,
        'escalation_threshold_customers': float(features['customers_out_t']) + max(200.0, 0.5 * float(features['customers_out_t'])),
    }
