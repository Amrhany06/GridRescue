"""Load and use the frozen GridRescue model (`models/final/`): input checks, raw score, calibrated probability, alert.

The frozen model is the national `context_all` XGBoost booster from Job 5b (63 features: outage history, local
calendar, coordinates, nearest-station weather, active NWS warnings, 24-hour history, customer share and neighbouring
counties), cut to its early-stopping round so every XGBoost version scores it the same way. The isotonic calibrator
from Job 6 (fitted on the Q4 2020 tuning block) is stored as plain numbers and applied with `np.interp`, so no
scikit-learn pickle is needed. The alert threshold is the Q4 2020 cut at 50% recall.

Usage:
    from gridrescue.final_model import FinalModel
    model = FinalModel.load()                  # checks file hash, feature names and tree count
    result = model.predict(frame)              # frame: pandas DataFrame with the 63 feature columns
    result[['raw_score', 'probability', 'alert']]
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[2] / 'models' / 'final'

# Columns that must be present and not missing: every Gold row has them by construction.
REQUIRED = ['customers_out_t', 'local_hour', 'local_weekday', 'local_month', 'lat', 'lon']
BINARY_SUFFIX = '_missing'
BINARY = ['warn_severe_tstorm', 'warn_tornado', 'warn_convective_watch', 'warn_flood', 'warn_winter', 'warn_wind',
          'warn_tropical', 'warn_heat']
# (low, high, integer) bounds by meaning, not by what the training data happened to contain. None = open.
BOUNDS = {
    'customers_out_t': (1, None, False), 'lag_15m': (0, None, False), 'lag_60m': (0, None, False),
    'lag_120m': (0, None, False), 'lag_180m': (0, None, False), 'rolling_mean_60m': (0, None, False),
    'rolling_variance_60m': (0, None, False), 'rolling_max_180m': (0, None, False),
    'history_slots_60m': (0, 5, True), 'reporting_coverage_180m': (0, 1, False),
    'relative_growth_180m': (-1, None, False),
    'local_hour': (0, 23, True), 'local_weekday': (1, 7, True), 'local_month': (1, 12, True),
    'n_changes_180m': (0, 12, True), 'n_increases_180m': (0, 12, True), 'n_change_pairs_180m': (0, 12, True),
    'lat': (-90, 90, False), 'lon': (-180, 180, False),
    'wx_wind_ms': (0, None, False), 'wx_wind_max_3h': (0, None, False), 'wx_precip_1h': (0, None, False),
    'wx_precip_6h': (0, None, False), 'wx_station_km': (0, 150, False),
    'wx_temp_c': (-90, 60, False), 'wx_dewpoint_c': (-90, 60, False),
    'warn_count': (0, None, True), 'warn_windtag_max': (0, None, False),
    'episode_minutes': (0, None, False), 'peak_24h': (0, None, False), 'mean_24h': (0, None, False),
    'slots_24h': (0, 96, True), 'county_customers': (1, None, False), 'pct_out_t': (0, None, False),
    'pct_peak_24h': (0, None, False), 'nbr_count': (0, None, True), 'nbr_out_t': (0, None, False),
    'nbr_out_60m': (0, None, False), 'nbr_counties_out_t': (0, None, True), 'nbr_pct_out_t': (0, None, False),
    'state_out_t': (0, None, False),
}


class InputError(ValueError):
    """The input cannot be scored as given; the message lists every problem found."""


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class FinalModel:
    def __init__(self, booster, metadata):
        self.booster, self.metadata = booster, metadata
        self.features = list(metadata['features'])
        self.threshold = float(metadata['threshold'])
        self._cal_x = np.asarray(metadata['calibration']['x_thresholds'], np.float64)
        self._cal_y = np.asarray(metadata['calibration']['y_thresholds'], np.float64)

    @classmethod
    def load(cls, directory=DEFAULT_DIR):
        import xgboost as xgb

        directory = Path(directory)
        metadata = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        path = directory / metadata['model_file']
        if sha256(path) != metadata['model_sha256']:
            raise RuntimeError(f'{path} does not match the SHA-256 in metadata.json: the model file was changed')
        major = int(xgb.__version__.split('.')[0])
        if major < 2:
            raise RuntimeError(f'xgboost {xgb.__version__} is too old; the model was trained with '
                               f'{metadata["versions"]["xgboost_trained"]} (need 2.0 or newer)')
        booster = xgb.Booster()
        booster.load_model(str(path))
        booster.set_param({'device': 'cpu', 'nthread': 0})
        if list(booster.feature_names or []) != metadata['features']:
            raise RuntimeError('feature names stored in the booster differ from metadata.json')
        if booster.num_boosted_rounds() != metadata['trees']:
            raise RuntimeError(f'expected {metadata["trees"]} trees, found {booster.num_boosted_rounds()}')
        return cls(booster, metadata)

    def validate(self, frame):
        """Return the features as a float32 matrix in model order, or raise InputError listing every problem."""
        if not isinstance(frame, pd.DataFrame):
            raise InputError('input must be a pandas DataFrame with named feature columns')
        if len(frame) == 0:
            raise InputError('input has no rows')
        problems = []
        missing = [c for c in self.features if c not in frame.columns]
        if missing:
            raise InputError(f'{len(missing)} feature column(s) missing: {", ".join(missing)}')
        values = {}
        for name in self.features:
            column = frame[name]
            if pd.api.types.is_bool_dtype(column):
                column = column.astype(np.int8)
            if not pd.api.types.is_numeric_dtype(column):
                problems.append(f'{name}: must be numeric, got {column.dtype}')
                continue
            data = column.to_numpy(dtype=np.float64, na_value=np.nan)
            values[name] = data
            if np.isinf(data).any():
                problems.append(f'{name}: {int(np.isinf(data).sum())} infinite value(s)')
            present = data[~np.isnan(data)]
            if name in REQUIRED and len(present) < len(data):
                problems.append(f'{name}: {len(data) - len(present)} missing value(s); this column is required')
            if name.endswith(BINARY_SUFFIX) or name in BINARY:
                bad = ~np.isin(present, (0, 1))
                if bad.any():
                    problems.append(f'{name}: must be 0 or 1, found {np.unique(present[bad])[:5].tolist()}')
                continue
            if name in BOUNDS and len(present):
                low, high, integer = BOUNDS[name]
                if low is not None and (present < low).any():
                    problems.append(f'{name}: {int((present < low).sum())} value(s) below {low} '
                                    f'(min {present.min():g})')
                if high is not None and (present > high).any():
                    problems.append(f'{name}: {int((present > high).sum())} value(s) above {high} '
                                    f'(max {present.max():g})')
                if integer and (present != np.round(present)).any():
                    problems.append(f'{name}: must be whole numbers')
        if problems:
            raise InputError('input failed checks:\n  ' + '\n  '.join(problems))
        return np.column_stack([values[name] for name in self.features]).astype(np.float32)

    def score(self, frame):
        """Raw model score (ranking quality; already close to a probability)."""
        X = self.validate(frame)
        return self.booster.inplace_predict(X, iteration_range=(0, self.metadata['trees'])).astype(np.float64)

    def calibrate(self, raw):
        """Isotonic calibration from Job 6 (step function; scores outside the fitted range are clipped)."""
        return np.interp(np.asarray(raw, np.float64), self._cal_x, self._cal_y)

    def explain(self, frame):
        """Exact TreeSHAP contributions in log-odds, one column per feature plus 'base'; each row sums to logit(raw)."""
        import xgboost as xgb

        X = self.validate(frame)
        matrix = xgb.DMatrix(X, feature_names=self.features)
        values = self.booster.predict(matrix, pred_contribs=True, iteration_range=(0, self.metadata['trees']))
        return pd.DataFrame(values, columns=self.features + ['base'], index=frame.index)

    def predict(self, frame):
        raw = self.score(frame)
        return pd.DataFrame({'raw_score': raw, 'probability': self.calibrate(raw), 'alert': raw >= self.threshold},
                            index=frame.index)
