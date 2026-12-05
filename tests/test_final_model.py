"""The frozen model reloads in a fresh process, reproduces its reference scores, and rejects bad input clearly."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / 'models' / 'final'
sys.path.insert(0, str(ROOT / 'src'))
from gridrescue.final_model import FinalModel, InputError  # noqa: E402

pytestmark = pytest.mark.skipif(not (FINAL / 'metadata.json').exists(), reason='models/final not present')


@pytest.fixture(scope='module')
def model():
    return FinalModel.load(FINAL)


@pytest.fixture(scope='module')
def reference():
    return pd.read_csv(FINAL / 'reference_rows.csv', dtype={'fips_code': str})


def test_fresh_process_reproduces_reference_scores():
    code = (
        'import sys, json, numpy as np, pandas as pd\n'
        f'sys.path.insert(0, {str(ROOT / "src")!r})\n'
        'from gridrescue.final_model import FinalModel\n'
        f'm = FinalModel.load({str(FINAL)!r})\n'
        f'r = pd.read_csv({str(FINAL / "reference_rows.csv")!r}, dtype={{"fips_code": str}})\n'
        'out = m.predict(r)\n'
        'same = np.array_equal(out.raw_score.to_numpy(np.float32), r.expected_raw_score.to_numpy(np.float32))\n'
        'print(json.dumps({"same": bool(same), "rows": len(r), "alerts": int(out.alert.sum())}))\n')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report['same'] and report['rows'] == 500


def test_metadata_matches_model(model):
    meta = model.metadata
    assert len(meta['features']) == 63 and meta['trees'] == meta['best_iteration'] + 1 == 773
    assert 0 < meta['threshold'] < 1
    assert meta['results']['test_2022'].startswith('not yet run')


def test_calibration_is_monotone_and_bounded(model):
    grid = np.linspace(0, 1, 2001)
    p = model.calibrate(grid)
    assert np.all(np.diff(p) >= 0) and p.min() >= 0 and p.max() <= 1


def test_column_order_and_extra_columns_do_not_matter(model, reference):
    shuffled = reference[list(reversed(reference.columns))].assign(unused=1.0)
    assert np.array_equal(model.score(shuffled), model.score(reference))


def test_missing_optional_values_are_scored(model, reference):
    frame = reference.head(20).copy()
    frame[['wx_temp_c', 'lag_60m', 'county_customers', 'nbr_out_t']] = np.nan
    assert np.isfinite(model.score(frame)).all()


@pytest.mark.parametrize('change, message', [
    (lambda f: f.drop(columns=['pct_out_t']), 'missing: pct_out_t'),
    (lambda f: f.assign(customers_out_t=np.nan), 'customers_out_t: 5 missing'),
    (lambda f: f.assign(local_hour=24), 'local_hour: 5 value(s) above 23'),
    (lambda f: f.assign(local_weekday=0), 'local_weekday: 5 value(s) below 1'),
    (lambda f: f.assign(warn_tornado=2), 'warn_tornado: must be 0 or 1'),
    (lambda f: f.assign(lag_15m_missing=0.5), 'lag_15m_missing: must be 0 or 1'),
    (lambda f: f.assign(nbr_out_t=np.inf), 'nbr_out_t: 5 infinite'),
    (lambda f: f.assign(lat='forty'), 'lat: must be numeric'),
    (lambda f: f.assign(slots_24h=12.5), 'slots_24h: must be whole numbers'),
])
def test_bad_input_is_rejected_with_a_clear_message(model, reference, change, message):
    with pytest.raises(InputError, match=None) as error:
        model.predict(change(reference.head(5).copy()))
    assert message in str(error.value)


def test_non_dataframe_and_empty_input_are_rejected(model, reference):
    with pytest.raises(InputError):
        model.predict(reference.head(5).to_numpy())
    with pytest.raises(InputError):
        model.predict(reference.head(0))


def test_changed_model_file_is_refused(tmp_path):
    for name in ('metadata.json', 'reference_rows.csv'):
        (tmp_path / name).write_bytes((FINAL / name).read_bytes())
    data = bytearray((FINAL / 'context_all.ubj').read_bytes())
    data[-10] ^= 1
    (tmp_path / 'context_all.ubj').write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match='SHA-256'):
        FinalModel.load(tmp_path)
