"""Run the Job 5a context build locally on the pilot Silver/Gold and check it against a direct pandas recomputation.

Usage (Windows, project root, after local_check_job1.py and local_check_job3.py):
    $env:HADOOP_HOME = "$PWD\\artifacts\\windows-native-hadoop\\hadoop-3.3.4"
    .venv\\Scripts\\python.exe kaggle\\local_check_job5.py <job1-scratch> <job3-scratch> <scratch>

Checks: row count and every earlier column unchanged; on sampled anchors, history, share and neighbour features equal
a pandas recomputation that uses only records at or before the anchor time.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gridrescue import context  # noqa: E402


def frame(path):
    return ds.dataset(str(path), format='parquet', partitioning='hive').to_table().to_pandas()


def epoch(series):
    values = series.dt.tz_localize('UTC') if series.dt.tz is None else series
    return ((values - pd.Timestamp('1970-01-01', tz='UTC')) // pd.Timedelta(seconds=1)).to_numpy()


def main(job1, job3, scratch):
    silver_path, gold_path = job1 / 'out' / 'silver', job3 / 'out' / 'gold'
    summary = context.run(silver_path, gold_path, scratch / 'out', scratch, memory='6g', threads=4)
    print(summary)
    before, after = frame(gold_path), frame(scratch / 'out' / 'gold')
    assert len(before) == len(after), (len(before), len(after))
    key = ['fips_code', 'timestamp']
    before, after = before.sort_values(key, ignore_index=True), after.sort_values(key, ignore_index=True)
    for column in before.columns:
        if column != 'state_fips':
            assert (before[column].astype(str) == after[column].astype(str)).all(), column
    print('Row count and all earlier columns unchanged')

    silver = frame(silver_path)
    silver['epoch'] = epoch(silver.timestamp)
    by_county = {c: g.sort_values('epoch') for c, g in silver.groupby('fips_code')}
    static = pd.read_csv(scratch / 'out' / 'county_static.csv', dtype={'fips_code': str}).set_index('fips_code')
    pairs = pd.read_csv(scratch / 'out' / 'adjacency_pairs.csv', dtype=str)
    after['epoch'] = epoch(after.timestamp)
    sample = after.sample(1500, random_state=1)
    for row in sample.itertuples():
        own = by_county[row.fips_code]
        past = own[(own.epoch > row.epoch - context.DAY) & (own.epoch <= row.epoch)]
        assert np.isclose(row.peak_24h, past.customers_out.max()), 'peak_24h'
        assert np.isclose(row.slots_24h, len(past)), 'slots_24h'
        assert np.isclose(row.mean_24h, past.customers_out.sum() / 96, rtol=1e-5), 'mean_24h'
        upto = own[own.epoch <= row.epoch].epoch.to_numpy()
        gaps = np.flatnonzero(np.diff(upto) > context.SLOT)
        start = upto[gaps[-1] + 1] if len(gaps) else upto[0]
        assert np.isclose(row.episode_minutes, (row.epoch - start) / 60), 'episode_minutes'
        customers = static.county_customers.get(row.fips_code, np.nan)
        assert np.isclose(row.pct_out_t, row.customers_out_t / customers, rtol=1e-5, equal_nan=True), 'pct_out_t'
        neighbours = pairs[pairs.county == row.fips_code].neighbour
        near = silver[silver.fips_code.isin(neighbours)]
        now = near[near.epoch == row.epoch].customers_out.sum()
        earlier = near[near.epoch == row.epoch - 3600].customers_out.sum()
        assert np.isclose(row.nbr_out_t, now) and np.isclose(row.nbr_out_60m, earlier), 'neighbours'
        assert np.isclose(row.nbr_delta_60m, now - earlier), 'nbr_delta_60m'
        state = silver[(silver.fips_code.str[:2] == row.fips_code[:2]) & (silver.epoch == row.epoch)]
        assert np.isclose(row.state_out_t, state.customers_out.sum(), rtol=1e-6), 'state_out_t'
    print(f'Feature recomputation matches on {len(sample):,} sampled anchors')
    print(after[context.FEATURES].describe().T.round(2).to_string())
    print('LOCAL JOB 5A CHECK PASSED')


if __name__ == '__main__':
    main(*(Path(a).resolve() for a in sys.argv[1:4]))
