"""Run the Job 3a weather build locally on the 20-county pilot Gold from kaggle/local_check_job1.py.

Usage (Windows, project root, after local_check_job1.py):
    $env:HADOOP_HOME = "$PWD\\artifacts\\windows-native-hadoop\\hadoop-3.3.4"
    .venv\\Scripts\\python.exe kaggle\\local_check_job3.py <job1-scratch-dir> <scratch-dir> [years...]

Checks: row count unchanged, every Job 1 column unchanged, the station hour used is at least 30 minutes old,
and warning flags match a direct pandas recomputation from the intervals.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gridrescue import weather  # noqa: E402


def main(job1, scratch, years):
    gold = job1 / 'out' / 'gold'
    observed = ds.dataset(str(gold), format='parquet', partitioning='hive').to_table().to_pandas()
    codes = sorted(observed.fips_code.unique())
    counties = pd.read_csv(ROOT / 'kaggle/results/job1/national/county_time_zones.csv', dtype={'fips_code': str})
    counties = counties[counties.fips_code.isin(codes)]
    summary = weather.run(gold, counties, scratch / 'out', scratch, memory='6g', threads=4, years=years)
    print(json.dumps(summary, indent=2, default=str))
    joined = ds.dataset(str(scratch / 'out' / 'gold'), format='parquet', partitioning='hive').to_table().to_pandas()
    assert len(joined) == len(observed), (len(joined), len(observed))
    key = ['fips_code', 'timestamp']
    left = observed.sort_values(key, ignore_index=True)
    right = joined.sort_values(key, ignore_index=True)
    for column in observed.columns:
        if column == 'state_fips':
            continue
        same = (left[column].astype(str) == right[column].astype(str)).all()
        assert same, f'Job 1 column changed: {column}'
    print('Row count and all Job 1 columns unchanged')

    # Station features must come from the ISD-Lite hour floor(t) - 1h for the county's chosen station.
    station = pd.read_csv(scratch / 'out' / 'county_station.csv', dtype={'fips_code': str})
    sample = right.sample(2000, random_state=0).merge(station[['fips_code', 'station']], on='fips_code', how='left')
    epoch = weather.seconds(sample.timestamp.dt.tz_localize('UTC') if sample.timestamp.dt.tz is None
                            else sample.timestamp)
    sample['hour_epoch'] = (epoch // 3600) * 3600 - 3600
    assert ((epoch - sample.hour_epoch) >= 3600).all()
    checked = 0
    for name, group in sample.dropna(subset=['station']).groupby('station'):
        hourly = pd.read_parquet(scratch / 'out' / 'station_hour' / f'{name}.parquet').set_index('hour_epoch')
        expected = hourly.reindex(group.hour_epoch).wx_wind_ms.to_numpy()
        np.testing.assert_allclose(group.wx_wind_ms.to_numpy(), expected, equal_nan=True)
        checked += len(group)
    print(f'Station lag check passed on {checked:,} sampled rows')

    # Warning flags: recompute directly from intervals for every row.
    intervals = pd.read_parquet(scratch / 'out' / 'warning_intervals.parquet')
    intervals = intervals[intervals.fips_code.isin(codes)]
    epoch_all = weather.seconds(right.timestamp.dt.tz_localize('UTC') if right.timestamp.dt.tz is None
                                else right.timestamp).to_numpy()
    for group in weather.GROUPS:
        expected = np.zeros(len(right), bool)
        for row in intervals[intervals.group == group].itertuples():
            expected |= ((right.fips_code.to_numpy() == row.fips_code) & (epoch_all >= row.start_epoch)
                         & (epoch_all < row.end_epoch))
        got = right[group].to_numpy() == 1
        assert (got == expected).all(), (group, int((got != expected).sum()))
        print(f'{group}: {int(expected.sum()):,} active rows match')
    print('LOCAL JOB 3A CHECK PASSED')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),
         tuple(int(y) for y in sys.argv[3:]) or weather.YEARS)
