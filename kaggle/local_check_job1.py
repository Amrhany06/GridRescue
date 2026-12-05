"""Run the Job 1 national build locally on the audited 20-county pilot Bronze and check exact parity.

Usage (Windows, project root):
    $env:HADOOP_HOME = "$PWD\\artifacts\\windows-native-hadoop\\hadoop-3.3.4"
    .venv\\Scripts\\python.exe kaggle\\local_check_job1.py <scratch-dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gridrescue import national  # noqa: E402
from gridrescue.pipeline import SOURCE  # noqa: E402

STATE_ZONES = {'06': 'America/Los_Angeles', '12': 'America/New_York', '36': 'America/New_York',
               '42': 'America/New_York', '48': 'America/Chicago'}


def main(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    bronze = ds.dataset(str(ROOT / 'artifacts/modeling/county_expansion/pilot_20_20261121/bronze'),
                        format='parquet', partitioning='hive')
    paths = []
    for year in (2018, 2019, 2020, 2021):
        path = scratch / f'pilot_{year}.csv'
        if not path.exists():
            frame = ds.dataset(str(ROOT / f'artifacts/modeling/county_expansion/pilot_20_20261121/bronze/{year}'),
                               format='parquet', partitioning='hive').to_table(columns=SOURCE).to_pandas()
            frame.to_csv(path, index=False)
        paths.append(path)
    print('Bronze rows:', bronze.count_rows(), flush=True)
    reference = json.loads((ROOT / 'reports/modeling/cloud_expansion/reference_manifest.json').read_text())
    codes = sorted(c['fips_code'] for c in reference['counties'])
    zones = pd.DataFrame({'fips_code': codes, 'tz': [STATE_ZONES[c[:2]] for c in codes], 'tz_source': 'test_fixture',
                          'lat': None, 'lon': None})
    summary = national.run(paths, scratch / 'out', scratch / 'spark', zones_frame=zones, reference=reference,
                           memory='6g', threads=4)
    print(json.dumps({k: v for k, v in summary.items() if k != 'pilot_parity'}, indent=2, default=str))
    result = summary['pilot_parity']
    print('train overall:', result['train_overall'])
    print('validation overall:', result['validation_overall'])
    bad = {k: v for k, v in result['counties'].items() if not v['match']}
    print('mismatched counties:', bad or 'none')
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
