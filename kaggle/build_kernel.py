"""Package the reviewed project sources into a single private Kaggle script kernel.

Usage: python kaggle/build_kernel.py job1
Writes kaggle/build/<job>/ with the kernel script and kernel-metadata.json, ready for
`python -m kaggle kernels push -p kaggle/build/<job>`.
"""
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = 'amrhany06'
FILES = [
    'src/gridrescue/__init__.py', 'src/gridrescue/pipeline.py', 'src/gridrescue/modeling.py',
    'src/gridrescue/national.py', 'src/gridrescue/national_train.py', 'src/gridrescue/weather.py',
    'src/gridrescue/compare.py', 'src/gridrescue/context.py',
    'src/gridrescue/reliability.py', 'src/gridrescue/explain.py', 'src/gridrescue/final_test.py',
    'reports/modeling/local_improvement/history.py', 'reports/modeling/local_improvement/thresholds.py',
    'reports/modeling/cloud_expansion/cloud_core.py', 'reports/modeling/cloud_expansion/cloud_data.py',
    'reports/modeling/cloud_expansion/source_manifest.json',
    'reports/modeling/cloud_expansion/reference_manifest.json',
]
JOBS = {
    'job1': {'runner': 'kaggle/job1_runner.py', 'slug': 'gridrescue-job1-national-build',
             'title': 'GridRescue Job1 National Build', 'gpu': False},
    'job2': {'runner': 'kaggle/job2_runner.py', 'slug': 'gridrescue-job2-national-baseline',
             'title': 'GridRescue Job2 National Baseline', 'gpu': True,
             'sources': [f'{USER}/gridrescue-job1-national-build']},
    'job3': {'runner': 'kaggle/job3_runner.py', 'slug': 'gridrescue-job3-weather-build',
             'title': 'GridRescue Job3 Weather Build', 'gpu': False,
             'sources': [f'{USER}/gridrescue-job1-national-build']},
    'job3_train': {'runner': 'kaggle/job3_train_runner.py', 'slug': 'gridrescue-job3-weather-training',
                   'title': 'GridRescue Job3 Weather Training', 'gpu': True,
                   'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job3-weather-build']},
    'job4': {'runner': 'kaggle/job4_runner.py', 'slug': 'gridrescue-job4-model-comparison',
             'title': 'GridRescue Job4 Model Comparison', 'gpu': False,
             'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job5-context-build']},
    'job5': {'runner': 'kaggle/job5_runner.py', 'slug': 'gridrescue-job5-context-build',
             'title': 'GridRescue Job5 Context Build', 'gpu': False,
             'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job3-weather-build']},
    'job5_train': {'runner': 'kaggle/job5_train_runner.py', 'slug': 'gridrescue-job5-context-training',
                   'title': 'GridRescue Job5 Context Training', 'gpu': True,
                   'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job5-context-build']},
    'job5_cpu': {'runner': 'kaggle/job5_cpu_runner.py', 'slug': 'gridrescue-job5-context-training-cpu',
                 'title': 'GridRescue Job5 Context Training CPU', 'gpu': False,
                 'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job5-context-build']},
    'job6': {'runner': 'kaggle/job6_runner.py', 'slug': 'gridrescue-job6-reliability',
             'title': 'GridRescue Job6 Reliability', 'gpu': False,
             'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job5-context-build',
                         f'{USER}/' + __import__('os').environ.get('JOB6_TRAINING', 'gridrescue-job5-context-training')]},
    'job7': {'runner': 'kaggle/job7_runner.py', 'slug': 'gridrescue-job7-explain-errors',
             'title': 'GridRescue Job7 Explain Errors', 'gpu': True,
             'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job5-context-build',
                         f'{USER}/gridrescue-job5-context-training']},
    'job8': {'runner': 'kaggle/job8_runner.py', 'slug': 'gridrescue-job8-final-test-2022',
             'title': 'GridRescue Job8 Final Test 2022', 'gpu': False,
             'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job3-weather-build',
                         f'{USER}/gridrescue-job3-weather-training', f'{USER}/gridrescue-job5-context-build',
                         f'{USER}/gridrescue-job5-context-training', f'{USER}/gridrescue-job6-reliability']},
    'job7_cpu': {'runner': 'kaggle/job7_runner.py', 'slug': 'gridrescue-job7-explain-errors-cpu',
                 'title': 'GridRescue Job7 Explain Errors CPU', 'gpu': False,
                 'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job5-context-build',
                             f'{USER}/gridrescue-job5-context-training']},
    'job8_b': {'runner': 'kaggle/job8_runner.py', 'slug': 'gridrescue-job8-final-test-2022-b',
               'title': 'GridRescue Job8 Final Test 2022 B', 'gpu': False,
               'sources': [f'{USER}/gridrescue-job1-national-build', f'{USER}/gridrescue-job3-weather-build',
                           f'{USER}/gridrescue-job3-weather-training', f'{USER}/gridrescue-job5-context-build',
                           f'{USER}/gridrescue-job5-context-training', f'{USER}/gridrescue-job6-reliability']},
}


def bundle():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as packed:
        for name in FILES:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            packed.writestr(info, (ROOT / name).read_bytes())
    return buffer.getvalue()


def main(job):
    spec = JOBS[job]
    data = bundle()
    script = (ROOT / spec['runner']).read_text(encoding='utf-8')
    script = script.replace('__BUNDLE_SHA256__', hashlib.sha256(data).hexdigest())
    script = script.replace('__BUNDLE__', base64.b64encode(data).decode('ascii'))
    out = ROOT / 'kaggle/build' / job
    out.mkdir(parents=True, exist_ok=True)
    code = f'{spec["slug"]}.py'
    (out / code).write_text(script, encoding='utf-8', newline='\n')
    metadata = {
        'id': f'{USER}/{spec["slug"]}', 'title': spec['title'], 'code_file': code, 'language': 'python',
        'kernel_type': 'script', 'is_private': True, 'enable_gpu': spec['gpu'], 'enable_tpu': False,
        'enable_internet': True, 'dataset_sources': [], 'competition_sources': [],
        'kernel_sources': spec.get('sources', []),
        'model_sources': [],
    }
    if spec['gpu']:
        metadata['machine_shape'] = 'NvidiaTeslaT4'
    (out / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Built {out / code} ({len(script):,} bytes, bundle sha256 {hashlib.sha256(data).hexdigest()[:12]})')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'job1')
