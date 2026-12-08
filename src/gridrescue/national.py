"""Job 1: nationwide Spark build of Silver, eligible features, labels and coverage (2018-2021).

The cleaning, exact-lag features, complete-window labels and extended history reuse the audited
functions in ``pipeline.py`` and ``local_improvement/history.py`` unchanged. This module only adds:

* local calendar fields (hour, weekday, month) from each county's IANA time zone, including DST;
* past-only reporting-change counts over the last three hours;
* per-state processing with restartable outputs, coverage tables and a 20-county parity check.

No 2022 data is read unless the one-time final test asks for the test split. Future observations are used only to
build ``candidate_y``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import Window, functions as F

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / 'src', ROOT / 'reports/modeling/local_improvement', ROOT / 'reports/modeling/cloud_expansion'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from gridrescue.modeling import FEATURE_COLUMNS  # noqa: E402
from gridrescue.pipeline import audit_labels, clean, features, read_source  # noqa: E402
from history import ADDED as HISTORY_COLUMNS, history_features, validate_silver  # noqa: E402
from cloud_data import fingerprint, spark_session  # noqa: E402

LOCAL_COLUMNS = ['local_hour', 'local_weekday', 'local_month']
CHANGE_COLUMNS = ['n_changes_180m', 'n_increases_180m', 'n_change_pairs_180m']
FEATURES = FEATURE_COLUMNS + HISTORY_COLUMNS + LOCAL_COLUMNS + CHANGE_COLUMNS
OUTPUT_COLUMNS = ['fips_code', 'state', 'county', 'timestamp', 'year', 'split', 'candidate_y', 'future_slots',
                  'tz', *FEATURES]


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def county_time_zones(gazetteer, observed_fips):
    """Map every observed FIPS to an IANA zone from its Census interior point, else its state's zone."""
    from timezonefinder import TimezoneFinder

    finder = TimezoneFinder()
    table = gazetteer.rename(columns=str.strip)
    table = pd.DataFrame({'fips_code': table.GEOID.astype(str).str.zfill(5),
                          'lat': table.INTPTLAT.astype(float), 'lon': table.INTPTLONG.astype(float)})
    table['tz'] = [finder.timezone_at(lat=lat, lng=lon) for lat, lon in zip(table.lat, table.lon)]
    table['tz_source'] = 'census_interior_point'
    table = table[table.fips_code.isin(observed_fips) & table.tz.notna()]
    by_state = (table.assign(state_fips=table.fips_code.str[:2]).groupby('state_fips').tz
                .agg(lambda zones: zones.value_counts().index[0]))
    missing = sorted(set(observed_fips) - set(table.fips_code))
    fallback = pd.DataFrame({'fips_code': missing})
    fallback['tz'] = fallback.fips_code.str[:2].map(by_state)
    fallback['tz_source'] = 'state_majority'
    unresolved = fallback.tz.isna()
    fallback.loc[unresolved, ['tz', 'tz_source']] = ['UTC', 'unresolved_utc']
    return pd.concat([table, fallback], ignore_index=True).sort_values('fips_code', ignore_index=True)


def change_features(silver):
    """Count observed report changes and increases among consecutive slots in the past three hours."""
    current = F.col('customers_out').cast('double')
    by_county = Window.partitionBy('fips_code').orderBy(F.unix_timestamp('timestamp'))
    steps = silver.select('fips_code', 'timestamp', current.alias('_current'),
                          F.max(current).over(by_county.rangeBetween(-900, -900)).alias('_previous'))
    steps = (steps.withColumn('_changed', (F.col('_current') != F.col('_previous')).cast('int'))
             .withColumn('_increased', (F.col('_current') > F.col('_previous')).cast('int')))
    # Twelve consecutive pairs fit in the inclusive 3-hour lookback ending at the anchor.
    past = by_county.rangeBetween(-9900, 0)
    return steps.select('fips_code', 'timestamp',
                        F.sum('_changed').over(past).alias('n_changes_180m'),
                        F.sum('_increased').over(past).alias('n_increases_180m'),
                        F.count('_changed').over(past).alias('n_change_pairs_180m'))


def eligible_state(silver, zones, splits=('train', 'validation')):
    """Return complete-label anchors of the given splits with every predictor for one state's counties."""
    base = audit_labels(features(silver))
    for feature in ('lag_15m', 'lag_60m', 'delta_60m'):
        base = base.withColumn(f'{feature}_missing', F.col(feature).isNull().cast('double'))
    eligible = base.where(F.col('candidate_y').isin(0, 1) & F.col('split').isin(*splits))
    eligible = (eligible.join(history_features(silver), ['fips_code', 'timestamp'], 'left')
                .join(change_features(silver), ['fips_code', 'timestamp'], 'left')
                .join(F.broadcast(zones), 'fips_code', 'left'))
    local = F.from_utc_timestamp('timestamp', F.col('tz'))
    return (eligible.withColumn('local_hour', F.hour(local)).withColumn('local_weekday', F.dayofweek(local))
            .withColumn('local_month', F.month(local)).withColumn('year', F.year('timestamp'))
            .select(*OUTPUT_COLUMNS))


def build_silver(spark, raw_paths, out):
    target = out / 'silver'
    if (target / '_SUCCESS').exists():
        log('Silver already complete; reusing it')
        return json.loads((out / 'silver_stats.json').read_text(encoding='utf-8'))
    raw = read_source(spark, raw_paths)
    silver, rejected, stats = clean(raw)
    log(f'Cleaned: {stats}')
    reasons = {row.reason: row['count'] for row in rejected.groupBy('reason').count().collect()}
    (silver.withColumn('state_fips', F.substring('fips_code', 1, 2))
     .repartition('state_fips').write.mode('overwrite').partitionBy('state_fips').parquet(str(target)))
    silver.unpersist()
    stats = {**stats, 'rejected_by_reason': reasons}
    (out / 'silver_stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    return stats


def coverage_table(silver):
    """County-month report counts from clean Silver; no labels are involved."""
    return (silver.groupBy('fips_code', F.year('timestamp').alias('year'), F.month('timestamp').alias('month'))
            .agg(F.count('*').alias('reports'), F.sum((F.col('customers_out') > 0).cast('int')).alias('positive_reports'),
                 F.first('state').alias('state'), F.first('county').alias('county'),
                 F.countDistinct('state', 'county').alias('name_variants'))
            .toPandas().sort_values(['fips_code', 'year', 'month'], ignore_index=True))


def parity(out, reference):
    """Compare per-county row/label fingerprints with the audited 20-county pilot."""
    import pyarrow.dataset as ds

    seen = sorted(c['fips_code'] for c in reference['counties'] if c['role'] == 'seen')
    every = sorted(c['fips_code'] for c in reference['counties'])
    dataset = ds.dataset(str(out / 'gold'), format='parquet', partitioning='hive')
    frame = dataset.to_table(columns=['fips_code', 'timestamp', 'candidate_y', 'split'],
                             filter=ds.field('fips_code').isin(every)).to_pandas()
    frame['timestamp'] = pd.to_datetime(frame.timestamp, utc=True)
    frame['candidate_y'] = frame.candidate_y.astype(int)
    result = {'counties': {}, 'passed': True}
    for split, codes in (('train', seen), ('validation', every)):
        part = frame[(frame.split == split) & frame.fips_code.isin(codes)]
        expected = reference[split]['overall']
        actual = fingerprint(part) if len(part) else {'rows': 0, 'positive': 0, 'sha256': None}
        ok = actual == expected
        result[f'{split}_overall'] = {'expected': expected, 'actual': actual, 'match': ok}
        result['passed'] &= ok
        for code in codes:
            got = part[part.fips_code == code]
            actual = fingerprint(got) if len(got) else {'rows': 0, 'positive': 0, 'sha256': None}
            ok = actual == reference[split]['by_county'][code]
            result['counties'][f'{split}/{code}'] = {'match': ok, 'rows': actual['rows'],
                                                     'expected_rows': reference[split]['by_county'][code]['rows']}
            result['passed'] &= ok
    return result


def run(raw_paths, out, scratch, zones_frame=None, gazetteer=None, reference=None, memory='20g', threads=4,
        states=None, splits=('train', 'validation')):
    """Build everything into ``out``. Completed states are skipped on restart."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    spark = spark_session(scratch, memory=memory, threads=threads)
    try:
        stats = build_silver(spark, raw_paths, out)
        silver_all = spark.read.parquet(str(out / 'silver'))
        if not (out / 'coverage.csv').exists():
            coverage_table(silver_all).to_csv(out / 'coverage.csv', index=False)
            log('Coverage table written')
        observed = sorted(r.fips_code for r in silver_all.select('fips_code').distinct().collect())
        if zones_frame is None:
            zones_frame = county_time_zones(gazetteer, observed)
        zones_frame.to_csv(out / 'county_time_zones.csv', index=False)
        log(f'Time zones: {zones_frame.tz_source.value_counts().to_dict()}')
        zones = spark.createDataFrame(zones_frame[['fips_code', 'tz']])
        all_states = sorted(r.state_fips for r in silver_all.select('state_fips').distinct().collect())
        counts = []
        for code in states or all_states:
            target = out / 'gold' / f'state_fips={code}'
            if not (target / '_SUCCESS').exists():
                begin = time.time()
                silver = silver_all.where(F.col('state_fips') == code).drop('state_fips')
                fips = [r.fips_code for r in silver.select('fips_code').distinct().collect()]
                validate_silver(silver, fips, end='2023-01-01' if 'test' in splits else '2022-01-01')
                eligible_state(silver, zones, splits).coalesce(4).write.mode('overwrite').parquet(str(target))
                log(f'State {code}: {len(fips)} counties in {time.time() - begin:,.0f}s')
            written = spark.read.parquet(str(target))
            counts.extend(r.asDict() for r in written.groupBy('fips_code', 'year', 'split').agg(
                F.count('*').alias('rows'), F.sum('candidate_y').alias('positives')).collect())
        counts = pd.DataFrame(counts).sort_values(['fips_code', 'year'], ignore_index=True)
        counts.to_csv(out / 'eligible_counts.csv', index=False)
        summary = {'silver': stats, 'features': FEATURES, 'states': len(states or all_states),
                   'counties': int(counts.fips_code.nunique()), 'eligible_rows': int(counts.rows.sum()),
                   'eligible_positives': int(counts.positives.sum()),
                   'eligible_by_split': counts.groupby('split').rows.sum().astype(int).to_dict(),
                   'seconds': round(time.time() - started, 1)}
        if reference is not None:
            summary['pilot_parity'] = parity(out, reference)
            log(f'Pilot parity passed: {summary["pilot_parity"]["passed"]}')
        (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
        log(f'Done: {summary["eligible_rows"]:,} eligible rows from {summary["counties"]:,} counties')
        return summary
    finally:
        spark.stop()
