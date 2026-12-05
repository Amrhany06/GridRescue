"""Job 5: as-of outage context features for every eligible anchor (2018-2021).

Three groups, all computed from EAGLE-I records at or before the anchor time t (EAGLE-I stores only counties with
customers_out > 0, so a missing county-slot means no reported outage):

* History (own county): minutes since the current outage episode began (consecutive 15-minute records), peak,
  mean and number of reported slots over the past 24 hours.
* Customer share: EAGLE-I modelled customers per county (MCC.csv, same Figshare article); share of customers out
  now and at the 24-hour peak.
* Neighbours (Census county adjacency, 2010 and 2023 files merged so pre- and post-2022 codes both resolve):
  customers out in adjacent counties now and 60 minutes earlier, their change, how many are reporting outages,
  their share out; plus the whole state's customers out now and its 60-minute change.
"""
from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path

import pandas as pd

SOURCES = {
    'mcc': ('https://ndownloader.figshare.com/files/42547708',
            'd7fbe0d60ea71273f68bd744408059491fbc7f85b6254882d17783d7762bf65e'),
    'adjacency_2010': ('https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2010.txt',
                       'b6df774db9ad5b94c47036379e207dd4622e46ef22c01ca2b7603453a4901014'),
    'adjacency_2023': ('https://www2.census.gov/geo/docs/reference/county_adjacency/county_adjacency2023.txt',
                       'df62fedd7d27528af7fd870c7ec92232fb2d6bea3ec6cbc9928946b78e128f64'),
}
HISTORY = ['episode_minutes', 'peak_24h', 'mean_24h', 'slots_24h']
SHARE = ['county_customers', 'pct_out_t', 'pct_peak_24h']
NEIGHBOURS = ['nbr_count', 'nbr_out_t', 'nbr_out_60m', 'nbr_delta_60m', 'nbr_counties_out_t', 'nbr_pct_out_t',
              'state_out_t', 'state_delta_60m']
FEATURES = HISTORY + SHARE + NEIGHBOURS
DAY = 86_400
SLOT = 900


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def fetch(name, cache):
    """Download once and verify the pinned SHA-256."""
    import requests

    url, sha256 = SOURCES[name]
    path = cache / f'{name}.txt'
    if not path.exists():
        for attempt in range(5):
            try:
                response = requests.get(url, timeout=120)
                response.raise_for_status()
                path.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        path.unlink()
        raise ValueError(f'{name} does not match its pinned SHA-256')
    return data.decode('latin-1')


def customers(text):
    table = pd.read_csv(io.StringIO(text.lstrip('﻿').lstrip('ï»¿')))
    table.columns = ['fips_code', 'county_customers']
    table = table[table.fips_code.astype(str).str.strip().str.isdigit()].copy()  # drops the 'Grand Total' row
    table['fips_code'] = table.fips_code.astype(int).astype(str).str.zfill(5)
    table['county_customers'] = pd.to_numeric(table.county_customers, errors='coerce')
    return table[table.county_customers > 0].drop_duplicates('fips_code')


def adjacency(text_2010, text_2023):
    """Directed neighbour pairs (county, neighbour), self-pairs removed, both vintages merged."""
    old = pd.read_csv(io.StringIO(text_2010), sep='\t', header=None, dtype=str,
                      names=['county_name', 'county', 'neighbour_name', 'neighbour'])
    old['county'] = old.county.ffill()
    new = pd.read_csv(io.StringIO(text_2023), sep='|', dtype=str)
    new.columns = ['county_name', 'county', 'neighbour_name', 'neighbour']
    pairs = pd.concat([old, new])[['county', 'neighbour']].dropna()
    pairs = pairs.apply(lambda c: c.str.strip().str.zfill(5))
    return pairs[pairs.county != pairs.neighbour].drop_duplicates(ignore_index=True)


def history(silver):
    """Own-county 24-hour history and episode age for every Silver record."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    ordered = Window.partitionBy('fips_code').orderBy('epoch')
    day = ordered.rangeBetween(-(DAY - SLOT), 0)
    rows = (silver.withColumn('previous', F.lag('epoch').over(ordered))
            .withColumn('new_episode', (F.col('previous').isNull() | (F.col('epoch') - F.col('previous') > SLOT))
                        .cast('int'))
            .withColumn('episode', F.sum('new_episode').over(ordered.rowsBetween(Window.unboundedPreceding, 0))))
    episode = Window.partitionBy('fips_code', 'episode')
    return rows.select(
        'fips_code', 'epoch',
        ((F.col('epoch') - F.min('epoch').over(episode)) / 60).cast('float').alias('episode_minutes'),
        F.max('customers_out').over(day).cast('float').alias('peak_24h'),
        (F.sum('customers_out').over(day) / (DAY / SLOT)).cast('float').alias('mean_24h'),
        F.count('*').over(day).cast('float').alias('slots_24h'))


def run(silver_path, gold_path, out, scratch, memory='18g', threads=4):
    import sys

    from pyspark.sql import functions as F

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'reports/modeling/cloud_expansion'))
    from cloud_data import spark_session

    out.mkdir(parents=True, exist_ok=True)
    cache = scratch / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    counts = customers(fetch('mcc', cache))
    pairs = adjacency(fetch('adjacency_2010', cache), fetch('adjacency_2023', cache))
    pairs = pairs.merge(counts.rename(columns={'fips_code': 'neighbour', 'county_customers': 'nbr_customers'}),
                        on='neighbour', how='left')
    static = (pairs.groupby('county').agg(nbr_count=('neighbour', 'size'), nbr_customers=('nbr_customers', 'sum'))
              .reset_index().rename(columns={'county': 'fips_code'}))
    static = counts.merge(static, on='fips_code', how='outer')
    static.to_csv(out / 'county_static.csv', index=False)
    pairs[['county', 'neighbour']].to_csv(out / 'adjacency_pairs.csv', index=False)
    summary = {'mcc_counties': int(len(counts)), 'adjacency_pairs': int(len(pairs)),
               'sources': {k: v[0] for k, v in SOURCES.items()}}

    spark = spark_session(scratch / 'spark', memory=memory, threads=threads)
    try:
        silver = (spark.read.parquet(str(silver_path))
                  .select('fips_code', F.unix_timestamp('timestamp').alias('epoch'), 'customers_out', 'state_fips',
                          F.substring('fips_code', 1, 2).alias('state')))
        state_path = scratch / 'state_totals'
        if not (state_path / '_SUCCESS').exists():
            totals = silver.groupBy('state', 'epoch').agg(F.sum('customers_out').cast('double').alias('state_out_t'))
            earlier = totals.select('state', (F.col('epoch') + 3600).alias('epoch'),
                                    F.col('state_out_t').alias('state_out_60m'))
            (totals.join(earlier, ['state', 'epoch'], 'left')
             .select('state', 'epoch', 'state_out_t',
                     (F.col('state_out_t') - F.coalesce('state_out_60m', F.lit(0.0))).alias('state_delta_60m'))
             .write.mode('overwrite').partitionBy('state').parquet(str(state_path)))
        static_frame = spark.createDataFrame(static.astype({'fips_code': str}).fillna({'nbr_count': 0}))
        pair_frame = spark.createDataFrame(pairs[['county', 'neighbour']])
        parts = sorted(gold_path.glob('state_fips=*'))
        for part in parts:
            target = out / 'gold' / part.name
            if (target / '_SUCCESS').exists():
                continue
            began = time.time()
            rows = spark.read.parquet(str(part)).withColumn('epoch', F.unix_timestamp('timestamp'))
            state = rows.select(F.substring('fips_code', 1, 2).alias('s')).first().s
            own = silver.where(F.col('state_fips') == int(state))  # partition pruning
            hist = history(own.select('fips_code', 'epoch', 'customers_out'))
            mine = pairs[pairs.county.str[:2] == state]
            neighbour_states = sorted(set(mine.neighbour.str[:2]))
            nearby = silver.where(F.col('state_fips').isin([int(s) for s in neighbour_states])).select(
                F.col('fips_code').alias('neighbour'), 'epoch', 'customers_out')
            linked = nearby.join(F.broadcast(pair_frame.where(F.substring('county', 1, 2) == state)), 'neighbour')
            now = linked.groupBy('county', 'epoch').agg(
                F.sum('customers_out').cast('double').alias('nbr_out_t'),
                F.countDistinct('neighbour').cast('float').alias('nbr_counties_out_t'))
            before = now.select('county', (F.col('epoch') + 3600).alias('epoch'),
                                F.col('nbr_out_t').alias('nbr_out_60m'))
            totals = spark.read.parquet(str(state_path / f'state={state}')).withColumn('state', F.lit(state))
            rows = (rows.join(hist, ['fips_code', 'epoch'], 'left')
                    .join(now.withColumnRenamed('county', 'fips_code'), ['fips_code', 'epoch'], 'left')
                    .join(before.withColumnRenamed('county', 'fips_code'), ['fips_code', 'epoch'], 'left')
                    .join(F.broadcast(static_frame), 'fips_code', 'left')
                    .join(totals.drop('state'), ['epoch'], 'left')
                    .fillna(0.0, subset=['nbr_out_t', 'nbr_out_60m', 'nbr_counties_out_t']))
            rows = rows.select(
                *[c for c in rows.columns if c not in ('county_customers', 'nbr_customers', 'nbr_count', 'epoch')],
                F.col('county_customers').cast('float').alias('county_customers'),
                F.col('nbr_count').cast('float').alias('nbr_count'),
                (F.col('customers_out_t') / F.col('county_customers')).cast('float').alias('pct_out_t'),
                (F.col('peak_24h') / F.col('county_customers')).cast('float').alias('pct_peak_24h'),
                (F.col('nbr_out_t') - F.col('nbr_out_60m')).cast('float').alias('nbr_delta_60m'),
                (F.col('nbr_out_t') / F.col('nbr_customers')).cast('float').alias('nbr_pct_out_t'))
            rows = rows.withColumn('nbr_out_t', F.col('nbr_out_t').cast('float')) \
                       .withColumn('nbr_out_60m', F.col('nbr_out_60m').cast('float')) \
                       .withColumn('state_out_t', F.col('state_out_t').cast('float')) \
                       .withColumn('state_delta_60m', F.col('state_delta_60m').cast('float'))
            rows.write.mode('overwrite').parquet(str(target))
            log(f'Context joined for {part.name} in {time.time() - began:,.0f}s')
        joined = spark.read.parquet(str(out / 'gold'))
        result = joined.groupBy('split').agg(
            F.count('*').alias('rows'), F.avg(F.col('county_customers').isNotNull().cast('double')).alias('has_mcc'),
            F.avg((F.col('nbr_out_t') > 0).cast('double')).alias('neighbour_outage_share'),
            F.expr('percentile_approx(episode_minutes, 0.5)').alias('median_episode_minutes'),
            F.avg(F.col('pct_out_t')).alias('mean_pct_out')).collect()
        summary['by_split'] = {r.split: r.asDict() for r in result}
        summary['rows'] = int(sum(r['rows'] for r in result))
    finally:
        spark.stop()
    return summary
