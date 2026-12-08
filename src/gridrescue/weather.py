"""Job 3: as-of weather features for every eligible anchor (2018-2021).

Two public, key-free sources:

* NOAA ISD-Lite hourly station observations (AWS open data, ``noaa-isd-pds``). Each county uses its nearest
  station (<=150 km) with at least 80% hourly wind coverage, else 50%. An anchor at time t reads the ISD-Lite hour
  labelled floor(t, 1h) - 1h; ISD-Lite assigns observations within 30 minutes of the hour, so every value used was
  observed at least 30 minutes before t.
* National Weather Service warnings and watches (Iowa Environmental Mesonet VTEC archive). A product counts as
  active at t when issued <= t < min(expiry announced at issuance, final expiry). Later extensions are ignored, so
  no hindsight enters. County UGCs map directly to FIPS; zone UGCs map through the NWS zone-county file in effect
  when the product was issued (falling back to the nearest other version for codes it lacks).

Realised weather after t, storm reports and damage surveys are never used.
"""
from __future__ import annotations

import gzip
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ISD = 'https://noaa-isd-pds.s3.amazonaws.com'
WARNINGS = 'https://mesonet.agron.iastate.edu/pickup/wwa/{year}_all.zip'
# NWS zone-county correlation files valid during 2020-2022 (www.weather.gov keeps only the current ones), fetched
# from the Internet Archive and pinned by SHA-256: (effective date, archived URL, sha256).
ARCHIVE = 'https://web.archive.org/web/{stamp}id_/https://www.weather.gov/source/gis/Shapefiles/County/{name}.dbx'
ZONE_FILES = [
    ('2020-11-10', ARCHIVE.format(stamp='20210321134220', name='bp10nv20'),
     '7c3c79f01618199a30fe458b038768436098a444c5b068918e3b77efaa999eb6'),
    ('2021-03-30', ARCHIVE.format(stamp='20210322064256', name='bp30mr21'),
     '847aaa85ef64b7e88e15b0ef0c06682f0aec0b93e69559abf303b0445db07595'),
    ('2022-03-22', ARCHIVE.format(stamp='20220805173608', name='bp22mr22'),
     '8c71472253559164fe00f32006796845988aa85ceab67fa37644a7a968582867'),
]
YEARS = (2018, 2019, 2020, 2021)
HOURS = pd.date_range('2018-01-01', '2022-01-01', freq='h', inclusive='left', tz='UTC')


def use_years(years):
    """Point the station download and the hourly grid at other years (the 2022 final test uses 2021-2022)."""
    global YEARS, HOURS
    YEARS = tuple(years)
    HOURS = pd.date_range(f'{min(YEARS)}-01-01', f'{max(YEARS) + 1}-01-01', freq='h', inclusive='left', tz='UTC')
EPOCH = pd.Timestamp('1970-01-01', tz='UTC')
STATION = ['wx_temp_c', 'wx_dewpoint_c', 'wx_wind_ms', 'wx_wind_max_3h', 'wx_pressure_change_3h',
           'wx_temp_change_3h', 'wx_precip_1h', 'wx_precip_6h', 'wx_station_km']
GROUPS = {
    'warn_severe_tstorm': [('SV', 'W')], 'warn_tornado': [('TO', 'W')],
    'warn_convective_watch': [('SV', 'A'), ('TO', 'A')],
    'warn_flood': [('FF', 'W'), ('FA', 'W'), ('FL', 'W')],
    'warn_winter': [('WS', 'W'), ('BZ', 'W'), ('IS', 'W'), ('WC', 'W'), ('LE', 'W'), ('EC', 'W')],
    'warn_wind': [('HW', 'W'), ('EW', 'W')],
    'warn_tropical': [('HU', 'W'), ('TR', 'W'), ('HU', 'A'), ('TR', 'A'), ('SS', 'W')],
    'warn_heat': [('EH', 'W')],
}
# Red flag warnings (FW.W) are issued for fire-weather zones, which have no published zone-county table; mapping
# them through public forecast zones would assign wrong counties, so they are left out.
WARN = list(GROUPS) + ['warn_count', 'warn_windtag_max']
FEATURES = STATION + WARN
POSTAL = {'AL': '01', 'AK': '02', 'AZ': '04', 'AR': '05', 'CA': '06', 'CO': '08', 'CT': '09', 'DE': '10', 'DC': '11',
          'FL': '12', 'GA': '13', 'HI': '15', 'ID': '16', 'IL': '17', 'IN': '18', 'IA': '19', 'KS': '20', 'KY': '21',
          'LA': '22', 'ME': '23', 'MD': '24', 'MA': '25', 'MI': '26', 'MN': '27', 'MS': '28', 'MO': '29', 'MT': '30',
          'NE': '31', 'NV': '32', 'NH': '33', 'NJ': '34', 'NM': '35', 'NY': '36', 'NC': '37', 'ND': '38', 'OH': '39',
          'OK': '40', 'OR': '41', 'PA': '42', 'RI': '44', 'SC': '45', 'SD': '46', 'TN': '47', 'TX': '48', 'UT': '49',
          'VT': '50', 'VA': '51', 'WA': '53', 'WV': '54', 'WI': '55', 'WY': '56', 'PR': '72', 'VI': '78'}


def seconds(values):
    """UTC timestamps to integer epoch seconds, independent of the pandas time unit."""
    return (values - EPOCH) // pd.Timedelta(seconds=1)


MARINE = {'AM', 'AN', 'GM', 'LC', 'LE', 'LH', 'LM', 'LO', 'LS', 'PH', 'PK', 'PM', 'PS', 'PZ', 'SL'}


def log(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def stations_from_history(text):
    """US stations whose record spans 2018-2021."""
    table = pd.read_csv(io.StringIO(text), dtype=str)
    table = table[(table.CTRY == 'US') & (table.BEGIN <= '20180101') & (table.END >= '20211231')].copy()
    table['lat'], table['lon'] = table.LAT.astype(float), table['LON'].astype(float)
    table = table[(table.lat != 0) & (table.lon != 0)]
    table['station'] = table.USAF + '-' + table.WBAN
    return table[['station', 'lat', 'lon']].drop_duplicates('station').reset_index(drop=True)


def candidates(counties, stations, k=5, max_km=150.0):
    """Up to k nearest stations within max_km for each county interior point."""
    counties = counties.dropna(subset=['lat', 'lon'])
    distance = haversine_km(counties.lat.to_numpy()[:, None], counties.lon.to_numpy()[:, None],
                            stations.lat.to_numpy()[None, :], stations.lon.to_numpy()[None, :])
    order = np.argsort(distance, axis=1)[:, :k]
    rows = []
    for i, fips in enumerate(counties.fips_code.to_numpy()):
        for rank, j in enumerate(order[i]):
            if distance[i, j] <= max_km:
                rows.append((fips, rank, stations.station[j], float(distance[i, j])))
    return pd.DataFrame(rows, columns=['fips_code', 'rank', 'station', 'station_km'])


def parse_isd_lite(raw):
    """Return an hourly frame indexed by UTC hour with SI units; -9999 is missing and -1 precipitation is trace."""
    values = np.loadtxt(io.BytesIO(raw), dtype=np.int64, ndmin=2)
    if values.size == 0:
        return pd.DataFrame()
    index = pd.to_datetime(pd.DataFrame({'year': values[:, 0], 'month': values[:, 1], 'day': values[:, 2],
                                         'hour': values[:, 3]}), utc=True)
    data = np.where(values[:, 4:] == -9999, np.nan, values[:, 4:].astype(float))
    frame = pd.DataFrame(data[:, [0, 1, 2, 4, 6]] / 10.0, index=index,
                         columns=['temp', 'dew', 'slp', 'wind', 'precip'])
    frame.loc[frame.precip < 0, 'precip'] = 0.0
    return frame[~frame.index.duplicated()]


def download_station(session, station, cache):
    path = cache / f'{station}.parquet'
    if path.exists():
        return station, pd.read_parquet(path)
    parts = []
    for year in YEARS:
        for attempt in range(4):
            try:
                response = session.get(f'{ISD}/isd-lite/data/{year}/{station}-{year}.gz', timeout=60)
                if response.status_code == 200:
                    parts.append(parse_isd_lite(gzip.decompress(response.content)))
                break
            except Exception as error:  # noqa: BLE001 - a bad station-year must not stop the national build
                if attempt == 3:
                    log(f'Skipping {station} {year}: {error}')
                time.sleep(2 * (attempt + 1))
    frame = pd.concat(parts) if parts else pd.DataFrame(columns=['temp', 'dew', 'slp', 'wind', 'precip'])
    frame.to_parquet(path)
    return station, frame


def station_features(frame):
    """Past-only hourly features on the regular 2018-2021 UTC hour grid."""
    hourly = frame.reindex(HOURS)
    out = pd.DataFrame(index=HOURS)
    out['wx_temp_c'] = hourly.temp
    out['wx_dewpoint_c'] = hourly.dew
    out['wx_wind_ms'] = hourly.wind
    out['wx_wind_max_3h'] = hourly.wind.rolling(3, min_periods=1).max()
    out['wx_pressure_change_3h'] = hourly.slp - hourly.slp.shift(3)
    out['wx_temp_change_3h'] = hourly.temp - hourly.temp.shift(3)
    out['wx_precip_1h'] = hourly.precip
    out['wx_precip_6h'] = hourly.precip.rolling(6, min_periods=1).sum()
    return out.astype(np.float32)


def build_stations(counties, out, cache, workers=32, fixed=None):
    """Choose one station per county (or reuse a fixed county -> station map) and write hourly features."""
    import requests

    cache.mkdir(parents=True, exist_ok=True)
    if fixed is None:
        stations = stations_from_history(requests.get(f'{ISD}/isd-history.csv', timeout=120).text)
        near = candidates(counties, stations)
        log(f'{len(stations):,} US stations; {near.station.nunique():,} candidates for '
            f'{near.fips_code.nunique():,} counties')
    else:
        near = fixed.copy()
        log(f'Reusing the fixed map: {near.station.nunique():,} stations for {near.fips_code.nunique():,} counties')
    session = requests.Session()
    session.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=workers))
    frames = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, (station, frame) in enumerate(pool.map(lambda s: download_station(session, s, cache),
                                                      sorted(near.station.unique()))):
            frames[station] = frame
            if (i + 1) % 500 == 0:
                log(f'Downloaded {i + 1:,} stations')
    coverage = {s: float(f.wind.reindex(HOURS).notna().mean()) if len(f) else 0.0 for s, f in frames.items()}
    near['wind_coverage'] = near.station.map(coverage)
    if fixed is None:
        chosen = []
        for fips, group in near.sort_values(['fips_code', 'rank']).groupby('fips_code'):
            for floor in (0.8, 0.5):
                good = group[group.wind_coverage >= floor]
                if len(good):
                    chosen.append(good.iloc[0])
                    break
        chosen = pd.DataFrame(chosen).reset_index(drop=True)
    else:
        chosen = near.reset_index(drop=True)
    chosen.to_csv(out / 'county_station.csv', index=False)
    log(f'{len(chosen):,} counties matched to {chosen.station.nunique():,} stations '
        f'(median {chosen.station_km.median():.0f} km)')
    target = out / 'station_hour'
    target.mkdir(parents=True, exist_ok=True)
    epoch = np.asarray(seconds(HOURS), dtype=np.int64)
    for station in sorted(chosen.station.unique()):
        features = station_features(frames[station])
        features.insert(0, 'hour_epoch', epoch)
        features.insert(0, 'station', station)
        features.to_parquet(target / f'{station}.parquet', index=False)
    return chosen


def zone_counties(text):
    """NWS zone-county correlation: STATE|ZONE|...|FIPS|... -> {'NMZ201': ['35031', ...]}."""
    table = pd.read_csv(io.StringIO(text), sep='|', header=None, dtype=str)
    table['ugc'] = table[0] + 'Z' + table[1].str.zfill(3)
    return table.groupby('ugc')[6].apply(lambda f: sorted(set(f.str.zfill(5)))).to_dict()


def fetch_zone_files(cache):
    """Download (once) and verify the pinned zone-county files; return [(effective timestamp, mapping)]."""
    import hashlib

    import requests

    versions = []
    for effective, url, sha256 in ZONE_FILES:
        path = cache / url.rsplit('/', 1)[1]
        if not path.exists():
            for attempt in range(5):
                try:
                    response = requests.get(url, timeout=120)
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(10 * (attempt + 1))
            path.write_bytes(response.content)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            path.unlink()
            raise ValueError(f'{path.name} does not match its pinned SHA-256')
        versions.append((pd.Timestamp(effective, tz='UTC'), zone_counties(data.decode('latin-1'))))
    return versions


def county_fips(ugc, issued, versions):
    """'TXC201' -> ['48201']; zone UGCs -> counties of that forecast zone in the version in effect when issued,
    else the nearest other version; marine and unknown codes -> []."""
    if not isinstance(ugc, str) or len(ugc) != 6:
        return []
    if ugc[2] == 'C':
        state = POSTAL.get(ugc[:2])
        return [state + ugc[3:]] if state else []
    current = max([i for i, (effective, _) in enumerate(versions) if effective <= issued] or [0])
    for i in sorted(range(len(versions)), key=lambda i: (abs(i - current), i > current)):
        found = versions[i][1].get(ugc)
        if found:
            return found
    return []


def warning_intervals(frames, versions):
    """County-level active intervals per warning group, using only information available at issuance."""
    lookup = {pair: group for group, pairs in GROUPS.items() for pair in pairs}
    data = pd.concat(frames, ignore_index=True)
    data['group'] = [lookup[(p, s)] for p, s in zip(data.PHENOM, data.SIG)]
    for column in ('ISSUED', 'EXPIRED', 'INIT_EXP', 'POLYBEGIN'):
        data[column] = pd.to_datetime(data[column], errors='coerce', utc=True)
    data['end'] = data[['EXPIRED', 'INIT_EXP']].min(axis=1)
    data['event'] = (data.WFO.astype(str) + '.' + data.PHENOM + '.' + data.SIG + '.' + data.ETN.astype(str) + '.'
                     + data.ISSUED.dt.year.astype('Int64').astype(str))
    polygons = data[data.GTYPE == 'P'].sort_values('POLYBEGIN').drop_duplicates('event')
    windtag = pd.to_numeric(polygons.set_index('event').WINDTAG, errors='coerce')
    counties = data[data.GTYPE == 'C'].copy()
    counties['fips'] = [county_fips(u, t, versions) for u, t in zip(counties.NWS_UGC, counties.ISSUED)]
    land = ~counties.NWS_UGC.astype(str).str[:2].isin(MARINE)
    unmapped = float((counties.fips.str.len() == 0)[land].mean()) if land.any() else 0.0
    counties = counties.explode('fips').dropna(subset=['fips', 'ISSUED', 'end'])
    counties = counties[counties.end > counties.ISSUED]
    intervals = pd.DataFrame({
        'fips_code': counties.fips.astype(str), 'group': counties.group, 'event': counties.event,
        'start_epoch': seconds(counties.ISSUED).astype(np.int64), 'end_epoch': seconds(counties.end).astype(np.int64),
        'windtag': counties.event.map(windtag).astype(float)}).drop_duplicates(ignore_index=True)
    return intervals, unmapped


def read_warning_year(year, cache):
    import requests

    path = cache / f'{year}_all.zip'
    if not path.exists():
        with requests.get(WARNINGS.format(year=year), stream=True, timeout=600) as response:
            response.raise_for_status()
            with open(path, 'wb') as handle:
                for chunk in response.iter_content(1 << 22):
                    handle.write(chunk)
    with zipfile.ZipFile(path) as packed:
        name = next(n for n in packed.namelist() if n.endswith('.csv'))
        frame = pd.read_csv(packed.open(name), dtype=str, usecols=[
            'WFO', 'ISSUED', 'EXPIRED', 'INIT_EXP', 'PHENOM', 'GTYPE', 'SIG', 'ETN', 'NWS_UGC', 'POLYBEGIN', 'WINDTAG'])
    wanted = {pair for pairs in GROUPS.values() for pair in pairs}
    keep = (np.array([(p, s) in wanted for p, s in zip(frame.PHENOM, frame.SIG)], bool)
            & frame.GTYPE.isin(['C', 'P']).to_numpy())
    log(f'Warnings {year}: {len(frame):,} rows, {int(keep.sum()):,} kept')
    return frame[keep]


def warning_slots(spark, intervals_path, target):
    """Explode intervals onto the 15-minute grid; one row per (fips, epoch), partitioned by state."""
    from pyspark.sql import functions as F

    frame = spark.read.parquet(str(intervals_path))
    first = (F.ceil(F.col('start_epoch') / 900) * 900).cast('long')
    last = (F.floor((F.col('end_epoch') - 1) / 900) * 900).cast('long')
    slots = (frame.withColumn('first', first).withColumn('last', last).where('first <= last')
             .select('fips_code', 'group', 'event', 'windtag',
                     F.explode(F.sequence('first', 'last', F.lit(900).cast('long'))).alias('epoch')))
    flags = [F.max((F.col('group') == g).cast('byte')).alias(g) for g in GROUPS]
    slots = slots.groupBy('fips_code', 'epoch').agg(*flags, F.countDistinct('event').cast('short').alias('warn_count'),
                                                    F.max('windtag').cast('float').alias('warn_windtag_max'))
    (slots.withColumn('state', F.substring('fips_code', 1, 2)).repartition('state')
     .write.mode('overwrite').partitionBy('state').parquet(str(target)))


def augment(spark, gold, out, station_map, station_hour, slots_path):
    """Join station and warning features onto every eligible anchor, one state at a time (restartable)."""
    from pyspark.sql import functions as F

    stations = spark.createDataFrame(station_map[['fips_code', 'station', 'station_km']].astype(
        {'fips_code': str, 'station': str, 'station_km': 'float32'}))
    parts = sorted(gold.glob('state_fips=*'))
    for part in parts:
        target = out / 'gold' / part.name
        if (target / '_SUCCESS').exists():
            continue
        begin = time.time()
        rows = spark.read.parquet(str(part))
        state = rows.select(F.substring('fips_code', 1, 2).alias('s')).first().s
        codes = station_map[station_map.fips_code.str[:2] == state].station.unique()
        epoch = F.unix_timestamp('timestamp')
        rows = (rows.withColumn('epoch', epoch).withColumn('hour_epoch', F.floor(epoch / 3600) * 3600 - 3600)
                .join(F.broadcast(stations), 'fips_code', 'left').withColumnRenamed('station_km', 'wx_station_km'))
        if len(codes):
            hourly = spark.read.parquet(*[str(station_hour / f'{c}.parquet') for c in codes])
            rows = rows.join(hourly, ['station', 'hour_epoch'], 'left')
        else:
            rows = rows.select('*', *[F.lit(None).cast('float').alias(c) for c in STATION if c != 'wx_station_km'])
        slot_part = slots_path / f'state={state}'
        if slot_part.exists():
            rows = rows.join(spark.read.parquet(str(slot_part)), ['fips_code', 'epoch'], 'left')
        else:
            rows = rows.select('*', *[F.lit(None).cast('float').alias(c) for c in WARN])
        rows = rows.fillna(0, subset=list(GROUPS) + ['warn_count'])
        rows.drop('epoch', 'hour_epoch', 'station').write.mode('overwrite').parquet(str(target))
        log(f'Weather joined for {part.name} in {time.time() - begin:,.0f}s')
    return len(parts)


def run(gold, counties, out, scratch, memory='18g', threads=4, years=YEARS, stations=None):
    import sys

    import requests

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'reports/modeling/cloud_expansion'))
    from cloud_data import spark_session

    out.mkdir(parents=True, exist_ok=True)
    cache = scratch / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    use_years(years)
    station_map = build_stations(counties, out, cache / 'isd', fixed=stations)
    versions = fetch_zone_files(cache)
    intervals, unmapped = warning_intervals([read_warning_year(y, cache) for y in years], versions)
    intervals.to_parquet(out / 'warning_intervals.parquet', index=False)
    summary = {'counties': int(len(counties)), 'station_counties': int(len(station_map)),
               'stations': int(station_map.station.nunique()),
               'median_station_km': float(station_map.station_km.median()), 'warning_years': list(years),
               'unmapped_land_ugc_share': unmapped, 'zone_files': [u for _, u, _ in ZONE_FILES],
               'warning_intervals': {k: int(v) for k, v in intervals.groupby('group').size().items()}}
    log(f'Warning intervals: {summary["warning_intervals"]}; unmapped land UGC share {unmapped:.4f}')
    spark = spark_session(scratch / 'spark', memory=memory, threads=threads)
    try:
        from pyspark.sql import functions as F

        warning_slots(spark, out / 'warning_intervals.parquet', scratch / 'warning_slots')
        augment(spark, gold, out, station_map, out / 'station_hour', scratch / 'warning_slots')
        joined = spark.read.parquet(str(out / 'gold'))
        rows = joined.groupBy('split').agg(
            F.count('*').alias('rows'), F.avg(F.col('wx_wind_ms').isNotNull().cast('double')).alias('wind_present'),
            F.avg(F.col('wx_temp_c').isNotNull().cast('double')).alias('temp_present'),
            F.avg((F.col('warn_count') > 0).cast('double')).alias('any_warning'),
            *[F.avg(g).alias(g) for g in GROUPS]).collect()
        summary['by_split'] = {r.split: r.asDict() for r in rows}
        summary['rows'] = int(sum(r['rows'] for r in rows))
        summary['positive_rate_with_warning'] = {
            f'{r.split}_{"warned" if r.warned else "quiet"}': r.asDict() for r in joined.groupBy('split', (F.col('warn_count') > 0).alias('warned'))
            .agg(F.count('*').alias('rows'), F.avg('candidate_y').alias('positive_rate')).collect()}
    finally:
        spark.stop()
    return summary
