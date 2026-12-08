"""Plain-English names for the 63 model inputs and their 9 families (kept in step with gridrescue.explain.FAMILIES)."""

FAMILIES = {
    'Outage now and last 3 hours': [
        'customers_out_t', 'lag_15m', 'lag_60m', 'delta_60m', 'rolling_mean_60m', 'rolling_variance_60m',
        'history_slots_60m', 'lag_15m_missing', 'lag_60m_missing', 'delta_60m_missing', 'lag_120m', 'lag_180m',
        'delta_180m', 'rolling_max_180m', 'reporting_coverage_180m', 'trend_30m', 'relative_growth_180m',
        'lag_120m_missing', 'lag_180m_missing', 'trend_30m_missing', 'relative_growth_180m_missing'],
    'Local time and season': ['local_hour', 'local_weekday', 'local_month'],
    'Recent change counts': ['n_changes_180m', 'n_increases_180m', 'n_change_pairs_180m'],
    'County location': ['lat', 'lon'],
    'Station weather': ['wx_temp_c', 'wx_dewpoint_c', 'wx_wind_ms', 'wx_wind_max_3h', 'wx_pressure_change_3h',
                        'wx_temp_change_3h', 'wx_precip_1h', 'wx_precip_6h', 'wx_station_km'],
    'NWS warnings': ['warn_severe_tstorm', 'warn_tornado', 'warn_convective_watch', 'warn_flood', 'warn_winter',
                     'warn_wind', 'warn_tropical', 'warn_heat', 'warn_count', 'warn_windtag_max'],
    'Last 24 hours': ['episode_minutes', 'peak_24h', 'mean_24h', 'slots_24h'],
    'County size and share out': ['county_customers', 'pct_out_t', 'pct_peak_24h'],
    'Neighbours and state': ['nbr_count', 'nbr_out_t', 'nbr_out_60m', 'nbr_delta_60m', 'nbr_counties_out_t',
                             'nbr_pct_out_t', 'state_out_t', 'state_delta_60m'],
}

FAMILY_OF = {feature: family for family, members in FAMILIES.items() for feature in members}

FAMILY_HELP = {
    'Outage now and last 3 hours': 'How many customers are out right now and how that number moved in the last 3 hours.',
    'Local time and season': 'Hour of day, day of week and month in the county\'s own time zone.',
    'Recent change counts': 'How often the outage count changed or went up in the last 3 hours.',
    'County location': 'Latitude and longitude of the county.',
    'Station weather': 'Readings from the nearest NOAA weather station, at least 30 minutes old.',
    'NWS warnings': 'National Weather Service warnings active for the county at that moment.',
    'Last 24 hours': 'How long this outage has lasted and how big it got in the last day.',
    'County size and share out': 'How many customers the county has and what share of them is out.',
    'Neighbours and state': 'Outages in the bordering counties and across the whole state.',
}

# (short name, unit or format hint)
NAMES = {
    'customers_out_t': ('Customers out now', 'customers'),
    'lag_15m': ('Customers out 15 min ago', 'customers'),
    'lag_60m': ('Customers out 1 hour ago', 'customers'),
    'lag_120m': ('Customers out 2 hours ago', 'customers'),
    'lag_180m': ('Customers out 3 hours ago', 'customers'),
    'delta_60m': ('Change over the last hour', 'customers'),
    'delta_180m': ('Change over the last 3 hours', 'customers'),
    'rolling_mean_60m': ('Average out, last hour', 'customers'),
    'rolling_variance_60m': ('How jumpy the count was, last hour', 'variance'),
    'rolling_max_180m': ('Highest count, last 3 hours', 'customers'),
    'history_slots_60m': ('Reports in the last hour', 'of 5'),
    'reporting_coverage_180m': ('Share of the last 3 hours reported', 'share'),
    'trend_30m': ('Trend over the last 30 min', 'customers per 15 min'),
    'relative_growth_180m': ('Growth over the last 3 hours', 'ratio'),
    'lag_15m_missing': ('No report 15 min ago', 'flag'),
    'lag_60m_missing': ('No report 1 hour ago', 'flag'),
    'delta_60m_missing': ('Hourly change unknown', 'flag'),
    'lag_120m_missing': ('No report 2 hours ago', 'flag'),
    'lag_180m_missing': ('No report 3 hours ago', 'flag'),
    'trend_30m_missing': ('30-min trend unknown', 'flag'),
    'relative_growth_180m_missing': ('3-hour growth unknown', 'flag'),
    'local_hour': ('Local hour', 'hour'),
    'local_weekday': ('Day of week', '1 = Sunday'),
    'local_month': ('Month', 'month'),
    'n_changes_180m': ('Times the count changed, last 3 hours', 'count'),
    'n_increases_180m': ('Times the count went up, last 3 hours', 'count'),
    'n_change_pairs_180m': ('Back-to-back reports, last 3 hours', 'count'),
    'lat': ('Latitude', 'degrees'),
    'lon': ('Longitude', 'degrees'),
    'wx_temp_c': ('Temperature', '°C'),
    'wx_dewpoint_c': ('Dew point (humidity)', '°C'),
    'wx_wind_ms': ('Wind speed', 'm/s'),
    'wx_wind_max_3h': ('Strongest wind, last 3 hours', 'm/s'),
    'wx_pressure_change_3h': ('Air-pressure change, last 3 hours', 'hPa'),
    'wx_temp_change_3h': ('Temperature change, last 3 hours', '°C'),
    'wx_precip_1h': ('Rain, last hour', 'mm'),
    'wx_precip_6h': ('Rain, last 6 hours', 'mm'),
    'wx_station_km': ('Distance to weather station', 'km'),
    'warn_severe_tstorm': ('Severe thunderstorm warning', 'flag'),
    'warn_tornado': ('Tornado warning', 'flag'),
    'warn_convective_watch': ('Storm or tornado watch', 'flag'),
    'warn_flood': ('Flood warning', 'flag'),
    'warn_winter': ('Winter storm warning', 'flag'),
    'warn_wind': ('High wind warning', 'flag'),
    'warn_tropical': ('Tropical storm or hurricane warning', 'flag'),
    'warn_heat': ('Heat warning', 'flag'),
    'warn_count': ('Number of active warnings', 'count'),
    'warn_windtag_max': ('Wind speed in the warning text', 'mph'),
    'episode_minutes': ('How long this outage has lasted', 'minutes'),
    'peak_24h': ('Highest count, last 24 hours', 'customers'),
    'mean_24h': ('Average out, last 24 hours', 'customers'),
    'slots_24h': ('Reports in the last 24 hours', 'of 96'),
    'county_customers': ('County size', 'customers'),
    'pct_out_t': ('Share of county out now', 'share'),
    'pct_peak_24h': ('Peak share out, last 24 hours', 'share'),
    'nbr_count': ('Bordering counties', 'count'),
    'nbr_out_t': ('Customers out next door', 'customers'),
    'nbr_out_60m': ('Customers out next door 1 hour ago', 'customers'),
    'nbr_delta_60m': ('Change next door, last hour', 'customers'),
    'nbr_counties_out_t': ('Bordering counties with outages', 'count'),
    'nbr_pct_out_t': ('Share out next door', 'share'),
    'state_out_t': ('Customers out across the state', 'customers'),
    'state_delta_60m': ('Change across the state, last hour', 'customers'),
}

WARNINGS = ['warn_tornado', 'warn_severe_tstorm', 'warn_convective_watch', 'warn_wind', 'warn_tropical',
            'warn_winter', 'warn_flood', 'warn_heat']

WARNING_GROUPS = {
    'none': 'No warning', 'warn_flood': 'Flood', 'warn_heat': 'Heat', 'warn_winter': 'Winter storm',
    'warn_tropical': 'Tropical / hurricane', 'warn_convective_watch': 'Storm watch', 'warn_wind': 'High wind',
    'warn_severe_tstorm': 'Severe thunderstorm', 'warn_tornado': 'Tornado',
}

GROUPS = {
    'all': 'All 2021 rows', 'seen_counties': 'Counties used in training',
    'unseen_counties_seen_states': 'New counties, known states', 'unseen_states': 'States never seen (NY, IA, MS, ID)',
    'unseen_state_New_York': 'New York (never seen)', 'unseen_state_Iowa': 'Iowa (never seen)',
    'unseen_state_Mississippi': 'Mississippi (never seen)', 'unseen_state_Idaho': 'Idaho (never seen)',
    'nws_warning_active': 'A weather warning is active', 'no_nws_warning': 'No weather warning',
    'pilot_20_reference': 'The 20 counties of the early pilot',
}

MODELS = {
    'context_all': 'GridRescue (final XGBoost)', 'weather_all': 'XGBoost without outage context',
    'lookup_hour_severity_change': 'Simple rule (hour + size + change)', 'xgboost': 'XGBoost',
    'random_forest': 'Random Forest', 'logistic_regression': 'Logistic Regression',
}


def name(feature):
    return NAMES.get(feature, (feature, ''))[0]


def unit(feature):
    return NAMES.get(feature, ('', ''))[1]
