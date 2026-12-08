# GridRescue: county power-outage escalation warning

**Live dashboard: [gridrescue.streamlit.app](https://gridrescue.streamlit.app)**

[![The GridRescue dashboard: pick a real outage moment and see the model's escalation risk](docs/img/dashboard.png)](https://gridrescue.streamlit.app)

**Will this power outage get much worse in the next 3 hours?** GridRescue answers that for every US county with an
outage, every 15 minutes. Apache Spark processes 96 million government outage records plus weather and storm-warning
data, and an XGBoost model ranks outages by escalation risk. An interactive Streamlit dashboard shows the results,
explains each prediction and lets you test "what if" scenarios.

Course project for *Intro to Big Data* (Spark pipeline, EDA, dashboard) and *Machine Learning* (modelling and evaluation).

| | 2021 (development check) | **2022 (one-time final test)** |
|---|---:|---:|
| Outage moments scored | 13.2 M | **13.8 M** |
| Ranking quality (average precision, AP) | 0.276 | **0.278** |
| Times better than guessing (AP ÷ escalation rate) | 3.8x | **3.6x** |
| Same, on 4 states never used in training | 4.0x | **3.7x** |
| Escalations caught at the frozen alert setting | 48% | **49%** |
| Riskiest 1% of moments that really escalated | 56% | **57%** |

The 2022 year was locked away for the whole project. The model, its alert cut-off and its probability correction were
frozen first, then 2022 was scored exactly once ([how](#how-the-test-was-kept-honest)).

## Run the dashboard (5 minutes)

The quickest way is the live version at **https://gridrescue.streamlit.app**. To run it on your own machine:

Requirements: Python 3.12 or newer. The dashboard needs no Spark or Java; it reads small result tables in
`app/results/` and the frozen model in `models/final/`, both included in the repository.

```powershell
git clone https://github.com/Amrhany06/GridRescue.git
cd GridRescue
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r app/requirements.txt   # dashboard only; use requirements.txt for the full Spark pipeline and tests
streamlit run app/dashboard.py
```

Then open http://localhost:8501. To deploy on Streamlit Community Cloud, point it at `app/dashboard.py` with
Python 3.12; it installs `app/requirements.txt` automatically. Four pages:

| Page | What it shows |
|---|---|
| **Overview** | The question, headline KPIs, the label definition and how the system works. |
| **Try the model** | Pick a real outage moment, see the risk and the top reasons (SHAP), then change customers out, hour, storm warnings, wind or neighbouring outages and watch the risk move. |
| **How good is it?** | Scorecard and confusion matrix, the **Final 2022 test** (with a group filter), comparison with other models, results by warning, hour and state (map and state lookup), calibration, and honest limits. |
| **Data and method** | The five datasets with source links, an EDA view (escalation rate by hour, month, outage size or state), the Spark pipeline, missing-value handling, the fairness rules and which clues the model uses. |

Run the tests with `pytest tests/test_app_e2e.py` (10 end-to-end checks of every page, the 2022 tab, the what-if
form and the explanations).

## Data and attribution

| Dataset | Source | Used for |
|---|---|---|
| **EAGLE-I** county outages, 15-minute, 2018-2022 | US DOE / Oak Ridge National Laboratory, [figshare 24237376](https://doi.org/10.6084/m9.figshare.24237376) | Customers out per county; the target |
| EAGLE-I MCC (customers per county) | same release | Outage size as a share of the county |
| ISD-Lite hourly weather, 1,650 stations | [NOAA NCEI](https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/) | Temperature, dew point, wind, pressure, rain at the nearest station |
| NWS watches and warnings | [Iowa Environmental Mesonet archive](https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml) | Tornado, thunderstorm, wind, winter, flood, heat, tropical warnings per county |
| County adjacency | [US Census Bureau](https://www.census.gov/geographies/reference-files/time-series/geo/county-adjacency.html) | Neighbouring counties |

Citation: Brelsford, C. et al. (2024). *A dataset of recorded electricity outages by United States county 2014-2022.*
Scientific Data 11, 271. https://doi.org/10.1038/s41597-024-03095-5

The raw files (about 1.1 GB per year) are not stored in this repository. The Kaggle jobs download them and check
their published sizes and checksums before use.

**Label.** A moment is positive if, within the next 12 fifteen-minute reports (3 hours), customers out reach at
least *current + max(200, 50% of current)*. A moment is labelled only when all 12 future reports exist. 7.3% of
2021 moments escalate, so the classes are very unbalanced.

## How it works

```
EAGLE-I CSVs ──► Bronze (as published, checksummed)
                 └► Silver (valid counts, 15-min grid, one row per county+time)      Spark
                    └► Gold (63 past-only features + 3-hour label, per state)        Spark windows
                       ├► + weather: nearest station, previous full hour             Spark joins
                       ├► + warnings: NWS intervals exploded to 15-min slots         Spark explode + groupBy
                       └► + context: 24 h history, county share, neighbours, state   Spark windows + joins
                            └► XGBoost (2018-2020) ─► threshold + calibration (Q4 2020)
                                 └► 2021 check ─► SHAP and error analysis ─► 2022 test, once
```

**Spark usage** (`src/gridrescue/national.py`, `weather.py`, `context.py`, `pipeline.py`): CSV ingestion with schema
and type checks; filtering and quarantining invalid rows (6.6 M rejected, by reason); `Window` functions over county
time series (lags, rolling mean, variance and max with `rangeBetween`, future-window labels); joins with weather
station-hours (broadcast join for the station map), warning slots and neighbour counties; `groupBy` aggregations
(warning slots, state totals, neighbour sums, metrics by group); `explode(sequence(...))` to turn warning intervals
into 15-minute slots; Parquet output partitioned by state. The national build (all 3,036 counties, 2018-2021) takes
about 75 minutes on a 4-core Kaggle machine.

**Model.** XGBoost, 773 trees, 63 features in 9 groups (outage now and last 3 hours, last 24 hours, county size and
share out, neighbours and state, station weather, NWS warnings, local time, location, change counts). Missing reports
stay missing with yes/no flags; XGBoost handles them natively. The alert cut-off (0.122) was fixed on Q4 2020, and an
isotonic correction makes the percentages trustworthy (2022 calibration error 0.47 points).

**Model comparison** (same national 1.5 M-row sample, chronological cross-validation, then 2021):

| Model | CV AP | 2021 AP |
|---|---:|---:|
| Simple rule (hour + size + recent change) | — | 0.140 |
| Logistic Regression | 0.219 | 0.208 |
| Random Forest (300 trees, depth 20) | 0.247 | 0.246 |
| XGBoost (1,000 trees, depth 6) | **0.254** | **0.256** |
| **GridRescue final** (XGBoost, all 28 M training rows, weather and context) | — | **0.276** |

### How the test was kept honest

1. **Only the past.** Every feature uses only information available at that moment.
2. **Later years.** Train 2018-2020, tune on Q4 2020, check on 2021, test once on 2022.
3. **Unseen places.** New York, Iowa, Mississippi and Idaho, plus a hashed 5% of other counties, were never used in
   training.
4. **Parity gate.** Before scoring 2022, the final job rebuilt 2021 from the raw files and confirmed it matched the
   original 11,427,540 rows exactly. Otherwise it would have stopped without using up the test.

## Repository map

| Path | Contents |
|---|---|
| `app/` | Streamlit dashboard (`dashboard.py`, `views/`, `theme.py`) and its result tables (`results/`) |
| `src/gridrescue/` | Spark pipeline (`pipeline.py`, `national.py`, `weather.py`, `context.py`), training (`national_train.py`, `compare.py`), calibration (`reliability.py`), SHAP (`explain.py`), final test (`final_test.py`), frozen model loader (`final_model.py`) |
| `kaggle/` | `build_kernel.py` packages the sources into private Kaggle jobs 1-8; `results/` holds their downloaded outputs |
| `models/final/` | The frozen booster, its metadata and reference rows |
| `notebooks/` | Earlier course notebooks: Task 1 EDA, Task 2 preprocessing, Task 3 modelling (3-county pilot) |
| `docs/REPORT.md` | The concise project report |
| `presentation/` | The slide deck (`index.html`, open in a browser; arrow keys, N for notes, F for full screen) and a PDF copy |
| `scripts/collect_app_results.py` | Copies the small tables the dashboard needs from `kaggle/results/` (other scripts are pilot-stage tools) |
| `tests/` | Dashboard end-to-end tests and pipeline tests |
| `reports/`, `artifacts/` | Evidence from the 3- and 20-county pilot, read by the notebooks and older modules |

## Reproduce the national results

The heavy work runs as eight private Kaggle jobs (free 4-core CPU or GPU machines):

```powershell
python kaggle/build_kernel.py job1                 # writes kaggle/build/job1/
python -m kaggle kernels push -p kaggle/build/job1
```

| Job | Does | Output |
|---|---|---|
| 1 | National Spark build 2018-2021: Bronze → Silver → Gold | 47.9 M labelled moments |
| 2 | History-only XGBoost baseline | AP 0.233 |
| 3 | Weather and warnings join, then with-vs-without training | AP 0.268 |
| 4 | Logistic Regression vs Random Forest vs XGBoost, chronological CV | Comparison table |
| 5 | Outage-context features, then the final model | AP 0.276 |
| 6 | Calibration, ranked alerts, outage-size groups | Calibrator |
| 7 | SHAP explanations, county-size check, error analysis | Explanation tables |
| 8 | One-time 2022 test with parity gate | 2022 results |

Each job reads the earlier jobs' outputs as kernel sources. Download outputs with
`python -m kaggle kernels output <user>/<slug> -p kaggle/results/<job>`, then run
`python scripts/collect_app_results.py` to refresh the dashboard tables.

## Limitations

- The model predicts **reported** growth: EAGLE-I counts what utilities report, which can lag, batch or stop.
- County size is its strongest clue and it partly memorises familiar counties (AP −21% when sizes are shuffled within a
  state, but only −2% on unseen states).
- It is weaker at night and in dense, frequently disrupted grids (Puerto Rico, New England, New York).
- At the chosen setting about 3 in 4 alerts are false alarms; short "worst first" lists are far more precise.

A research project, not an operational warning service.

## License

Code: [MIT](LICENSE). The datasets belong to their publishers (see *Data and attribution*); cite EAGLE-I as shown above.
