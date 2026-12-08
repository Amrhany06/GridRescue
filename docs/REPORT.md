# GridRescue: predicting power-outage escalation across the United States

*Intro to Big Data: project report*

## 1. Problem

When a storm knocks out power, utilities and emergency managers must decide which counties to watch first. Most
outages stay small, but some grow quickly into large events. GridRescue asks one question for every US county with a
reported outage, every 15 minutes:

> **Will the number of customers without power rise sharply within the next 3 hours?**

A moment is **positive** if, within the next 12 fifteen-minute reports, customers out reach at least
*current + max(200, 50% of current)*. The 200-customer floor ignores small flickers, and the 50% rule scales with
the outage. A moment is labelled only when all 12 future reports exist, so gaps never create false negatives. Only
7.3% of moments escalate, so this is a rare-event ranking problem: the goal is to put the riskiest outages at the top
of the list.

## 2. Data

| Dataset | Source | Size | Role |
|---|---|---|---|
| EAGLE-I county outages, 15-minute, 2018-2022 | US DOE / Oak Ridge National Laboratory ([figshare](https://doi.org/10.6084/m9.figshare.24237376); Brelsford et al., *Scientific Data* 11, 271, 2024) | 96.2 M rows for 2018-2021; 2021 + 2022 re-read together (50.6 M) for the final test | Target and outage history |
| EAGLE-I MCC | same release | 1 value per county | Customers per county |
| ISD-Lite hourly weather | NOAA NCEI | 1,650 stations matched to 3,056 counties (median 24 km) | Weather features |
| NWS watches and warnings | Iowa Environmental Mesonet | about 400,000 records per year | Warning features |
| County adjacency | US Census Bureau | 2010 and 2023 lists | Neighbour features |

**Inspection and cleaning.** All 96,222,547 raw rows were scanned. 6,618,821 (6.9%) were rejected and counted by
reason: non-numeric or negative counts, and timestamps off the 15-minute grid. No row was silently repaired. The
cleaned "Silver" table has 89,603,726 rows covering 3,036 counties in 53 states and territories.

**Missing values.**
- A missing 15-minute report is not treated as zero. Every history feature has a yes/no "missing" flag, and XGBoost
  learns what a gap means.
- A weather value is left empty when the nearest station did not report in the previous full hour, and the
  distance to the station is its own feature.
- Moments without a complete 3-hour future are not labelled.

## 3. Big Data processing with Apache Spark

The full pipeline runs in PySpark 3.5 on Kaggle (4 cores, 32 GB RAM), as eight private, reproducible jobs that each
embed the exact reviewed source code. It uses a medallion layout:

| Layer | Spark operations |
|---|---|
| **Bronze** | Read the yearly CSVs with an explicit schema; verify file size, MD5 and SHA-256 against the published values. |
| **Silver** | Filter invalid counts and off-grid times into a quarantine with reasons; resolve exact duplicates and conflicts; `groupBy` coverage tables per county. |
| **Gold** | `Window.partitionBy('fips_code').orderBy('epoch')` with `rangeBetween` for lags, rolling mean, variance and max over 1-3 hours, change counts, and the forward-looking label window. Processed one state at a time and written as Parquet partitioned by state. |
| **Weather** | Broadcast join of the county-to-station map; join to station-hour readings from the previous full hour. |
| **Warnings** | Warning intervals mapped to counties, then `explode(sequence(first, last, 900))` to 15-minute slots, then `groupBy(fips, epoch).agg(max(...), countDistinct(event))`. |
| **Context** | 24-hour window features, a join with county customer counts, a neighbour join through the adjacency list with `groupBy` sums, and state-wide totals per time slot. |

The 2018-2021 national build produced **47,873,663 labelled moments**: 34.7 M in 2018-2020 for training and tuning,
and 13.2 M in 2021 for checking. The first job alone took 75 minutes. Spark is essential here: one year of
15-minute county data is 1.1 GB of CSV, and the window features need ordered history for each of more than 3,000
counties.

## 4. Exploratory analysis

The dashboard's *Data and method* page shows these patterns interactively.

- **Time of day.** Escalation peaks at 7-8 am (10%) and is lowest between midnight and 3 am (4.5%).
- **Season.** June-August are the riskiest months (8%); January and November the quietest (6%).
- **Outage size.** Mid-size outages (100-2,000 customers out) escalate about twice as often (12-15%) as tiny ones
  (6%).
- **Place.** Puerto Rico (22%), Arizona, California and New England have the highest escalation rates.
- **Warnings.** When a tornado warning is active, 46% of moments escalate, against 6.7% with no warning.

## 5. Method

**Splits.**
- Train on 2018-2020.
- Tune on Q4 2020 (early stopping, alert cut-off, probability calibration).
- Check on 2021.
- Test once on 2022.
- New York, Iowa, Mississippi and Idaho, plus a hashed 5% of other counties, are never used in training, to measure
  how well the model transfers to new places.

**Model choice.** Three different algorithms were compared on the same national 1.5 M-row sample and the same
features. Each was first trained with default settings, then with a small documented grid. Cross-validation is
chronological: train on earlier years, validate on the next (folds 2019 and 2020).

| Model | Default CV AP | Tuned CV AP (mean ± SD) | Best setting | Train AP | 2021 AP | Fit time |
|---|---:|---:|---|---:|---:|---:|
| Simple lookup rule (hour, size, recent change) | — | — | — | — | 0.140 | — |
| Logistic Regression | 0.219 | 0.219 ± 0.009 | default (C = 0.1, 10, balanced weights no better) | 0.21 | 0.208 | 16 s |
| Random Forest | 0.225 | 0.247 ± 0.010 | 300 trees, depth 20, min leaf 20 | 0.81 | 0.246 | 392 s |
| XGBoost | 0.219 | **0.254 ± 0.021** | 1,000 trees, rate 0.03, depth 6, subsample 0.8 | 0.64 | **0.256** | 79 s |

- Default Random Forest overfitted badly: AP 1.00 on its own training data, 0.225 in validation. Limiting depth and
  leaf size fixed it.
- XGBoost won every time-based comparison, trained about 5 times faster than Random Forest, and handles missing
  values natively.
- The 1.5 M sample chose the algorithm. The full 28 M-row model keeps one fixed setting for all feature comparisons
  (depth 8, learning rate 0.05, subsample 0.8), with the number of trees set by early stopping on Q4 2020.

**Feature growth.** Feature groups were added one at a time; AP on 2021 (the check year):
- History only: 0.233.
- Adding weather and warnings: 0.268.
- Adding outage context: **0.276**.

The final model has 773 trees and 63 features, and was trained on 28 M rows. Its alert cut-off (0.122) was fixed on
Q4 2020, and an isotonic correction maps scores to trustworthy percentages.

**Evaluation.** Accuracy is misleading at a 7.3% positive rate, because always saying "no" is 92.7% accurate. The
main metric is therefore **average precision (AP)**, reported next to the positive rate ("times better than
guessing"). Recall, precision, ROC-AUC, calibration error and precision of ranked alert lists are reported too.

## 6. Results

| | 2021 | **2022 (one-time test)** |
|---|---:|---:|
| Moments | 13.2 M | 13.8 M |
| AP | 0.276 | **0.278** |
| Times better than guessing | 3.8x | **3.6x** |
| On 4 states never seen in training | 4.0x | **3.7x** |
| Recall at the frozen cut-off | 48% | **49%** |
| Precision at the frozen cut-off | 23% | **23%** |
| Precision of the riskiest 1% | 56% | **57%** |
| Calibration error | 0.34 pts | **0.47 pts** |

**The 2022 test was clean.** Before scoring 2022, the job rebuilt 2021 from the raw files and checked it against the
original run: all 11,427,540 rows and all 63 features matched exactly, with the same AP. Nothing was tuned after 2022
was opened.

**Where it works.**
- It catches 97-98% of escalations during tornado and severe-thunderstorm warnings.
- It is up to 24x better than guessing in quiet plains states.
- It is weakest in dense, often-disrupted grids (Puerto Rico and DC 1.6x, Connecticut 2.4x) and at night.

**Explainability.** SHAP values over 100,000 moments show how much each feature group contributes:

| Feature group | Share |
|---|---:|
| County size and share out | 20% |
| Station weather | 16% |
| Outage in the last 3 hours | 15% |
| Last 24 hours | 14% |
| Neighbours and state | 11% |

A check that shuffled county sizes within each state lowered AP by 21% on training counties but only 2% on unseen
states. So the model partly memorises familiar counties, but its transfer to new places does not depend on that.

## 7. Dashboard

The Streamlit dashboard (`streamlit run app/dashboard.py`) has four pages: **Overview**, **Try the model**,
**How good is it?** and **Data and method**. It includes:
- **KPI tiles**, including the 2022 result.
- **What-if controls**: customers out, hour, warnings, wind and neighbours, with a live risk meter and SHAP reasons.
- **Filters**: a group selector for the 2022 test, a state lookup, and an EDA view selector.
- **Charts**: confusion matrix, model comparison, warnings, hours, a state tile map, months, calibration and
  feature importance.
- A **findings and limits** section.

It reads only small result tables and the frozen model, so it starts in seconds. Ten end-to-end tests cover every
page.

## 8. Conclusion

Spark makes it practical to turn 96 million raw outage reports, plus weather and warnings, into 63 leak-free
features for every county every 15 minutes. On a year locked away until the end, the frozen model ranked escalating
outages 3.6 times better than chance, kept that level on states it never saw, and its probabilities stayed
calibrated. A short "worst first" list is right more than half the time.

**Limitations.**
- The model predicts *reported* growth, which can lag or be batched by utilities.
- It leans on county size.
- Three in four alerts at the default setting are false alarms.

**Next steps.**
- Replace exact county size with size bands.
- Add utility-level reporting patterns.
- Replay real storms (for example Hurricane Ian, 2022) as event-level warnings.
