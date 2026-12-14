# Watchlist: current statistical risk ranking, rural hospitals

**Not published.** Hospital-level risk scores are not published, to avoid harm to named facilities. Running `code/run_all.py` regenerates `watchlist_current.csv` on your own machine from the public code and data; this note describes that local file.

**Read this first.** The file `watchlist_current.csv` is a statistical ranking built only from public Medicare cost reports, county data and ownership. It is not a judgment about any hospital's management, quality of care or future, and it is not a prediction that any named hospital will close. Most hospitals near the top of the list will not close or convert in the next two years: in our out-of-time test, among the top 5% of hospital-years by this score only {{p5_ensemble}} had a closure or conversion in the following two calendar years. The model sees no information about plans, affiliations, grants, state support or community need, and the cost reports it uses can be one to two years old. The ranking is meant only as a screen for where state programs and associations might offer help. Please do not cite a hospital's position on this list as evidence about that hospital.

## What is in the file

`watchlist_current.csv`, {{w_n}} rows, one per active rural hospital whose latest cost report has a fiscal year ending in 2024 or later.

| Column | Meaning |
|---|---|
| rank, tier | Rank by risk score. Tier 1 is the top 5%, tier 2 the next 5%, tier 3 the next 10%, tier 4 the rest. |
| ccn, hospital, city, state | CMS certification number and name from the CMS Provider of Services file |
| critical_access, beds_reported | CAH status (by certification number range) and beds from the cost report |
| latest_fiscal_year_end | Fiscal year end of the report scored |
| risk_score | Average of the locked logit and boosting predicted probabilities for closure or conversion within two calendar years. Treat as a relative score: in testing, probabilities ran higher than observed rates (mean predicted {{cal_pred}} against observed {{base_rate}}). |
| total_margin, operating_margin, days_cash_on_hand, equity_ratio | Selected inputs from the same report. operating_margin here is net patient revenue less operating expense over net patient revenue, which excludes non-patient income, so it is lower than margins quoted elsewhere. |
| reports_in_history | Number of cost reports we have for the hospital since 2011. Hospitals with 3 or fewer ({{w_new_hosp}} on this list) are new, reorganized or changed certification numbers, and their scores are less reliable. |
| main_statistical_drivers | Up to three inputs that push the logit score up the most. These are associations in a model, not causes. |

`not_scored_no_recent_report.csv` lists hospitals whose last report in the file is from 2021 to 2023, so they could not be scored. {{w_notscored}} hospitals.

## How it was built

Model and data are described in `paper.md`. The model specification was locked on development years (origins up to 2016) before the test evaluation. The final models are refitted with that specification on all hospital-years with origins up to 2023 ({{w_train_rows}} hospital-years, {{w_train_events}} events) and applied to each hospital's latest report. Hospitals already closed, converted, terminated, or converted to a Rural Emergency Hospital are excluded, as are state psychiatric hospitals, Veterans Affairs and Indian Health Service facilities and hospitals outside the 50 states and DC. Rural means a critical access hospital or a ZIP code with primary RUCA code 4 or higher; it is close to, not identical to, the definition used by the Sheps Center.

## Known problems

- Cost reports are self-reported, reflect the latest settled version, and can lag. Fiscal year 2025 and 2026 reports are still arriving.
- A hospital that stops filing disappears from the data. A hospital that just merged or changed its certification number may look new.
- The score knows nothing about community need, management plans, grants, affiliations, pending sales or state support. It is built only from public cost report numbers, county data and ownership.
- REH conversion is often a choice to keep a hospital open. A high score is not necessarily a prediction of closure.
- Please do not use this file to deny credit, contracts or services to any hospital.
- The paper does not discuss or single out any named hospital, and neither should anyone using this file.
