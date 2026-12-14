# An Open, Reproducible Model for Ranking Rural Hospitals by Risk of Closure or Conversion: Out-of-Time Comparison With Single Financial Ratios and With Variables From Existing Indices

## Abstract

**Purpose.** Existing rural hospital distress indices do not publish weights. We tested whether an open model built from public data, with a specification fixed before testing, ranks hospitals as well as models using existing index variables, and whether it also flags Rural Emergency Hospital (REH) conversions.

**Methods.** We linked Medicare cost reports, Provider of Services and county data to Sheps Center lists of closures and conversions. A hospital-year was positive if the hospital closed or converted in the next two calendar years and its report was public before the event. The specification was locked by time-based cross-validation on origins up to 2016; test origins 2018 to 2024 ({{test_rows}} hospital-years, {{test_events}} events) were scored once.

**Findings.** Total margin alone had an AUC of {{auc_base_total_margin}}. The locked logistic model reached {{auc_lr_full}} (95% CI {{ci_lr_full}}) and an ensemble with boosting {{auc_ensemble}}. A logistic model on approximations of Sheps index variables reached {{auc_fdi_proxy}}; the locked logit was not better (difference {{d_lr_full_fdi_proxy_short}}). The top 20% of hospital-years held {{r20_ensemble}} of events, but top-5% precision was {{p5_ensemble}}. Without refitting, REH conversions ranked at AUC {{reh_auc_ens}} (ensemble) and {{reh_auc_fdi}} (index variables). Data were public a median of {{lead_med_m}} months before events. Probabilities were too high in later years.

**Conclusions.** A simple open model on published index variables ranked hospitals as well as anything broader we built, and far better than single ratios. The contribution is an open, reproducible pipeline that also covers REH conversions, not higher accuracy.

**Keywords:** rural hospitals, hospital closures, financial distress, Rural Emergency Hospital, prediction model

## 1. Introduction

Rural hospitals are often the only nearby source of emergency and inpatient care. The Sheps Center counts 198 rural hospital closures and conversions since January 2005, 110 complete closures and 88 conversions that ended inpatient care but kept other services [@shepsclosures]. GAO found that 64 rural hospitals closed from 2013 through 2017, about 3 percent of rural hospitals in 2013, and that closures were generally preceded by financial distress [@gao2018]. In areas that lost a hospital, the median distance to general inpatient care rose from 3.4 to 23.9 miles between 2012 and 2018 [@gao2021].

Since January 2023 hospitals can also convert to the Rural Emergency Hospital designation, which pays a monthly facility amount plus 5 percent over the outpatient prospective payment rate and does not allow inpatient beds other than a distinct-part skilled nursing unit [@cmsreh; @rhihubreh]. The Sheps Center tracks REH conversions separately and does not count them as closures [@shepsclosures; @shepsreh].

Risk indices already exist. The Sheps Center's Financial Distress Index (FDI) is described by its authors as a non-proprietary formula built largely from cost reports [@rhihubwebinar; @holmes2017; @malone2024; @malone2025]. The Chartis Center for Rural Health publishes a count of rural hospitals it considers vulnerable to closure, 417 in its 2026 analysis [@chartis2026]. Neither publishes model weights in a form we could locate and reuse.

This paper does not try to replace these indices. Its aims are narrower: (1) to build an open, fully reproducible model from public data, with every feature taken from a cost report received before the outcome window; (2) to test it by forecasting later years with a specification fixed in advance, against single financial ratios and against logistic models built on the variables the two indices have published; (3) to check whether the same score flags REH conversions; and (4) to describe how much warning time the data allow and which characteristics drive the ranking.

## 2. Related work

Kaufman and colleagues compared rural hospitals that closed in 2010 to 2014 with those that stayed open and found lower profitability, liquidity, equity, volume and staffing among closing critical access hospitals [@kaufman2016]. Holmes, Kaufman and Pink built a latent distress index from unprofitability, equity decline, insolvency and closure for 2,466 rural hospitals from 2000 through 2013, with a c-statistic of 0.74 in a validation sample [@holmes2017]. An updated model by Malone and colleagues used 14,116 hospital-years of 2,311 rural hospitals from 2013 to 2019, randomly split into training and test sets, and reported an AUC of 0.87 for a combined outcome of negative cash flow margin, negative equity or closure [@malone2025]. The companion brief lists the variable families of the updated index: profitability in the current and prior two years, outpatient share of revenue, uncompensated care, Medicare and Medicaid payer mix measured with charges, ownership, size, system affiliation, and market characteristics including Medicare Advantage penetration [@malone2024]. Because that outcome includes distress as well as closure and the split was random, its AUC is not directly comparable with ours.

Karim and colleagues found that a high fixed-to-total cost ratio was associated with distress and closure among 2,394 rural hospitals [@karim2026]. Al-Amin and colleagues studied 2,248 rural hospitals, of which 2.58 percent closed and 1.82 percent converted [@alamin2026]. An ASPE brief described 2,064 rural hospitals with 125 closures or conversions from 2012 to 2023; its Cox model, fitted on 2,005 hospitals with 120 events, gave hazard ratios of 3.04 for for-profit ownership (against government), 0.43 for critical access status and 0.34 for profit margin [@volkov2026]. A systematic review of 15 studies found none that used machine learning for rural closure and called for early warning systems [@balakrishnan2025]. Other recent work models hospital bankruptcy [@beauvais2026] and proposes a vulnerability measure for all US hospitals [@bernardi2026]. The Chartis index is described as a multilevel logistic regression with ten published indicators [@chartisweb].

## 3. Methods

### 3.1 Data

All inputs are public and were downloaded on 13 December 2026; URLs and SHA-256 hashes are in `data/raw/SOURCES.md`. We used CMS cost reports for Form CMS-2552-10, file years 2010 to 2025 [@hcris] ({{ds_hcris_report_rows}} reports), keeping one full-year report (300 to 400 days) per provider and fiscal-year-end year. Hospital attributes come from the CMS Provider of Services file [@pos]. A hospital is rural if it is a critical access hospital (CAH) or its ZIP code has a primary rural-urban commuting area code of 4 or higher [@ruca]. This gives {{ds_rural_acute_hospitals_in_panel}} hospitals with at least one usable report. County uninsured rates [@sahie] and population [@popest] are lagged to the release a forecaster would have had (two years and one year), and Medicaid expansion dates come from KFF [@kff].

Outcomes come from the Sheps Center closure list (data file dated 11/06/2026; {{ds_sheps_since_2010}} events from 2010 on) and REH list (data file dated 9/16/2026; {{ds_reh_total}} entries, of which 56 were operating as REHs) [@shepsclosures; @shepsreh]. Neither list has a certification number, so we matched entries by state, ZIP code, city and name, checked against Provider of Services termination dates and the last cost report. {{ds_sheps_since_2010_matched_ccn}} of {{ds_sheps_since_2010}} closure entries since 2010 and {{ds_reh_matched_ccn}} of {{ds_reh_total}} REH entries were matched. A manual audit of every match far from its termination or last report date corrected three matches, excluded two ambiguous campus closures and added two missed matches (`tables/match_audit.csv`).

### 3.2 Outcome and timing

The forecast origin t is the calendar year in which a fiscal year ends. The primary outcome for hospital-year (h, t) is a Sheps closure or conversion in calendar year t+1 or t+2. A report is treated as available on its contractor receipt date (else processing date, else 150 days after fiscal year end). Rows whose fiscal year ended on or after the event ({{ds_rows_dropped_fy_after_event}}) or whose report was received on or after the event ({{ds_rows_dropped_report_after_event}}) are dropped, and the pipeline asserts that every positive row was available before its event. REH conversion in t+1 or t+2 is a secondary outcome; REH converters count as non-events for the primary outcome, and rows received after a conversion are excluded from the REH analysis.

### 3.3 Features

Features come from the report for year t and earlier reports of the same hospital: patient-service margin, total margin and other-income share excluding COVID-19 relief funds reported on Worksheet G-3 line 24.50 [@chartis2026], days cash on hand, balance sheet ratios, plant age, receivable days, payer and outpatient mix, volume, size (log net patient revenue), one- and two-year lags and changes, and context (CAH status, rurality, ownership, county uninsured rate and population change, Medicaid expansion). Ratios are winsorized at percentiles computed on development years only. Definitions are in Supplementary Appendix S2.

### 3.4 Models, locked specification and test design

We fit L2-regularized logistic regression and gradient boosting, and an ensemble that averages the two. The candidate menu was three nested feature sets (financial; financial plus trends; all features) crossed with four penalty values for the logit and four depth and tree-count settings for boosting. The specification was chosen by time-based cross-validation inside the development years: for validation origins 2014, 2015 and 2016, models were fitted on origins up to two years earlier and the pooled validation AUC was compared ({{val_events}} validation events, labels closed by the end of 2018). The selection script discards all rows after origin 2016 before fitting and writes the choice to a hashed file (`tables/locked_spec.json`, {{spec_sha}}); the evaluation script only reads that file. The locked choices were: logit, {{sel_lr}} (validation AUC {{val_lr}}); boosting, {{sel_gb}} (validation AUC {{val_gb}}).

*Test.* For each test origin T from 2018 to 2024 we refit the locked specification on origins up to T minus 2, whose label windows had closed by the end of year T, predict origin T and pool predictions.

*Disclosure.* An earlier version of this analysis looked at the test origins once, and after that look a compact feature set and three engineered margin features were added and selected. That model was reported with a test AUC of 0.836, and scores {{posthoc_auc}} when rerun on the corrected data described here. Because those additions were informed by the test data, they were removed from the candidate menu, and the specification was re-locked as described above. No test result for the locked specification was seen before it was fixed. The test origins are still not untouched in the strictest sense, because they were seen once under the earlier specification. For transparency, Supplementary Table S3 gives the test AUC of every candidate logit configuration ({{cand_lo}} to {{cand_hi}}); none of these values was used for any choice.

### 3.5 Comparators and metrics

Single-ratio baselines rank hospitals by patient-service margin, total margin excluding relief funds, days cash on hand or equity ratio. Because index weights are not published, we estimated logistic regressions on approximations of each index's published variables, tuned by the same locked procedure. The *FDI-variable proxy* uses total margin in the current and prior two years, outpatient share of charges, Medicare and Medicaid shares of inpatient days (in place of the charge-based payer mix in the brief), ownership, CAH status and size. The *Chartis-indicator proxy* uses occupancy, length of stay, revenue growth, loss years, Medicaid expansion, Medicare share of days, plant age, government ownership and CAH status. We could not build uncompensated care, system affiliation, Medicare Advantage penetration, market measures or case mix, so these proxies are not the official scores.

We report AUC with 95% intervals from a hospital-cluster bootstrap (1,000 resamples), paired bootstrap AUC differences, recall and precision in the top 5, 10 and 20 percent of hospital-years in each test year, calibration by decile, calibration slope and Brier score. Standardized logit coefficients and SHAP values describe what drives the score.

### 3.6 Ethics

The study uses only public, facility-level administrative data and involves no human participants or individual records, so institutional review board review was not required.

## 4. Results

### 4.1 Sample

The test period has {{test_rows}} hospital-years from {{test_hospitals}} hospitals and {{test_events}} events, a rate of {{base_rate}} per hospital-year; origins before 2018 have {{train_events}} events, {{dev_events}} of them in the development origins up to 2016. CAHs are {{cah_all}} of hospital-years but {{cah_events}} of events. At the last report before the event window, hospitals that went on to close or convert had a median total margin of {{pr_tm_c}} against {{pr_tm_o}} for all others, days cash on hand of {{pr_dc_c}} against {{pr_dc_o}}, and an equity ratio of {{pr_eq_c}} against {{pr_eq_o}} (Table 1).

**Table 1. Financial profile at the last report before the event window, origins 2012 to 2024.**

{{TABLE_PROFILE}}

### 4.2 Discrimination

Among single ratios, total margin excluding relief funds did best (AUC {{auc_base_total_margin}}, 95% CI {{ci_base_total_margin}}); patient-service margin reached {{auc_base_op_margin}} and days cash on hand {{auc_base_days_cash}} (Table 2). The locked logit reached {{auc_lr_full}} ({{ci_lr_full}}), boosting {{auc_gb_full}} ({{ci_gb_full}}) and the ensemble {{auc_ensemble}} ({{ci_ensemble}}). The FDI-variable proxy reached {{auc_fdi_proxy}} ({{ci_fdi_proxy}}) and the Chartis-indicator proxy {{auc_chartis_proxy}} ({{ci_chartis_proxy}}).

The locked logit beat total margin alone by {{d_lr_full_base_total_margin}} but was {{d_lr_full_fdi_proxy}} relative to the FDI-variable proxy, and the ensemble was {{d_ensemble_fdi_proxy}} (Table 3). Our broader feature set therefore did not improve on a ten-variable logistic model built on the published Sheps variable families; if anything it did slightly worse, within noise. The FDI-variable proxy also had the highest validation AUC among all configurations ({{val_fdi}}), but it was a comparator and not on our candidate menu. The post hoc compact model described in Section 3.4, which overlaps heavily with the FDI-variable proxy, scored {{posthoc_auc}}; that number should not be read as an estimate of performance.

**Table 2. Out-of-time performance, pooled over test origins 2018 to 2024.** Recall and precision refer to the top 5, 10 or 20 percent of hospital-years in each test year, pooled.

{{TABLE_HEADLINE}}

**Table 3. Paired AUC differences (hospital-cluster bootstrap).**

{{TABLE_DIFFS}}

![Figure 1. Out-of-time ROC curves, pooled over test origins 2018 to 2024.](figures/fig2_roc.png)

Because events are rare, precision is low even at the top. The top 5 percent of hospital-years by ensemble score in each test year contained {{r5_ensemble}} of events with a precision of {{p5_ensemble}} (lift {{lift5_ensemble}}); the top 10 percent contained {{r10_ensemble}} and the top 20 percent {{r20_ensemble}}, against {{r20_base_total_margin}} for total margin alone and {{r20_fdi_proxy}} for the FDI-variable proxy (Supplementary S4). By test origin the ensemble AUC ranged from {{ens_auc_min}} to {{ens_auc_max}}, with 4 to 20 events a year (Supplementary S5).

### 4.3 Lead time

Among positive hospital-years the median time from report availability to the event was {{lead_med}} days, about {{lead_med_m}} months (interquartile range {{lead_q25_m}} to {{lead_q75_m}} months). This is the time between when the data were public and the event, not a measured lead time of an operating warning system. The logit's AUC was {{y1_auc_lr}} for events in the next calendar year ({{y1_events}} events) and {{y2_auc_lr}} for events only in the second year ({{y2_events}} events), so ranking at the two-year horizon was somewhat weaker than at one year.

### 4.4 Rural Emergency Hospital conversions

For origins 2021 to 2024 there were {{reh_events}} hospital-years followed by an REH conversion within two years, against {{clo2124_events}} closure events in the same origins. Without refitting, and with REH converters counted as non-events in training, the ensemble ranked REH conversions with an AUC of {{reh_auc_ens}}, against {{reh_auc_tm}} for total margin alone and {{reh_auc_dc}} for days cash alone. For the union of closures and REH conversions ({{any_events}} events) it reached {{any_auc_ens}}. Hospitals that give up inpatient beds share traits with those that close, such as small size, low occupancy and weak margins, but the result may partly reflect eligibility rules (CAHs and rural hospitals with 50 or fewer beds [@rhihubreh]), and an REH conversion is often a choice to keep services open, not a failure.

### 4.5 Calibration

Probabilities were too high in the later test years. The pooled mean ensemble prediction was {{cal_pred}} against an observed rate of {{base_rate}}; the calibration slope was {{cal_slope_ens}} for the ensemble and {{cal_slope_lr}} for the logit, and the ensemble Brier score ({{brier_ens}}) was worse than that of a constant base-rate prediction ({{brier_base}}). For origin 2018 the mean ensemble prediction was {{yr18_pred}} against {{yr18_obs}} observed; for origin 2024, {{yr24_pred}} against {{yr24_obs}}. In the top decile the ensemble predicted {{top_dec_pred}} and {{top_dec_obs}} occurred, while the lowest five deciles held {{low5_events}} of {{test_events}} events (Supplementary S7). The score is useful for ranking; its probabilities need recalibration before being read as risks.

### 4.6 What drives the ranking

The largest standardized logit effects (Table 4) were size (odds ratio {{or_log_npr}} per standard deviation of log net patient revenue), occupancy ({{or_occupancy}}), total margin excluding relief funds ({{or_total_margin_exphe}}) and CAH status ({{or_is_cah}}). Patient-service margin has an odds ratio above one ({{or_op_margin}}) only because it is entered together with total margin, with which it is strongly correlated; on its own a lower margin means higher risk (Table 1). For boosting, the largest mean absolute SHAP values were for total margin ({{shap_total_margin_exphe}}), occupancy ({{shap_occupancy}}) and size ({{shap_log_npr}}). These point the same way as the ASPE hazard ratios for CAH status and margin [@volkov2026]. They are associations among correlated inputs, not causes.

**Table 4. Largest standardized coefficients of the locked logit (fitted on origins up to 2022).**

{{TABLE_COEF}}

## 5. Discussion

**Principal findings.** With a specification fixed on development years and a single test run, a logistic model of public cost report data ranked rural hospitals far better than any single financial ratio, but it was not better than a ten-variable logistic model built on the variables the Sheps Center has published for its index; the locked logit scored a little lower and the ensemble about the same. The honest reading is parity at best with what existing index variables already capture, and no gain from a broader set of inputs or from gradient boosting. The earlier, higher test figure for our own model came from choices made after seeing the test data and did not hold up once those choices were removed. What the work does offer is an open pipeline that anyone can rerun, evidence that the same scores also rank REH conversions, an estimate of how long before an event the data are public, and a description of what drives the ranking: small size, low occupancy, weak total margin and non-CAH status.

**Comparison with prior work.** Our AUCs are not comparable with the 0.87 reported for the updated FDI, which used a broader outcome and a random hospital split [@malone2025]. In our data, a random split of hospitals gave a logit AUC of {{rand_auc}}, close to the out-of-time figure, so the forecasting design itself did not cost much discrimination here.

**Uses.** A transparent ranking that anyone can rerun when new cost reports arrive may help state offices of rural health, Flex programs and associations decide where to offer technical assistance, including states now allocating Rural Health Transformation Program funds ($50 billion over five years) [@cmsrhtp]. Because the Sheps closure list does not count REH conversions, a closure-only view undercounts hospitals leaving inpatient care: the lists used here include {{reh_n_2326}} REH conversions and {{clo_n_2326}} closures and conversions dated 2023 to 2026. At the top-5-percent cutoff only {{p5_ensemble}} of flagged hospital-years had an event, so the score should not be used for any adverse decision about a hospital, and a high rank is not a judgment about management. The Sheps authors give similar advice for the FDI, which they call a screen, not a diagnosis [@rhihubwebinar]. We did not test whether any intervention changes outcomes.

**Limitations.** There are only {{test_events}} test events, so intervals are wide and small differences between models are noise. The test origins were seen once under an earlier specification (Section 3.4). Matching the Sheps lists to certification numbers is imperfect, and hospitals that stop filing before closing are missed. Cost reports are self-reported and only partly audited, and a study of their administrative expense data found many mislabeled entries [@sahni2025]; the CMS extract holds the latest version of each report, so some values were revised after the date we treat them as available; the design is leakage-controlled, not leakage-free. Relief funds are removed only when reported on line 24.50, which held an amount on {{phe_share_2020}} of all 2020 hospital reports in the CMS file. The rural universe uses 2020 commuting codes for all years. Our index proxies lack several published inputs and are re-estimated on our outcome, so the real indices may perform differently. The 2025 and 2026 reports are still arriving, which affects the most recent origins. A published risk score can also influence lenders, vendors and staff, and the model knows nothing about community need.

## 6. Conclusions

Public cost report data rank rural hospitals by risk of closure or conversion much better than any single ratio, and a simple logistic model on the variables published for the Sheps index does as well as the broader models we tried. The same scores also rank REH conversions, which closure counts leave out. Probabilities need recalibration, and precision at the top is low. The code and data hashes are released so that others can check and rerun the work. Hospital-level risk scores are not published, to avoid harm to named facilities; they can be regenerated from the public code and data. A ranking of this kind is a statistical screen and not a judgment about any hospital.

## Declarations

**Data availability.** All data are public. Source files, download URLs, retrieval dates and SHA-256 hashes are listed in `data/raw/SOURCES.md`. Code to reproduce all results: https://github.com/kartikey54/rural-hospital-early-warning (public at submission). Hospital-level risk scores are not published, to avoid harm to named facilities; they can be regenerated from the public code and data.

**Code availability.** Code to reproduce all results is at https://github.com/kartikey54/rural-hospital-early-warning (public at submission), under the MIT license; `code/run_all.py` downloads the raw data and regenerates every number, table and figure.

**Funding.** None.

**Competing interests.** The author may in the future offer paid analysis or software services related to hospital financial risk. No funder, hospital, health system or payer was involved in this work.

**Ethics.** Public, facility-level data; not human subjects research.

**Author contributions.** Kartikey Sharma designed the study, built the data pipeline, analysed the data and wrote the manuscript.

**Reporting.** Reporting follows the TRIPOD+AI guideline for prediction model studies where applicable.

## References

{{REFERENCES}}

## Supplementary Appendix

### S1. Panel and events by origin

{{TABLE_PANEL}}

![Figure S1. Rural hospital closures, conversions and REH conversions per year, from the Sheps Center lists.](figures/fig1_events_by_year.png)

### S2. Variable definitions

Worksheet G (balance sheet), column 1: cash line 1, temporary investments line 2, total current assets line 11, total fixed assets line 30, total assets line 36, current liabilities line 45, long-term liabilities line 50, total liabilities line 51, fund balance line 59. Worksheet G-3: total patient revenue line 1, contractual allowances line 2, net patient revenue line 3, operating expenses line 4, net income from service to patients line 5, COVID-19 relief funds line 24.50, total other income line 25, net income line 29. Worksheet G-2 line 28: inpatient, outpatient and total patient revenue. Worksheet S-3 Part I line 14: beds, bed days, Medicare, Medicaid and total days, discharges, FTEs. Patient-service margin = line 5 / line 3. Total margin excluding relief funds = (line 29 minus line 24.50) / (line 3 plus line 25 minus line 24.50). Days cash = (cash plus temporary investments) / (operating expense / 365), without removing depreciation. We inferred line meanings from the data layout, the consistency of totals and the CMS documentation. Missing values are imputed with the training median.

### S3. Specification search and test AUC of every candidate

Validation (development years only; used for the locked choice):

{{TABLE_SELECT}}

Test AUC of every logit candidate, computed after locking for transparency only. The "compact" rows are the post hoc set described in Section 3.4 and were not candidates.

{{TABLE_CAND}}

### S4. Top-k capture

{{TABLE_TOPK}}

![Figure S2. Share of events inside the flagged group.](figures/fig3_recall_topk.png)

### S5. AUC by test origin

{{TABLE_YEAR}}

![Figure S3. AUC by test origin.](figures/fig5_auc_by_year.png)

### S6. Subgroups and alternative outcomes (no refitting)

{{TABLE_SUBGROUPS}}

Excluding the pandemic origins 2020 to 2022 the logit AUC was {{nocovid_auc_lr}} (total margin alone {{nocovid_auc_tm}}). For origin 2021, {{neg_incl_2021}} of hospital-years had a negative total margin with relief funds included and {{neg_excl_2021}} with them excluded.

### S7. Calibration by decile

{{TABLE_CAL}}

![Figure S4. Calibration by decile.](figures/fig4_calibration.png)

### S8. Persistent financial distress as an alternative outcome

Total margin excluding relief funds below zero in both of the next two fiscal years occurred in {{dist_rate}} of {{dist_rows}} test hospital-years (origins 2018 to 2022, models refitted with a three-year lag).

{{TABLE_DIST}}

### S9. Drivers and profile figures

![Figure S5. SHAP summary for the boosting model.](figures/fig6_shap_summary.png)

![Figure S6. Largest logit coefficients.](figures/fig7_logit_coefficients.png)

![Figure S7. Financial profile by later closure or conversion.](figures/fig8_profile.png)

![Figure S8. Time from report availability to event.](figures/fig9_lead_time.png)

### S10. Matching of closure and REH lists to certification numbers

Of {{term_n}} matched closure entries since 2010 whose certification number has a Provider of Services termination date, {{term_agree}} ({{term_agree_pct}}) terminated within 18 months of the Sheps event date. {{ds_sheps_2012_on_matched_ccn}} of {{ds_sheps_2012_on}} entries from 2012 on were matched and {{ds_sheps_2012_on_with_positive_row}} produced a usable positive hospital-year. The full audit, with method (automatic, manual, excluded) for every entry, is in `tables/match_audit.csv`.
