# An Open, Reproducible Model for Ranking Rural Hospitals by Risk of Closure or Conversion: Out-of-Time Comparison With Single Financial Ratios and With Variables From Existing Indices

**Kartikey Sharma**  
Independent researcher  
sk54az@gmail.com  
ORCID: ORCID_PENDING

## Abstract

**Purpose.** Existing rural hospital distress indices do not publish weights. We tested whether an open model built from public data, with a specification fixed before testing, ranks hospitals as well as models using existing index variables, and whether it also flags Rural Emergency Hospital (REH) conversions.

**Methods.** We linked Medicare cost reports, Provider of Services and county data to Sheps Center lists of closures and conversions. A hospital-year was positive if the hospital closed or converted in the next two calendar years and its report was public before the event. The specification was locked by time-based cross-validation on origins up to 2016; test origins 2018 to 2024 (15,714 hospital-years, 67 events) were scored once.

**Findings.** Total margin alone had an AUC of 0.715. The locked logistic model reached 0.812 (95% CI 0.755 to 0.867) and an ensemble with boosting 0.831. A logistic model on approximations of Sheps index variables reached 0.835; the locked logit was not better (difference -0.022; 95% CI -0.072 to +0.023). The top 20% of hospital-years held 67% of events, but top-5% precision was 2.4%. Without refitting, REH conversions ranked at AUC 0.894 (ensemble) and 0.913 (index variables). Data were public a median of 10 months before events. Probabilities were too high in later years.

**Conclusions.** A simple open model on published index variables ranked hospitals as well as anything broader we built, and far better than single ratios. The contribution is an open, reproducible pipeline that also covers REH conversions, not higher accuracy.

**Keywords:** rural hospitals, hospital closures, financial distress, Rural Emergency Hospital, prediction model

## 1. Introduction

Rural hospitals are often the only nearby source of emergency and inpatient care. The Sheps Center counts 198 rural hospital closures and conversions since January 2005, 110 complete closures and 88 conversions that ended inpatient care but kept other services [1]. GAO found that 64 rural hospitals closed from 2013 through 2017, about 3 percent of rural hospitals in 2013, and that closures were generally preceded by financial distress [2]. In areas that lost a hospital, the median distance to general inpatient care rose from 3.4 to 23.9 miles between 2012 and 2018 [3].

Since January 2023 hospitals can also convert to the Rural Emergency Hospital designation, which pays a monthly facility amount plus 5 percent over the outpatient prospective payment rate and does not allow inpatient beds other than a distinct-part skilled nursing unit [4,5]. The Sheps Center tracks REH conversions separately and does not count them as closures [1,6].

Risk indices already exist. The Sheps Center's Financial Distress Index (FDI) is described by its authors as a non-proprietary formula built largely from cost reports [7,8,9,10]. The Chartis Center for Rural Health publishes a count of rural hospitals it considers vulnerable to closure, 417 in its 2026 analysis [11]. Neither publishes model weights in a form we could locate and reuse.

This paper does not try to replace these indices. Its aims are narrower: (1) to build an open, fully reproducible model from public data, with every feature taken from a cost report received before the outcome window; (2) to test it by forecasting later years with a specification fixed in advance, against single financial ratios and against logistic models built on the variables the two indices have published; (3) to check whether the same score flags REH conversions; and (4) to describe how much warning time the data allow and which characteristics drive the ranking.

## 2. Related work

Kaufman and colleagues compared rural hospitals that closed in 2010 to 2014 with those that stayed open and found lower profitability, liquidity, equity, volume and staffing among closing critical access hospitals [12]. Holmes, Kaufman and Pink built a latent distress index from unprofitability, equity decline, insolvency and closure for 2,466 rural hospitals from 2000 through 2013, with a c-statistic of 0.74 in a validation sample [8]. An updated model by Malone and colleagues used 14,116 hospital-years of 2,311 rural hospitals from 2013 to 2019, randomly split into training and test sets, and reported an AUC of 0.87 for a combined outcome of negative cash flow margin, negative equity or closure [10]. The companion brief lists the variable families of the updated index: profitability in the current and prior two years, outpatient share of revenue, uncompensated care, Medicare and Medicaid payer mix measured with charges, ownership, size, system affiliation, and market characteristics including Medicare Advantage penetration [9]. Because that outcome includes distress as well as closure and the split was random, its AUC is not directly comparable with ours.

Karim and colleagues found that a high fixed-to-total cost ratio was associated with distress and closure among 2,394 rural hospitals [13]. Al-Amin and colleagues studied 2,248 rural hospitals, of which 2.58 percent closed and 1.82 percent converted [14]. An ASPE brief described 2,064 rural hospitals with 125 closures or conversions from 2012 to 2023; its Cox model, fitted on 2,005 hospitals with 120 events, gave hazard ratios of 3.04 for for-profit ownership (against government), 0.43 for critical access status and 0.34 for profit margin [15]. A systematic review of 15 studies found none that used machine learning for rural closure and called for early warning systems [16]. Other recent work models hospital bankruptcy [17] and proposes a vulnerability measure for all US hospitals [18]. The Chartis index is described as a multilevel logistic regression with ten published indicators [19].

## 3. Methods

### 3.1 Data

All inputs are public and were downloaded on 13 December 2026; URLs and SHA-256 hashes are in `data/raw/SOURCES.md`. We used CMS cost reports for Form CMS-2552-10, file years 2010 to 2025 [20] (92,346 reports), keeping one full-year report (300 to 400 days) per provider and fiscal-year-end year. Hospital attributes come from the CMS Provider of Services file [21]. A hospital is rural if it is a critical access hospital (CAH) or its ZIP code has a primary rural-urban commuting area code of 4 or higher [22]. This gives 2,570 hospitals with at least one usable report. County uninsured rates [23] and population [24] are lagged to the release a forecaster would have had (two years and one year), and Medicaid expansion dates come from KFF [25].

Outcomes come from the Sheps Center closure list (data file dated 11/06/2026; 155 events from 2010 on) and REH list (data file dated 9/16/2026; 61 entries, of which 56 were operating as REHs) [1,6]. Neither list has a certification number, so we matched entries by state, ZIP code, city and name, checked against Provider of Services termination dates and the last cost report. 144 of 155 closure entries since 2010 and 58 of 61 REH entries were matched. A manual audit of every match far from its termination or last report date corrected three matches, excluded two ambiguous campus closures and added two missed matches (`tables/match_audit.csv`).

### 3.2 Outcome and timing

The forecast origin t is the calendar year in which a fiscal year ends. The primary outcome for hospital-year (h, t) is a Sheps closure or conversion in calendar year t+1 or t+2. A report is treated as available on its contractor receipt date (else processing date, else 150 days after fiscal year end). Rows whose fiscal year ended on or after the event (31) or whose report was received on or after the event (51) are dropped, and the pipeline asserts that every positive row was available before its event. REH conversion in t+1 or t+2 is a secondary outcome; REH converters count as non-events for the primary outcome, and rows received after a conversion are excluded from the REH analysis.

### 3.3 Features

Features come from the report for year t and earlier reports of the same hospital: patient-service margin, total margin and other-income share excluding COVID-19 relief funds reported on Worksheet G-3 line 24.50 [11], days cash on hand, balance sheet ratios, plant age, receivable days, payer and outpatient mix, volume, size (log net patient revenue), one- and two-year lags and changes, and context (CAH status, rurality, ownership, county uninsured rate and population change, Medicaid expansion). Ratios are winsorized at percentiles computed on development years only. Definitions are in Supplementary Appendix S2.

### 3.4 Models, locked specification and test design

We fit L2-regularized logistic regression and gradient boosting, and an ensemble that averages the two. The candidate menu was three nested feature sets (financial; financial plus trends; all features) crossed with four penalty values for the logit and four depth and tree-count settings for boosting. The specification was chosen by time-based cross-validation inside the development years: for validation origins 2014, 2015 and 2016, models were fitted on origins up to two years earlier and the pooled validation AUC was compared (44 validation events, labels closed by the end of 2018). The selection script discards all rows after origin 2016 before fitting and writes the choice to a hashed file (`tables/locked_spec.json`, 8df68f0da01d); the evaluation script only reads that file. The locked choices were: logit, full feature set, C = 1.0 (validation AUC 0.855); boosting, full feature set, depth 2, 100 trees (validation AUC 0.799).

*Test.* For each test origin T from 2018 to 2024 we refit the locked specification on origins up to T minus 2, whose label windows had closed by the end of year T, predict origin T and pool predictions.

*Disclosure.* An earlier version of this analysis looked at the test origins once, and after that look a compact feature set and three engineered margin features were added and selected. That model was reported with a test AUC of 0.836, and scores 0.844 when rerun on the corrected data described here. Because those additions were informed by the test data, they were removed from the candidate menu, and the specification was re-locked as described above. No test result for the locked specification was seen before it was fixed. The test origins are still not untouched in the strictest sense, because they were seen once under the earlier specification. For transparency, Supplementary Table S3 gives the test AUC of every candidate logit configuration (0.799 to 0.823); none of these values was used for any choice.

### 3.5 Comparators and metrics

Single-ratio baselines rank hospitals by patient-service margin, total margin excluding relief funds, days cash on hand or equity ratio. Because index weights are not published, we estimated logistic regressions on approximations of each index's published variables, tuned by the same locked procedure. The *FDI-variable proxy* uses total margin in the current and prior two years, outpatient share of charges, Medicare and Medicaid shares of inpatient days (in place of the charge-based payer mix in the brief), ownership, CAH status and size. The *Chartis-indicator proxy* uses occupancy, length of stay, revenue growth, loss years, Medicaid expansion, Medicare share of days, plant age, government ownership and CAH status. We could not build uncompensated care, system affiliation, Medicare Advantage penetration, market measures or case mix, so these proxies are not the official scores.

We report AUC with 95% intervals from a hospital-cluster bootstrap (1,000 resamples), paired bootstrap AUC differences, recall and precision in the top 5, 10 and 20 percent of hospital-years in each test year, calibration by decile, calibration slope and Brier score. Standardized logit coefficients and SHAP values describe what drives the score.

### 3.6 Ethics

The study uses only public, facility-level administrative data and involves no human participants or individual records, so institutional review board review was not required.

## 4. Results

### 4.1 Sample

The test period has 15,714 hospital-years from 2,373 hospitals and 67 events, a rate of 0.43% per hospital-year; origins before 2018 have 116 events, 95 of them in the development origins up to 2016. CAHs are 58% of hospital-years but 40% of events. At the last report before the event window, hospitals that went on to close or convert had a median total margin of -8.9% against 2.5% for all others, days cash on hand of 8.1 against 31.6, and an equity ratio of 0.19 against 0.59 (Table 1).

**Table 1. Financial profile at the last report before the event window, origins 2012 to 2024.**

| Measure | Median, closing or converting within 2 years | Median, all other hospital-years |
|---------------------------------|---------------------------------------:|-------------------------------:|
| Total margin (excl. relief funds) | -8.9% | 2.5% |
| Patient-service margin | -17.7% | -5.5% |
| Days cash on hand | 8.07 | 31.61 |
| Equity ratio | 0.19 | 0.59 |
| Current ratio | 1.04 | 2.14 |
| Occupancy (days / bed-days) | 17.9% | 32.5% |
| Medicare share of days | 57.4% | 50.0% |

### 4.2 Discrimination

Among single ratios, total margin excluding relief funds did best (AUC 0.715, 95% CI 0.640 to 0.788); patient-service margin reached 0.673 and days cash on hand 0.685 (Table 2). The locked logit reached 0.812 (0.755 to 0.867), boosting 0.804 (0.743 to 0.860) and the ensemble 0.831 (0.782 to 0.878). The FDI-variable proxy reached 0.835 (0.793 to 0.879) and the Chartis-indicator proxy 0.741 (0.658 to 0.822).

The locked logit beat total margin alone by +0.097 (95% CI +0.016 to +0.174) but was -0.022 (95% CI -0.072 to +0.023) relative to the FDI-variable proxy, and the ensemble was -0.003 (95% CI -0.053 to +0.042) (Table 3). Our broader feature set therefore did not improve on a ten-variable logistic model built on the published Sheps variable families; if anything it did slightly worse, within noise. The FDI-variable proxy also had the highest validation AUC among all configurations (0.847), but it was a comparator and not on our candidate menu. The post hoc compact model described in Section 3.4, which overlaps heavily with the FDI-variable proxy, scored 0.844; that number should not be read as an estimate of performance.

**Table 2. Out-of-time performance, pooled over test origins 2018 to 2024.** Recall and precision refer to the top 5, 10 or 20 percent of hospital-years in each test year, pooled.

| Model | AUC (95% CI) | Avg. precision | Precision, top 5% | Recall, top 5% | Recall, top 10% | Recall, top 20% |
|---------------------------------------|---------------------:|-------------:|----------------:|-------------:|--------------:|--------------:|
| Patient-service margin alone | 0.673 (0.602 to 0.746) | 0.010 | 1.3% | 15% | 25% | 42% |
| Total margin alone (excl. relief funds) | 0.715 (0.640 to 0.788) | 0.014 | 2.2% | 25% | 43% | 58% |
| Days cash on hand alone | 0.685 (0.608 to 0.759) | 0.010 | 1.5% | 18% | 28% | 37% |
| Equity ratio alone | 0.647 (0.551 to 0.735) | 0.009 | 1.7% | 19% | 31% | 48% |
| FDI-variable proxy (logit) | 0.835 (0.793 to 0.879) | 0.029 | 2.0% | 24% | 45% | 63% |
| Chartis-indicator proxy (logit) | 0.741 (0.658 to 0.822) | 0.026 | 2.2% | 25% | 42% | 54% |
| Locked logit | 0.812 (0.755 to 0.867) | 0.017 | 2.0% | 24% | 42% | 66% |
| Locked boosting | 0.804 (0.743 to 0.860) | 0.026 | 2.5% | 30% | 49% | 61% |
| Locked ensemble (logit + boosting) | 0.831 (0.782 to 0.878) | 0.023 | 2.4% | 28% | 49% | 67% |

**Table 3. Paired AUC differences (hospital-cluster bootstrap).**

| Comparison | AUC difference (95% CI) |
|-----------------------------------|-------------------------------:|
| Logit minus total margin alone | +0.097 (95% CI +0.016 to +0.174) |
| Logit minus FDI-variable proxy | -0.022 (95% CI -0.072 to +0.023) |
| Logit minus Chartis-indicator proxy | +0.070 (95% CI -0.006 to +0.142) |
| Ensemble minus total margin alone | +0.116 (95% CI +0.037 to +0.194) |
| Ensemble minus FDI-variable proxy | -0.003 (95% CI -0.053 to +0.042) |
| Boosting minus FDI-variable proxy | -0.031 (95% CI -0.088 to +0.025) |

![Figure 1. Out-of-time ROC curves, pooled over test origins 2018 to 2024.](figures/fig2_roc.png)

Because events are rare, precision is low even at the top. The top 5 percent of hospital-years by ensemble score in each test year contained 28% of events with a precision of 2.4% (lift 5.7); the top 10 percent contained 49% and the top 20 percent 67%, against 58% for total margin alone and 63% for the FDI-variable proxy (Supplementary S4). By test origin the ensemble AUC ranged from 0.79 to 0.90, with 4 to 20 events a year (Supplementary S5).

### 4.3 Lead time

Among positive hospital-years the median time from report availability to the event was 304 days, about 10 months (interquartile range 4 to 16 months). This is the time between when the data were public and the event, not a measured lead time of an operating warning system. The logit's AUC was 0.835 for events in the next calendar year (33 events) and 0.790 for events only in the second year (34 events), so ranking at the two-year horizon was somewhat weaker than at one year.

### 4.4 Rural Emergency Hospital conversions

For origins 2021 to 2024 there were 76 hospital-years followed by an REH conversion within two years, against 32 closure events in the same origins. Without refitting, and with REH converters counted as non-events in training, the ensemble ranked REH conversions with an AUC of 0.894, against 0.770 for total margin alone and 0.549 for days cash alone. For the union of closures and REH conversions (106 events) it reached 0.877. Hospitals that give up inpatient beds share traits with those that close, such as small size, low occupancy and weak margins, but the result may partly reflect eligibility rules (CAHs and rural hospitals with 50 or fewer beds [5]), and an REH conversion is often a choice to keep services open, not a failure.

### 4.5 Calibration

Probabilities were too high in the later test years. The pooled mean ensemble prediction was 0.62% against an observed rate of 0.43%; the calibration slope was 0.78 for the ensemble and 0.57 for the logit, and the ensemble Brier score (0.00447) was worse than that of a constant base-rate prediction (0.00425). For origin 2018 the mean ensemble prediction was 0.67% against 0.88% observed; for origin 2024, 0.47% against 0.18%. In the top decile the ensemble predicted 3.7% and 2.0% occurred, while the lowest five deciles held 3 of 67 events (Supplementary S7). The score is useful for ranking; its probabilities need recalibration before being read as risks.

### 4.6 What drives the ranking

The largest standardized logit effects (Table 4) were size (odds ratio 0.31 per standard deviation of log net patient revenue), occupancy (0.58), total margin excluding relief funds (0.62) and CAH status (0.67). Patient-service margin has an odds ratio above one (1.79) only because it is entered together with total margin, with which it is strongly correlated; on its own a lower margin means higher risk (Table 1). For boosting, the largest mean absolute SHAP values were for total margin (0.182), occupancy (0.133) and size (0.117). These point the same way as the ASPE hazard ratios for CAH status and margin [15]. They are associations among correlated inputs, not causes.

**Table 4. Largest standardized coefficients of the locked logit (fitted on origins up to 2022).**

| Predictor | Std. coefficient | Odds ratio per SD |
|---------------------------------------|---------------:|----------------:|
| Size (log net patient revenue) | -1.16 | 0.31 |
| Patient-service margin | 0.58 | 1.79 |
| Occupancy | -0.54 | 0.58 |
| Total margin, current year | -0.48 | 0.62 |
| Critical access hospital | -0.41 | 0.67 |
| Other-income share (excl. relief funds) | 0.37 | 1.44 |
| County population (log) | 0.36 | 1.44 |
| Operating loss two years running | -0.34 | 0.71 |

## 5. Discussion

**Principal findings.** With a specification fixed on development years and a single test run, a logistic model of public cost report data ranked rural hospitals far better than any single financial ratio, but it was not better than a ten-variable logistic model built on the variables the Sheps Center has published for its index; the locked logit scored a little lower and the ensemble about the same. The honest reading is parity at best with what existing index variables already capture, and no gain from a broader set of inputs or from gradient boosting. The earlier, higher test figure for our own model came from choices made after seeing the test data and did not hold up once those choices were removed. What the work does offer is an open pipeline that anyone can rerun, evidence that the same scores also rank REH conversions, an estimate of how long before an event the data are public, and a description of what drives the ranking: small size, low occupancy, weak total margin and non-CAH status.

**Comparison with prior work.** Our AUCs are not comparable with the 0.87 reported for the updated FDI, which used a broader outcome and a random hospital split [10]. In our data, a random split of hospitals gave a logit AUC of 0.804, close to the out-of-time figure, so the forecasting design itself did not cost much discrimination here.

**Uses.** A transparent ranking that anyone can rerun when new cost reports arrive may help state offices of rural health, Flex programs and associations decide where to offer technical assistance, including states now allocating Rural Health Transformation Program funds ($50 billion over five years) [26]. Because the Sheps closure list does not count REH conversions, a closure-only view undercounts hospitals leaving inpatient care: the lists used here include 61 REH conversions and 21 closures and conversions dated 2023 to 2026. At the top-5-percent cutoff only 2.4% of flagged hospital-years had an event, so the score should not be used for any adverse decision about a hospital, and a high rank is not a judgment about management. The Sheps authors give similar advice for the FDI, which they call a screen, not a diagnosis [7]. We did not test whether any intervention changes outcomes.

**Limitations.** There are only 67 test events, so intervals are wide and small differences between models are noise. The test origins were seen once under an earlier specification (Section 3.4). Matching the Sheps lists to certification numbers is imperfect, and hospitals that stop filing before closing are missed. Cost reports are self-reported and only partly audited, and a study of their administrative expense data found many mislabeled entries [27]; the CMS extract holds the latest version of each report, so some values were revised after the date we treat them as available; the design is leakage-controlled, not leakage-free. Relief funds are removed only when reported on line 24.50, which held an amount on 59% of all 2020 hospital reports in the CMS file. The rural universe uses 2020 commuting codes for all years. Our index proxies lack several published inputs and are re-estimated on our outcome, so the real indices may perform differently. The 2025 and 2026 reports are still arriving, which affects the most recent origins. A published risk score can also influence lenders, vendors and staff, and the model knows nothing about community need.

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

1. Cecil G. Sheps Center for Health Services Research. Rural Hospital Closures. 2026. Web page and data download (data file dated 11/06/2026); accessed 13 December 2026. https://www.shepscenter.unc.edu/programs-projects/rural-health/rural-hospital-closures/
2. US Government Accountability Office. Rural Hospital Closures: Number and Characteristics of Affected Hospitals and Contributing Factors. US Government Accountability Office; 2018. GAO-18-634. 29 August 2018. https://www.gao.gov/products/gao-18-634
3. US Government Accountability Office. Rural Hospital Closures: Affected Residents Had Reduced Access to Health Care Services. US Government Accountability Office; 2020. GAO-21-93. 22 December 2020. https://www.gao.gov/products/gao-21-93
4. Centers for Medicare & Medicaid Services. Rural Emergency Hospitals. MLN Fact Sheet MLN2259384. 2025. December 2025. https://www.cms.gov/files/document/mln2259384-rural-emergency-hospitals.pdf
5. Rural Health Information Hub. Rural Emergency Hospitals (topic guide). 2026. Retrieved 13 December 2026. https://www.ruralhealthinfo.org/topics/rural-emergency-hospitals
6. Cecil G. Sheps Center for Health Services Research. Rural Emergency Hospitals. 2026. Web page and data download (data file dated 9/16/2026); accessed 13 December 2026. https://www.shepscenter.unc.edu/programs-projects/rural-health/rural-emergency-hospitals/
7. Rural Health Information Hub. Rural Hospital Financial Performance: Tools for Data-Driven Decision Making (webinar slides). 2026. 21 July 2026. https://www.ruralhealthinfo.org/assets/6542-31361/hospital-financial-performance-07212026.pdf
8. Holmes GM, Kaufman BG, Pink GH. Predicting Financial Distress and Closure in Rural Hospitals. *The Journal of Rural Health*. 2017;33(3):239-249. doi:10.1111/jrh.12187
9. Malone T, Pink G, Thompson K, Holmes G. Using the Updated Financial Distress Index to Describe Relative Risk of Hospital Financial Distress. North Carolina Rural Health Research Program, Cecil G. Sheps Center for Health Services Research, UNC Chapel Hill; 2024. April 2024 brief. https://www.shepscenter.unc.edu/download/27219
10. Malone TL, Pink GH, Holmes GM. An updated model of rural hospital financial distress. *The Journal of Rural Health*. 2025;41(2):e12882. doi:10.1111/jrh.12882
11. The Chartis Center for Rural Health. State of the State 2026: Tracking rural health safety net stability for over a decade. 2026. Slide deck, February 2026. https://info.chartis.com/hubfs/CCRH/Policy%20Institute%202026/Chartis_Rural%20Safety%20Net_2026%20Policy%20Institute%20Slides%2002.09.26%20FNL.pdf
12. Kaufman BG, Thomas SR, Randolph RK, Perry JR, Thompson KW, Holmes GM, et al. The Rising Rate of Rural Hospital Closures. *The Journal of Rural Health*. 2016;32(1):35-43. doi:10.1111/jrh.12128
13. Karim SA, Thompson KW, Pink GH, Holmes GM. Fixed-to-total cost ratio is predictive of rural hospital financial distress and closures. *The Journal of Rural Health*. 2026;42(1):e70123. doi:10.1111/jrh.70123
14. Al-Amin M, Li KJ, Rosko M, Guerrazzi-Young C. Rural hospitals closures and conversions: the role of organizational characteristics and market forces. *Journal of Health Organization and Management*. 2026. doi:10.1108/jhom-07-2025-0429
15. Volkov E, Ghosh K, Sheingold S, Bai G. Determinants of Rural Hospital Closures or Conversions in the United States. Office of the Assistant Secretary for Planning and Evaluation, US Department of Health and Human Services; 2026. ASPE Issue Brief, 15 June 2026. https://aspe.hhs.gov/reports/rural-hospitals-report
16. Balakrishnan K, Li Z, Hinkle HE, Weidenbacher-Hoper VL, Reynolds C, Keesee AO. Predictors of rural hospital closures in the United States: a systematic review and call for AI-driven early warning systems. *BMC Health Services Research*. 2026;26(1):86. doi:10.1186/s12913-025-13847-7
17. Beauvais B, Ramamonjiarivelo Z, Kruse CS, Fulton L, Shanmugam R, Sharma A, et al. The predictive factors of US hospital bankruptcy - a multi-model comparison. *Health Care Management Science*. 2026;29(1):8. doi:10.1007/s10729-025-09750-6
18. Bernardi J, Ursino P, Gormley K, Rye C, Boyas M, Steckley S. The integrated vulnerability measure, a novel financial distress index for US hospitals. *Health Affairs Scholar*. 2026;4(9):qxag135. doi:10.1093/haschl/qxag135
19. The Chartis Center for Rural Health. 2026 Rural Health State of the State: methodology of the Chartis vulnerability index. 2026. Web page, retrieved 13 December 2026. https://www.chartis.com/insights/2026-rural-health-state-state
20. Centers for Medicare & Medicaid Services. Cost Reports: Hospital 2552-2010 form (HCRIS hospital files HOSP10FY2010 to HOSP10FY2025). 2026. Retrieved 13 December 2026. https://www.cms.gov/data-research/statistics-trends-and-reports/cost-reports/hospital-2552-2010-form
21. Centers for Medicare & Medicaid Services. Provider of Services File, hospital and other (Q3 2026 and December 2016 files). 2026. Retrieved 13 December 2026. https://data.cms.gov/provider-characteristics/hospitals-and-other-facilities/provider-of-services-file-hospital-non-hospital-facilities
22. US Department of Agriculture Economic Research Service. Rural-Urban Commuting Area Codes, 2020 ZIP code file. 2020. Retrieved 13 December 2026. https://www.ers.usda.gov/data-products/rural-urban-commuting-area-codes
23. US Census Bureau. Small Area Health Insurance Estimates (SAHIE), county files 2010 to 2024. 2026. Retrieved 13 December 2026. https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/
24. US Census Bureau. County population totals (co-est2019-alldata and co-est2024-alldata). 2026. Retrieved 13 December 2026. https://www2.census.gov/programs-surveys/popest/datasets/
25. KFF. Status of State Action on the Medicaid Expansion Decision (State Health Facts). 2026. Retrieved 13 December 2026. https://www.kff.org/affordable-care-act/state-indicator/state-activity-around-expanding-medicaid-under-the-affordable-care-act/
26. Centers for Medicare & Medicaid Services. CMS announces $50 billion in awards to strengthen rural health in all 50 states. 2025. Press release, 29 December 2025. https://www.cms.gov/newsroom/press-releases/cms-announces-50-billion-awards-strengthen-rural-health-all-50-states
27. Sahni NR, Istvan B, Bello Thornhill H, Joynt-Maddox KE, Cutler D, Emanuel EJ. Availability of consistent, reliable, and actionable public data on US hospital administrative expenses. *Health Affairs Scholar*. 2025;3(5):qxaf069. doi:10.1093/haschl/qxaf069

## Supplementary Appendix

### S1. Panel and events by origin

| Origin | Hospital-years | Events in t+1 or t+2 | Events in t+1 | CAH share |
|--------|-------------:|-------------------:|------------:|--------:|
| 2011 | 2,240 | 12 | 2 | 56% |
| 2012 | 2,353 | 18 | 8 | 56% |
| 2013 | 2,341 | 21 | 9 | 56% |
| 2014 | 2,335 | 17 | 10 | 56% |
| 2015 | 2,306 | 11 | 5 | 57% |
| 2016 | 2,309 | 16 | 6 | 57% |
| 2017 | 2,292 | 21 | 8 | 58% |
| 2018 | 2,275 | 20 | 8 | 59% |
| 2019 | 2,249 | 9 | 8 | 59% |
| 2020 | 2,252 | 6 | 1 | 59% |
| 2021 | 2,259 | 12 | 5 | 59% |
| 2022 | 2,258 | 9 | 5 | 60% |
| 2023 | 2,223 | 7 | 3 | 60% |
| 2024 | 2,198 | 4 | 3 | 61% |

![Figure S1. Rural hospital closures, conversions and REH conversions per year, from the Sheps Center lists.](figures/fig1_events_by_year.png)

### S2. Variable definitions

Worksheet G (balance sheet), column 1: cash line 1, temporary investments line 2, total current assets line 11, total fixed assets line 30, total assets line 36, current liabilities line 45, long-term liabilities line 50, total liabilities line 51, fund balance line 59. Worksheet G-3: total patient revenue line 1, contractual allowances line 2, net patient revenue line 3, operating expenses line 4, net income from service to patients line 5, COVID-19 relief funds line 24.50, total other income line 25, net income line 29. Worksheet G-2 line 28: inpatient, outpatient and total patient revenue. Worksheet S-3 Part I line 14: beds, bed days, Medicare, Medicaid and total days, discharges, FTEs. Patient-service margin = line 5 / line 3. Total margin excluding relief funds = (line 29 minus line 24.50) / (line 3 plus line 25 minus line 24.50). Days cash = (cash plus temporary investments) / (operating expense / 365), without removing depreciation. We inferred line meanings from the data layout, the consistency of totals and the CMS documentation. Missing values are imputed with the training median.

### S3. Specification search and test AUC of every candidate

Validation (development years only; used for the locked choice):

| Model | Feature set | Parameters | Validation AUC | Validation AP |
|--------|--------------:|---------------------:|-------------:|------------:|
| lr | financial | {'C': 0.03} | 0.819 | 0.048 |
| lr | financial | {'C': 0.1} | 0.826 | 0.040 |
| lr | financial | {'C': 0.3} | 0.833 | 0.038 |
| lr | financial | {'C': 1.0} | 0.834 | 0.037 |
| lr | financial+trend | {'C': 0.03} | 0.810 | 0.038 |
| lr | financial+trend | {'C': 0.1} | 0.823 | 0.037 |
| lr | financial+trend | {'C': 0.3} | 0.830 | 0.037 |
| lr | financial+trend | {'C': 1.0} | 0.835 | 0.036 |
| lr | full | {'C': 0.03} | 0.832 | 0.044 |
| lr | full | {'C': 0.1} | 0.847 | 0.042 |
| lr | full | {'C': 0.3} | 0.851 | 0.041 |
| lr | full | {'C': 1.0} | 0.855 | 0.039 |
| gb | financial | {'depth': 2, 'n': 100} | 0.774 | 0.042 |
| gb | financial | {'depth': 2, 'n': 250} | 0.771 | 0.030 |
| gb | financial | {'depth': 3, 'n': 100} | 0.767 | 0.033 |
| gb | financial | {'depth': 3, 'n': 250} | 0.745 | 0.024 |
| gb | financial+trend | {'depth': 2, 'n': 100} | 0.787 | 0.032 |
| gb | financial+trend | {'depth': 2, 'n': 250} | 0.776 | 0.030 |
| gb | financial+trend | {'depth': 3, 'n': 100} | 0.776 | 0.027 |
| gb | financial+trend | {'depth': 3, 'n': 250} | 0.761 | 0.024 |
| gb | full | {'depth': 2, 'n': 100} | 0.799 | 0.042 |
| gb | full | {'depth': 2, 'n': 250} | 0.801 | 0.037 |
| gb | full | {'depth': 3, 'n': 100} | 0.785 | 0.033 |
| gb | full | {'depth': 3, 'n': 250} | 0.790 | 0.030 |
| lr | fdi_proxy | {'C': 0.03} | 0.838 | 0.066 |
| lr | fdi_proxy | {'C': 0.1} | 0.847 | 0.069 |
| lr | fdi_proxy | {'C': 0.3} | 0.849 | 0.069 |
| lr | fdi_proxy | {'C': 1.0} | 0.849 | 0.070 |
| lr | chartis_proxy | {'C': 0.03} | 0.759 | 0.029 |
| lr | chartis_proxy | {'C': 0.1} | 0.775 | 0.032 |
| lr | chartis_proxy | {'C': 0.3} | 0.781 | 0.034 |
| lr | chartis_proxy | {'C': 1.0} | 0.784 | 0.035 |

Test AUC of every logit candidate, computed after locking for transparency only. The "compact" rows are the post hoc set described in Section 3.4 and were not candidates.

| Feature set | Parameters | Test AUC | Locked choice |
|-----------------------------------|----------:|-------:|------------:|
| financial | {'C': 0.03} | 0.817 |  |
| financial | {'C': 0.1} | 0.809 |  |
| financial | {'C': 0.3} | 0.804 |  |
| financial | {'C': 1.0} | 0.803 |  |
| financial+trend | {'C': 0.03} | 0.815 |  |
| financial+trend | {'C': 0.1} | 0.807 |  |
| financial+trend | {'C': 0.3} | 0.801 |  |
| financial+trend | {'C': 1.0} | 0.799 |  |
| full | {'C': 0.03} | 0.823 |  |
| full | {'C': 0.1} | 0.819 |  |
| full | {'C': 0.3} | 0.815 |  |
| full | {'C': 1.0} | 0.812 | yes |
| compact (post hoc, not a candidate) | {'C': 0.03} | 0.844 |  |
| compact (post hoc, not a candidate) | {'C': 0.1} | 0.844 |  |
| compact (post hoc, not a candidate) | {'C': 0.3} | 0.843 |  |
| compact (post hoc, not a candidate) | {'C': 1.0} | 0.842 |  |

### S4. Top-k capture

| Model | Flagged share | Hospital-years flagged | Events inside | Precision | Recall | Lift |
|------------------|------------:|---------------------:|------------:|--------:|-------:|-------:|
| Total margin alone | 2% | 314 | 6 | 1.9% | 9% | 4.5 |
| Total margin alone | 5% | 786 | 17 | 2.2% | 25% | 5.1 |
| Total margin alone | 10% | 1,572 | 29 | 1.8% | 43% | 4.3 |
| Total margin alone | 20% | 3,144 | 39 | 1.2% | 58% | 2.9 |
| FDI-variable proxy | 2% | 314 | 8 | 2.5% | 12% | 6.0 |
| FDI-variable proxy | 5% | 786 | 16 | 2.0% | 24% | 4.8 |
| FDI-variable proxy | 10% | 1,572 | 30 | 1.9% | 45% | 4.5 |
| FDI-variable proxy | 20% | 3,144 | 42 | 1.3% | 63% | 3.1 |
| Locked ensemble | 2% | 314 | 9 | 2.9% | 13% | 6.7 |
| Locked ensemble | 5% | 786 | 19 | 2.4% | 28% | 5.7 |
| Locked ensemble | 10% | 1,572 | 33 | 2.1% | 49% | 4.9 |
| Locked ensemble | 20% | 3,144 | 45 | 1.4% | 67% | 3.4 |

![Figure S2. Share of events inside the flagged group.](figures/fig3_recall_topk.png)

### S5. AUC by test origin

| Origin | Events | Total margin | FDI proxy | Chartis proxy | Logit | Boosting | Ensemble |
|--------|-------:|-----------:|--------:|------------:|-------:|-------:|-------:|
| 2018 | 20 | 0.657 | 0.837 | 0.749 | 0.808 | 0.782 | 0.816 |
| 2019 | 9 | 0.800 | 0.877 | 0.737 | 0.846 | 0.825 | 0.848 |
| 2020 | 6 | 0.742 | 0.867 | 0.849 | 0.913 | 0.828 | 0.898 |
| 2021 | 12 | 0.652 | 0.798 | 0.762 | 0.775 | 0.787 | 0.788 |
| 2022 | 9 | 0.753 | 0.836 | 0.752 | 0.801 | 0.739 | 0.804 |
| 2023 | 7 | 0.790 | 0.828 | 0.727 | 0.785 | 0.903 | 0.894 |
| 2024 | 4 | 0.845 | 0.766 | 0.503 | 0.828 | 0.882 | 0.878 |

![Figure S3. AUC by test origin.](figures/fig5_auc_by_year.png)

### S6. Subgroups and alternative outcomes (no refitting)

| Subset | Rows | Events | Total margin | FDI proxy | Logit | Boosting | Ensemble |
|---------------------------------|-------:|-------:|-----------:|--------:|-------:|-------:|-------:|
| All test years | 15,714 | 67 | 0.715 | 0.835 | 0.812 | 0.804 | 0.831 |
| CAH only | 9,373 | 27 | 0.745 | 0.836 | 0.813 | 0.808 | 0.831 |
| Non-CAH only | 6,341 | 40 | 0.688 | 0.816 | 0.791 | 0.796 | 0.818 |
| Expansion state | 10,003 | 35 | 0.734 | 0.844 | 0.798 | 0.818 | 0.828 |
| Non-expansion state | 5,711 | 32 | 0.689 | 0.821 | 0.825 | 0.775 | 0.824 |
| Complete closures only | 15,714 | 35 | 0.704 | 0.837 | 0.820 | 0.829 | 0.854 |
| Next-year event only | 15,714 | 33 | 0.711 | 0.839 | 0.835 | 0.800 | 0.840 |
| Second-year event only | 15,681 | 34 | 0.719 | 0.830 | 0.790 | 0.807 | 0.822 |
| Excluding origins 2020-2022 | 8,945 | 40 | 0.737 | 0.846 | 0.816 | 0.829 | 0.848 |
| REH conversion, origins 2021-2024 | 8,907 | 76 | 0.770 | 0.913 | 0.879 | 0.860 | 0.894 |
| Closure or REH, origins 2021-2024 | 8,907 | 106 | 0.761 | 0.886 | 0.852 | 0.857 | 0.877 |
| Closure only, origins 2021-2024 | 8,938 | 32 | 0.728 | 0.816 | 0.782 | 0.817 | 0.825 |
| Origins 2018-2021 | 9,035 | 47 | 0.686 | 0.836 | 0.819 | 0.785 | 0.820 |
| Origins 2022-2024 | 6,679 | 20 | 0.791 | 0.821 | 0.797 | 0.831 | 0.849 |

Excluding the pandemic origins 2020 to 2022 the logit AUC was 0.816 (total margin alone 0.737). For origin 2021, 15% of hospital-years had a negative total margin with relief funds included and 30% with them excluded.

### S7. Calibration by decile

| Risk decile (0 = lowest) | Hospital-years | Mean predicted | Observed rate |
|------------------------|-------------:|-------------:|------------:|
| 0 | 1572 | 0.12% | 0.00% |
| 1 | 1571 | 0.14% | 0.06% |
| 2 | 1571 | 0.16% | 0.00% |
| 3 | 1572 | 0.18% | 0.13% |
| 4 | 1571 | 0.21% | 0.00% |
| 5 | 1571 | 0.26% | 0.19% |
| 6 | 1572 | 0.32% | 0.51% |
| 7 | 1571 | 0.44% | 0.57% |
| 8 | 1571 | 0.73% | 0.76% |
| 9 | 1572 | 3.67% | 2.04% |

![Figure S4. Calibration by decile.](figures/fig4_calibration.png)

### S8. Persistent financial distress as an alternative outcome

Total margin excluding relief funds below zero in both of the next two fiscal years occurred in 24.7% of 10,589 test hospital-years (origins 2018 to 2022, models refitted with a three-year lag).

| Model | AUC (95% CI) | Avg. precision |
|----------------------------|---------------------:|-------------:|
| Total margin alone | 0.757 (0.745 to 0.771) | 0.485 |
| Patient-service margin alone | 0.719 (0.705 to 0.733) | 0.389 |
| Days cash alone | 0.561 (0.542 to 0.579) | 0.283 |
| FDI-variable proxy | 0.787 (0.774 to 0.801) | 0.535 |
| Locked logit | 0.775 (0.762 to 0.789) | 0.518 |
| Locked boosting | 0.790 (0.778 to 0.804) | 0.543 |

### S9. Drivers and profile figures

![Figure S5. SHAP summary for the boosting model.](figures/fig6_shap_summary.png)

![Figure S6. Largest logit coefficients.](figures/fig7_logit_coefficients.png)

![Figure S7. Financial profile by later closure or conversion.](figures/fig8_profile.png)

![Figure S8. Time from report availability to event.](figures/fig9_lead_time.png)

### S10. Matching of closure and REH lists to certification numbers

Of 139 matched closure entries since 2010 whose certification number has a Provider of Services termination date, 134 (96%) terminated within 18 months of the Sheps event date. 136 of 147 entries from 2012 on were matched and 111 produced a usable positive hospital-year. The full audit, with method (automatic, manual, excluded) for every entry, is in `tables/match_audit.csv`.
