"""Independent recomputation of three headline numbers, written separately from the pipeline.

Run from the project root after code/run_all.py:  .venv/bin/python -I independent_check/independent_recompute.py

1. Test-window event count and base rate: rebuilt from the raw HCRIS report extract and the matched Sheps list,
   with my own report selection, availability dates and labelling (no panel.parquet labels used).
2. AUC of the single-metric baseline "total margin excluding relief funds", from the raw worksheet G-3 cells.
3. Test AUC of the locked logit: my own rolling-origin loop (numpy/sklearn primitives) on panel features,
   using the feature list and penalty from tables/locked_spec.json.
Compares each with tables/results.json and tables/t2_headline_performance.csv and exits non-zero on mismatch.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
TAB, CLEAN = ROOT / "tables", ROOT / "data" / "clean"
R = json.load(open(TAB / "results.json")); H = pd.read_csv(TAB / "t2_headline_performance.csv").set_index("key")
SPEC = json.load(open(TAB / "locked_spec.json"))
out = {}

# ---------------- 1. labels from raw data
raw = pd.read_parquet(CLEAN / "hcris_reports_raw.parquet",
                      columns=["PRVDR_NUM", "FY_BGN_DT", "FY_END_DT", "FI_RCPT_DT", "PROC_DT", "RPT_STUS_CD",
                               "G3_L3", "G3_L25", "G3_L29", "G3_L24.5"])
for c in ["FY_BGN_DT", "FY_END_DT", "FI_RCPT_DT", "PROC_DT"]:
    raw[c] = pd.to_datetime(raw[c], errors="coerce")
raw["len"] = (raw.FY_END_DT - raw.FY_BGN_DT).dt.days + 1
raw = raw[raw.len.between(300, 400)].copy()
raw["origin"] = raw.FY_END_DT.dt.year
raw["st"] = pd.to_numeric(raw.RPT_STUS_CD)
raw = raw.sort_values(["PRVDR_NUM", "origin", "len", "st"]).groupby(["PRVDR_NUM", "origin"]).tail(1)
raw["avail"] = raw.FI_RCPT_DT.fillna(raw.PROC_DT).fillna(raw.FY_END_DT + pd.Timedelta(days=150))
raw["avail"] = raw[["avail", "FY_END_DT"]].max(axis=1)

panel = pd.read_parquet(CLEAN / "panel.parquet")
universe = set(panel.PRVDR_NUM)                      # rural acute universe (definition reused, labels are not)
raw = raw[raw.PRVDR_NUM.isin(universe)]

sh = pd.read_csv(CLEAN / "sheps_matched.csv", dtype={"ccn": str}, parse_dates=["event_date"])
sh = sh.dropna(subset=["ccn"]).sort_values("event_date").groupby("ccn").head(1).set_index("ccn").event_date
rh = pd.read_csv(CLEAN / "reh_matched.csv", dtype={"ccn": str}, parse_dates=["event_date"])
rh = rh.dropna(subset=["ccn"]).sort_values("event_date").groupby("ccn").head(1).set_index("ccn").event_date
raw["ev"] = raw.PRVDR_NUM.map(sh); raw["reh"] = raw.PRVDR_NUM.map(rh)
keep = ~(raw.ev.notna() & ((raw.FY_END_DT >= raw.ev) | (raw.avail >= raw.ev)))
keep &= ~(raw.reh.notna() & (raw.FY_END_DT >= raw.reh))
raw = raw[keep & raw.origin.between(2011, 2024)].copy()
raw["y"] = (raw.ev.dt.year - raw.origin).between(1, 2).astype(int)
test = raw[raw.origin >= 2018]
out["test_events"] = (int(test.y.sum()), R["test_events"])
out["test_rows"] = (len(test), R["test_rows"])

# ---------------- 2. total margin excluding relief funds, from raw cells
phe = test["G3_L24.5"].fillna(0)
den = test.G3_L3 + test.G3_L25 - phe
tm = (test.G3_L29 - phe) / den.where(den.abs() > 0)
tm = tm.fillna(tm.groupby(test.origin).transform("median"))
out["auc_total_margin"] = (round(roc_auc_score(test.y, -tm), 3), round(H.loc["base_total_margin", "auc"], 3))

# ---------------- 3. locked logit, own rolling loop
sys.path.insert(0, str(ROOT / "code"))
from modeling import FEATURES, FDI_PROXY, CHARTIS_PROXY, prep, LOG_COLS
cols = dict(FEATURES, fdi_proxy=FDI_PROXY, chartis_proxy=CHARTIS_PROXY)[SPEC["lr"]["features"]]
C = SPEC["lr"]["params"]["C"]
P = prep(panel[panel.origin <= 2024])
def X_of(df):
    X = df[cols].astype(float).copy()
    for c in cols:
        if c in LOG_COLS: X[c] = np.sign(X[c]) * np.log1p(X[c].abs())
    return X
scores, ys = [], []
for T in range(2018, 2025):
    tr, te = P[P.origin <= T - 2], P[P.origin == T]
    Xtr, Xte = X_of(tr), X_of(te)
    med = Xtr.median(); Xtr, Xte = Xtr.fillna(med), Xte.fillna(med)
    mu, sd = Xtr.mean(), Xtr.std(ddof=0).replace(0, 1)
    m = LogisticRegression(C=C, max_iter=5000).fit((Xtr - mu) / sd, tr.y12)
    scores.append(m.predict_proba((Xte - mu) / sd)[:, 1]); ys.append(te.y12.values)
out["auc_locked_logit"] = (round(roc_auc_score(np.concatenate(ys), np.concatenate(scores)), 3), round(H.loc["lr_full", "auc"], 3))

ok = True
for k, (mine, pipe) in out.items():
    flag = "MATCH" if mine == pipe else "DIFFERS"
    ok &= mine == pipe
    print(f"{k:22s} independent={mine}  pipeline={pipe}  {flag}")
json.dump({k: {"independent": a, "pipeline": b} for k, (a, b) in out.items()}, open(ROOT / "independent_check" / "independent_recompute.json", "w"), indent=1)
sys.exit(0 if ok else 1)
