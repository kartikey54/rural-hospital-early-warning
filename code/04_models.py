"""Out-of-time evaluation: baselines, existing-index proxies, logistic regression, gradient boosting; SHAP; sensitivity."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from config import CLEAN, TAB, LAST_ORIGIN, TEST_FIRST, SEED
from modeling import *

warnings.filterwarnings("ignore")
R = {}  # key numbers for the paper
P = prep(pd.read_parquet(CLEAN / "panel.parquet"))
P = P[P.origin <= LAST_ORIGIN].reset_index(drop=True)
T = P[P.origin >= TEST_FIRST].copy()

# ---- 1. data summary
R["panel_rows"] = int(len(P)); R["panel_hospitals"] = int(P.PRVDR_NUM.nunique())
R["test_rows"] = int(len(T)); R["test_hospitals"] = int(T.PRVDR_NUM.nunique())
R["test_events"] = int(T.y12.sum()); R["test_rate"] = float(T.y12.mean())
R["train_events_all"] = int(P[P.origin < TEST_FIRST].y12.sum())
by = P.groupby("origin").agg(rows=("y12", "size"), hospitals=("PRVDR_NUM", "nunique"), events_12=("y12", "sum"), events_1=("y1", "sum"),
                             cah_share=("is_cah", "mean")).reset_index()
by.to_csv(TAB / "t1_panel_by_origin.csv", index=False)
lead = P.loc[P.y12 == 1, "lead_days"]
R["lead_days_median"] = float(lead.median()); R["lead_days_q25"] = float(lead.quantile(.25)); R["lead_days_q75"] = float(lead.quantile(.75))
R["events_cah_share"] = float(P.loc[P.y12 == 1, "is_cah"].mean()); R["all_cah_share"] = float(P.is_cah.mean())

# ---- 2. predictions (rolling origin)
S = T[["PRVDR_NUM", "origin", "y12", "y1", "y12_complete", "y12_reh", "y12_any", "is_cah", "expansion_state", "converted"]].copy()
for name, col in [("base_op_margin", "op_margin"), ("base_total_margin", "total_margin_exphe"), ("base_days_cash", "days_cash"),
                  ("base_equity", "equity_ratio")]:
    v = T[col]
    v = v.fillna(v.groupby(T.origin).transform("median"))
    S[name] = (-v).values
# The specification is read from tables/locked_spec.json, written by 04a_lock_spec.py from development years only.
# Nothing below tunes or selects anything on the test origins.
SPEC = json.load(open(TAB / "locked_spec.json"))
COLSETS = dict(FEATURES, fdi_proxy=FDI_PROXY, chartis_proxy=CHARTIS_PROXY, compact=COMPACT)
class _B:  # small holder mirroring the old tune() output
    def __init__(self, d): self.features = d["features"]; self._kw = d["params"]; self._cols = COLSETS[d["features"]]; self.val_auc = d["val_auc"]
best_lr, best_gb, best_fdi, best_ch = (_B(SPEC[k]) for k in ("lr", "gb", "fdi_proxy", "chartis_proxy"))
R["selected"] = {"lr": [best_lr.features, best_lr._kw], "gb": [best_gb.features, best_gb._kw],
                 "fdi_proxy": best_fdi._kw, "chartis_proxy": best_ch._kw,
                 "val_auc": {"lr": best_lr.val_auc, "gb": best_gb.val_auc, "fdi_proxy": best_fdi.val_auc, "chartis_proxy": best_ch.val_auc},
                 "spec_sha256": SPEC["sha256"], "development_events": SPEC["development_events"], "validation_events": SPEC["validation_events"]}
def add(name, cols, kind, kw, y="y12"):
    return rolling_predict(P, cols, kind, y=y, **kw).rename(columns={"p": name})
preds = {
    "fdi_proxy": add("fdi_proxy", FDI_PROXY, "lr", best_fdi._kw),
    "chartis_proxy": add("chartis_proxy", CHARTIS_PROXY, "lr", best_ch._kw),
    "lr_full": add("lr_full", best_lr._cols, "lr", best_lr._kw),
    "gb_full": add("gb_full", best_gb._cols, "gb", best_gb._kw),
}
for k, v in preds.items():
    S = S.merge(v, on=["PRVDR_NUM", "origin"], how="left")
S["ensemble"] = (S.lr_full + S.gb_full) / 2
S.to_parquet(CLEAN / "test_predictions.parquet", index=False)

MODELS = [("base_op_margin", "Baseline: operating margin"), ("base_total_margin", "Baseline: total margin (ex relief funds)"),
          ("base_days_cash", "Baseline: days cash on hand"), ("base_equity", "Baseline: equity ratio"),
          ("fdi_proxy", "Proxy of Sheps FDI variables (logit)"), ("chartis_proxy", "Proxy of Chartis indicators (logit)"),
          ("lr_full", "Proposed: tuned logit"), ("gb_full", "Proposed: tuned boosting"),
          ("ensemble", "Proposed: ensemble (logit + boosting)")]

# ---- 3. headline table with cluster bootstrap CIs
Sb = S.reset_index(drop=True)
boot = cluster_boot_auc(Sb, [m for m, _ in MODELS], n=1000)
rows = []
for m, label in MODELS:
    y, s = Sb.y12.values, Sb[m].values
    lo, hi = np.percentile(boot[m], [2.5, 97.5])
    k50 = np.mean([precision_at(g.y12.values, g[m].values, 50) for _, g in Sb.groupby("origin")])
    tk = topk_table(Sb, m)
    rows.append({"model": label, "key": m, "auc": roc_auc_score(y, s), "auc_lo": lo, "auc_hi": hi, "avg_precision": average_precision_score(y, s),
                 "precision_top50_per_year": k50, "precision_top5pct": tk.loc[tk.top_fraction == .05, "precision"].item(),
                 "recall_top5pct": tk.loc[tk.top_fraction == .05, "recall"].item(), "recall_top10pct": tk.loc[tk.top_fraction == .10, "recall"].item(),
                 "recall_top20pct": tk.loc[tk.top_fraction == .20, "recall"].item(), "lift_top5pct": tk.loc[tk.top_fraction == .05, "lift"].item()})
H = pd.DataFrame(rows); H.to_csv(TAB / "t2_headline_performance.csv", index=False)
# paired differences against the best baseline and against the FDI proxy
best_base = H[H.key.str.startswith("base_")].sort_values("auc", ascending=False).key.iloc[0]
R["best_baseline"] = best_base
diff = {}
for m in ["lr_full", "gb_full", "ensemble"]:
    for ref in (best_base, "fdi_proxy", "chartis_proxy"):
        d = boot[m][:len(boot[ref])] - boot[ref][:len(boot[m])]
        diff[f"{m}_minus_{ref}"] = [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())]
R["auc_diffs"] = diff
pd.DataFrame(diff, index=["mean", "lo", "hi", "p_le_0"]).T.to_csv(TAB / "t3_auc_differences.csv")

# ---- 4. top-k tables, per year AUC, calibration
tk_all = []
for m, label in MODELS:
    t = topk_table(Sb, m); t.insert(0, "model", label); tk_all.append(t)
pd.concat(tk_all).to_csv(TAB / "t4_topk.csv", index=False)
py = []
for yr, g in Sb.groupby("origin"):
    r = {"origin": yr, "n": len(g), "events": int(g.y12.sum())}
    for m in ["base_total_margin", "base_op_margin", "base_days_cash", "fdi_proxy", "chartis_proxy", "lr_full", "gb_full", "ensemble"]:
        r[m] = roc_auc_score(g.y12, g[m]) if g.y12.sum() > 0 else np.nan
    py.append(r)
pd.DataFrame(py).to_csv(TAB / "t5_auc_by_year.csv", index=False)

cal = []
for m in ["lr_full", "gb_full", "ensemble"]:
    p = Sb[m].values; y = Sb.y12.values
    sl, ic = calib_slope(y, p)
    R[f"{m}_brier"] = float(brier_score_loss(y, p)); R[f"{m}_calib_slope"] = sl; R[f"{m}_calib_intercept"] = ic
    R[f"{m}_mean_pred"] = float(p.mean())
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    c = pd.DataFrame({"model": m, "decile": q, "pred": p, "obs": y}).groupby(["model", "decile"]).agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size")).reset_index()
    cal.append(c)
R["base_rate_brier"] = float(brier_score_loss(Sb.y12, np.full(len(Sb), Sb.y12.mean())))
pd.concat(cal).to_csv(TAB / "t6_calibration_deciles.csv", index=False)

py2 = Sb.groupby("origin").agg(events=("y12", "sum"), n=("y12", "size"), observed_rate=("y12", "mean"), mean_pred_logit=("lr_full", "mean"), mean_pred_ensemble=("ensemble", "mean")).reset_index()
py2.to_csv(TAB / "t6b_calibration_by_year.csv", index=False)

# ---- 5. subgroups and sensitivity (no refit)
sens = []
def auc_safe(df, m, y="y12"):
    df = df[df[y].notna()]
    return roc_auc_score(df[y], df[m]) if df[y].sum() > 0 and df[y].nunique() > 1 else np.nan
for lab, df, y in [("All test years", Sb, "y12"), ("CAH only", Sb[Sb.is_cah == 1], "y12"), ("Non-CAH only", Sb[Sb.is_cah == 0], "y12"),
                   ("Expansion state", Sb[Sb.expansion_state == 1], "y12"), ("Non-expansion state", Sb[Sb.expansion_state == 0], "y12"),
                   ("Complete closures only", Sb, "y12_complete"), ("Next-year event only (y1)", Sb, "y1"),
                   ("Event in second year only (rows with a year-1 event removed)", Sb[Sb.y1 == 0], "y12"),
                   ("Excluding origins 2020-2022", Sb[~Sb.origin.between(2020, 2022)], "y12"),
                   ("REH conversion only, origins 2021-2024 (no refit)", Sb[Sb.origin >= 2021], "y12_reh"),
                   ("Closure or REH conversion, origins 2021-2024 (no refit)", Sb[Sb.origin >= 2021], "y12_any"),
                   ("Closure only, origins 2021-2024", Sb[Sb.origin >= 2021], "y12"),
                   ("Origins 2018-2021", Sb[Sb.origin <= 2021], "y12"), ("Origins 2022-2024", Sb[Sb.origin >= 2022], "y12")]:
    r = {"subset": lab, "rows": int(df[y].notna().sum()), "events": int(df[y].sum())}
    for m in ["base_total_margin", "base_days_cash", "fdi_proxy", "chartis_proxy", "lr_full", "gb_full", "ensemble"]:
        r[m] = auc_safe(df, m, y)
    sens.append(r)
pd.DataFrame(sens).to_csv(TAB / "t7_subgroups.csv", index=False)

# ---- 5b. transparency only: test AUC of every candidate configuration and of the post-hoc "compact" logit.
# Computed after the locked run; not used for any choice. Shows how much the test result depends on the menu.
cand = []
for fs, cols in FEATURES.items():
    for kw in [{"C": c} for c in (0.03, 0.1, 0.3, 1.0)]:
        pr = rolling_predict(P, cols, "lr", **kw); d_ = T[["PRVDR_NUM", "origin", "y12"]].merge(pr, on=["PRVDR_NUM", "origin"])
        cand.append({"kind": "lr", "features": fs, "params": str(kw), "test_auc": roc_auc_score(d_.y12, d_.p), "locked": fs == best_lr.features and kw == best_lr._kw})
for kw in [{"C": c} for c in (0.03, 0.1, 0.3, 1.0)]:
    pr = rolling_predict(P, COMPACT, "lr", **kw); d_ = T[["PRVDR_NUM", "origin", "y12"]].merge(pr, on=["PRVDR_NUM", "origin"])
    cand.append({"kind": "lr", "features": "compact (post hoc, not a candidate)", "params": str(kw), "test_auc": roc_auc_score(d_.y12, d_.p), "locked": False})
cand = pd.DataFrame(cand); cand.to_csv(TAB / "t0b_test_auc_all_candidates.csv", index=False)
R["posthoc_compact_test_auc_C01"] = float(cand[(cand.features.str.startswith("compact")) & (cand.params == "{'C': 0.1}")].test_auc.iloc[0])
R["candidate_lr_test_auc_range"] = [float(cand[cand.features.isin(FEATURES)].test_auc.min()), float(cand[cand.features.isin(FEATURES)].test_auc.max())]

# ---- 6. naive random split (not valid for forecasting) to show inflation
rng = np.random.default_rng(SEED)
hosp = P.PRVDR_NUM.unique(); rng.shuffle(hosp)
te_h = set(hosp[: len(hosp) // 4])
trn, tst = P[~P.PRVDR_NUM.isin(te_h)], P[P.PRVDR_NUM.isin(te_h)]
m = model_lr(**best_lr._kw).fit(make_matrix(trn, best_lr._cols), trn.y12)
R["random_split_auc_lr_full"] = float(roc_auc_score(tst.y12, m.predict_proba(make_matrix(tst, best_lr._cols))[:, 1]))
rp = np.random.default_rng(SEED).permutation(len(P)); cut = int(.75 * len(P))
trn, tst = P.iloc[rp[:cut]], P.iloc[rp[cut:]]
m = model_lr(**best_lr._kw).fit(make_matrix(trn, best_lr._cols), trn.y12)
R["random_rows_split_auc_lr_full"] = float(roc_auc_score(tst.y12, m.predict_proba(make_matrix(tst, best_lr._cols))[:, 1]))

# ---- 7. secondary outcome: persistent distress (total margin excluding relief funds negative in each of the next two fiscal years)
D = P[P.distress2.notna() & (P.origin <= LAST_ORIGIN - 2)].copy()
DT = D[D.origin >= TEST_FIRST].copy()
sd = DT[["PRVDR_NUM", "origin", "distress2"]].copy()
for name, col in [("base_op_margin", "op_margin"), ("base_total_margin", "total_margin_exphe"), ("base_days_cash", "days_cash")]:
    v = DT[col]; sd[name] = (-v.fillna(v.groupby(DT.origin).transform("median"))).values
for nm, cols, kind, kw in [("fdi_proxy", FDI_PROXY, "lr", best_fdi._kw), ("lr_full", best_lr._cols, "lr", best_lr._kw), ("gb_full", best_gb._cols, "gb", best_gb._kw)]:
    pr = rolling_predict(D, cols, kind, y="distress2", first=TEST_FIRST, last=LAST_ORIGIN - 2, lag=3, **kw).rename(columns={"p": nm})
    sd = sd.merge(pr, on=["PRVDR_NUM", "origin"], how="left")
sd = sd.reset_index(drop=True)
bd = cluster_boot_auc(sd, ["base_op_margin", "base_total_margin", "base_days_cash", "fdi_proxy", "lr_full", "gb_full"], y="distress2", n=500)
rows = []
for m in bd:
    lo, hi = np.percentile(bd[m], [2.5, 97.5])
    rows.append({"model": m, "auc": roc_auc_score(sd.distress2, sd[m]), "auc_lo": lo, "auc_hi": hi, "avg_precision": average_precision_score(sd.distress2, sd[m])})
pd.DataFrame(rows).to_csv(TAB / "t8_secondary_distress.csv", index=False)
R["distress2_rate_test"] = float(sd.distress2.mean()); R["distress2_rows_test"] = int(len(sd))

# ---- 8. logistic coefficients and SHAP (fit on origins <= 2022, whose label windows are complete)
import shap
tr = P[P.origin <= LAST_ORIGIN - 2]
cols = best_lr._cols
lr = model_lr(**best_lr._kw).fit(make_matrix(tr, cols), tr.y12)
coef = pd.DataFrame({"feature": cols, "std_coef": lr[-1].coef_[0]})
coef["odds_ratio_per_sd"] = np.exp(coef.std_coef)
coef.sort_values("std_coef", key=abs, ascending=False).to_csv(TAB / "t9_logit_coefficients.csv", index=False)
cols = best_gb._cols
gb = model_gb(**best_gb._kw).fit(make_matrix(tr, cols), tr.y12)
Xte = make_matrix(P[P.origin >= TEST_FIRST], cols)
Xi = pd.DataFrame(gb[0].transform(Xte), columns=cols)
sv = shap.TreeExplainer(gb[-1]).shap_values(Xi)
shp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
shp.to_csv(TAB / "t10_shap_importance.csv", index=False)
np.save(CLEAN / "shap_values.npy", sv); Xi.to_parquet(CLEAN / "shap_X.parquet")
R["top_shap"] = shp.head(8).feature.tolist()

# ---- 9. descriptive: financial profile of hospitals one year before a closure vs all others
prof = P[P.origin >= 2012]
cols_d = ["op_margin", "total_margin_exphe", "days_cash", "equity_ratio", "current_ratio", "occupancy", "medicare_day_share", "plant_age", "log_npr", "beds"]
d = pd.DataFrame({"closing_within_2y_median": prof[prof.y12 == 1][cols_d].median(), "all_other_median": prof[prof.y12 == 0][cols_d].median(),
                  "closing_n": prof[prof.y12 == 1][cols_d].count(), "other_n": prof[prof.y12 == 0][cols_d].count()})
d.to_csv(TAB / "t11_profile_closing_vs_other.csv")
R["share_cah_beds_median_closing"] = float(prof[prof.y12 == 1].beds.median())
# event leak check: all positives had their report available before the event
chk = P[P.y12 == 1]
R["leak_check_positives_with_report_after_event"] = int((chk.avail >= chk.event_date).sum())

json.dump(R, open(TAB / "results.json", "w"), indent=1, default=float)
print(H[["model", "auc", "auc_lo", "auc_hi", "avg_precision", "precision_top5pct", "recall_top10pct"]].round(3).to_string())
print(json.dumps({k: v for k, v in R.items() if k != "auc_diffs"}, indent=1, default=float)[:3000])
