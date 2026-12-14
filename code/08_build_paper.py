"""Fill paper_src/paper_template.md with numbers from tables/*.csv and results.json; write paper.md, refs.bib, paper.tex, FINDINGS numbers."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent / "paper_src"))
from refs import REFS
from config import ROOT, TAB, WATCH

R = json.load(open(TAB / "results.json")); DS = json.load(open(TAB / "data_stats.json")); WS = json.load(open(TAB / "watchlist_summary.json"))
t1 = pd.read_csv(TAB / "t1_panel_by_origin.csv"); t2 = pd.read_csv(TAB / "t2_headline_performance.csv").set_index("key")
t3 = pd.read_csv(TAB / "t3_auc_differences.csv", index_col=0); t4 = pd.read_csv(TAB / "t4_topk.csv")
t5 = pd.read_csv(TAB / "t5_auc_by_year.csv"); t6 = pd.read_csv(TAB / "t6_calibration_deciles.csv"); t6b = pd.read_csv(TAB / "t6b_calibration_by_year.csv")
t7 = pd.read_csv(TAB / "t7_subgroups.csv").set_index("subset"); t8 = pd.read_csv(TAB / "t8_secondary_distress.csv").set_index("model")
t9 = pd.read_csv(TAB / "t9_logit_coefficients.csv").set_index("feature"); t10 = pd.read_csv(TAB / "t10_shap_importance.csv").set_index("feature")
t11 = pd.read_csv(TAB / "t11_profile_closing_vs_other.csv", index_col=0)
sel = pd.read_csv(TAB / "t0_validation_selection.csv")

f3 = lambda x: f"{x:.3f}"; f2 = lambda x: f"{x:.2f}"
pc = lambda x, d=1: f"{100 * x:.{d}f}%"
V = {}
for k in t2.index:
    r = t2.loc[k]
    V[f"auc_{k}"] = f3(r.auc); V[f"ci_{k}"] = f"{f3(r.auc_lo)} to {f3(r.auc_hi)}"; V[f"ap_{k}"] = f3(r.avg_precision)
    V[f"p5_{k}"] = pc(r.precision_top5pct); V[f"r5_{k}"] = pc(r.recall_top5pct, 0); V[f"r10_{k}"] = pc(r.recall_top10pct, 0)
    V[f"r20_{k}"] = pc(r.recall_top20pct, 0); V[f"lift5_{k}"] = f"{r.lift_top5pct:.1f}"; V[f"k50_{k}"] = pc(r.precision_top50_per_year)
def dd(name):
    r = t3.loc[name]; return f"{r['mean']:+.3f} (95% CI {r['lo']:+.3f} to {r['hi']:+.3f})"
for a, b in [("lr_full", "base_total_margin"), ("lr_full", "fdi_proxy"), ("lr_full", "chartis_proxy"), ("ensemble", "base_total_margin"),
             ("ensemble", "fdi_proxy"), ("ensemble", "chartis_proxy"), ("gb_full", "fdi_proxy")]:
    V[f"d_{a}_{b}"] = dd(f"{a}_minus_{b}")
_r = t3.loc["lr_full_minus_fdi_proxy"]; V["d_lr_full_fdi_proxy_short"] = f"{_r['mean']:+.3f}; 95% CI {_r['lo']:+.3f} to {_r['hi']:+.3f}"
V["base_rate"] = pc(R["test_rate"], 2); V["test_rows"] = f"{R['test_rows']:,}"; V["test_hospitals"] = f"{R['test_hospitals']:,}"; V["test_events"] = str(R["test_events"])
V["train_events"] = str(R["train_events_all"])
V["lead_med"] = f"{R['lead_days_median']:.0f}"; V["lead_med_m"] = f"{R['lead_days_median'] / 30.4:.0f}"; V["lead_q25_m"] = f"{R['lead_days_q25'] / 30.4:.0f}"; V["lead_q75_m"] = f"{R['lead_days_q75'] / 30.4:.0f}"
V["cah_events"] = pc(R["events_cah_share"], 0); V["cah_all"] = pc(R["all_cah_share"], 0)
V["cal_pred"] = pc(R["ensemble_mean_pred"], 2); V["cal_slope_ens"] = f2(R["ensemble_calib_slope"]); V["cal_slope_lr"] = f2(R["lr_full_calib_slope"])
V["brier_ens"] = f"{R['ensemble_brier']:.5f}"; V["brier_base"] = f"{R['base_rate_brier']:.5f}"
d9 = t6[t6.model == "ensemble"].set_index("decile"); V["top_dec_pred"] = pc(d9.loc[9, "pred"], 1); V["top_dec_obs"] = pc(d9.loc[9, "obs"], 1)
V["dec8_pred"] = pc(d9.loc[8, "pred"], 1); V["dec8_obs"] = pc(d9.loc[8, "obs"], 1); V["low5_events"] = str(int(round(d9.loc[0:4, "obs"].mul(d9.loc[0:4, "n"]).sum())))
V["yr24_pred"] = pc(t6b.set_index("origin").loc[2024, "mean_pred_ensemble"], 2); V["yr24_obs"] = pc(t6b.set_index("origin").loc[2024, "observed_rate"], 2)
V["yr18_pred"] = pc(t6b.set_index("origin").loc[2018, "mean_pred_ensemble"], 2); V["yr18_obs"] = pc(t6b.set_index("origin").loc[2018, "observed_rate"], 2)
V["rand_auc"] = f3(R["random_split_auc_lr_full"]); V["rand_rows_auc"] = f3(R["random_rows_split_auc_lr_full"])
sg = lambda lab, col: f3(t7.loc[lab, col])
V["reh_events"] = str(int(t7.loc["REH conversion only, origins 2021-2024 (no refit)", "events"])); V["reh_auc_ens"] = sg("REH conversion only, origins 2021-2024 (no refit)", "ensemble")
V["reh_auc_fdi"] = sg("REH conversion only, origins 2021-2024 (no refit)", "fdi_proxy")
V["reh_auc_tm"] = sg("REH conversion only, origins 2021-2024 (no refit)", "base_total_margin"); V["reh_auc_dc"] = sg("REH conversion only, origins 2021-2024 (no refit)", "base_days_cash")
V["any_events"] = str(int(t7.loc["Closure or REH conversion, origins 2021-2024 (no refit)", "events"])); V["any_auc_ens"] = sg("Closure or REH conversion, origins 2021-2024 (no refit)", "ensemble")
V["clo2124_events"] = str(int(t7.loc["Closure only, origins 2021-2024", "events"])); V["clo2124_auc_ens"] = sg("Closure only, origins 2021-2024", "ensemble")
V["y2_auc_lr"] = sg("Event in second year only (rows with a year-1 event removed)", "lr_full"); V["y2_events"] = str(int(t7.loc["Event in second year only (rows with a year-1 event removed)", "events"]))
V["y1_auc_lr"] = sg("Next-year event only (y1)", "lr_full"); V["y1_events"] = str(int(t7.loc["Next-year event only (y1)", "events"]))
V["cah_auc_lr"] = sg("CAH only", "lr_full"); V["noncah_auc_lr"] = sg("Non-CAH only", "lr_full"); V["cah_events_n"] = str(int(t7.loc["CAH only", "events"])); V["noncah_events_n"] = str(int(t7.loc["Non-CAH only", "events"]))
V["exp_auc_lr"] = sg("Expansion state", "lr_full"); V["nonexp_auc_lr"] = sg("Non-expansion state", "lr_full")
V["nocovid_auc_lr"] = sg("Excluding origins 2020-2022", "lr_full"); V["nocovid_auc_tm"] = sg("Excluding origins 2020-2022", "base_total_margin")
V["complete_auc_lr"] = sg("Complete closures only", "lr_full"); V["complete_events"] = str(int(t7.loc["Complete closures only", "events"]))
V["dist_rate"] = pc(R["distress2_rate_test"], 1); V["dist_rows"] = f"{R['distress2_rows_test']:,}"
for k in ["base_total_margin", "base_op_margin", "base_days_cash", "fdi_proxy", "lr_full", "gb_full"]:
    V[f"dist_auc_{k}"] = f3(t8.loc[k, "auc"])
V["sel_lr"] = f"{R['selected']['lr'][0]} feature set, C = {R['selected']['lr'][1]['C']}"; V["sel_gb"] = f"{R['selected']['gb'][0]} feature set, depth {R['selected']['gb'][1]['depth']}, {R['selected']['gb'][1]['n']} trees"
V["spec_sha"] = R["selected"]["spec_sha256"][:12]; V["dev_events"] = str(R["selected"]["development_events"]); V["val_events"] = str(R["selected"]["validation_events"])
V["posthoc_auc"] = f3(R["posthoc_compact_test_auc_C01"]); V["cand_lo"] = f3(R["candidate_lr_test_auc_range"][0]); V["cand_hi"] = f3(R["candidate_lr_test_auc_range"][1])
V["fdi_C"] = str(R["selected"]["fdi_proxy"]["C"]); V["ch_C"] = str(R["selected"]["chartis_proxy"]["C"])
V["val_lr"] = f3(R["selected"]["val_auc"]["lr"]); V["val_gb"] = f3(R["selected"]["val_auc"]["gb"]); V["val_fdi"] = f3(R["selected"]["val_auc"]["fdi_proxy"]); V["val_ch"] = f3(R["selected"]["val_auc"]["chartis_proxy"])
for k, v in DS.items():
    V[f"ds_{k}"] = f"{v:,}" if isinstance(v, int) else str(v)
V["panel_rows_eval"] = f"{R['panel_rows']:,}"; V["panel_hosp_eval"] = f"{R['panel_hospitals']:,}"
for k in ["log_npr", "is_cah", "days_cash", "own_forprofit", "own_government", "op_charge_share", "total_margin_exphe", "total_margin_exphe_l1", "occupancy", "op_margin"]:
    V[f"or_{k}"] = f2(t9.loc[k, "odds_ratio_per_sd"]); V[f"coef_{k}"] = f2(t9.loc[k, "std_coef"])
for k in ["log_npr", "total_margin_exphe", "total_margin_exphe_l1", "is_cah", "days_cash", "own_forprofit", "occupancy"]:
    V[f"shap_{k}"] = f3(t10.loc[k, "mean_abs_shap"])
pr = t11
V["pr_tm_c"] = pc(pr.loc["total_margin_exphe", "closing_within_2y_median"]); V["pr_tm_o"] = pc(pr.loc["total_margin_exphe", "all_other_median"])
V["pr_dc_c"] = f"{pr.loc['days_cash', 'closing_within_2y_median']:.1f}"; V["pr_dc_o"] = f"{pr.loc['days_cash', 'all_other_median']:.1f}"
V["pr_eq_c"] = f2(pr.loc["equity_ratio", "closing_within_2y_median"]); V["pr_eq_o"] = f2(pr.loc["equity_ratio", "all_other_median"])
V["pr_cr_c"] = f2(pr.loc["current_ratio", "closing_within_2y_median"]); V["pr_cr_o"] = f2(pr.loc["current_ratio", "all_other_median"])
V["pr_oc_c"] = pc(pr.loc["occupancy", "closing_within_2y_median"], 0); V["pr_oc_o"] = pc(pr.loc["occupancy", "all_other_median"], 0)
V["pr_om_c"] = pc(pr.loc["op_margin", "closing_within_2y_median"]); V["pr_om_o"] = pc(pr.loc["op_margin", "all_other_median"])
V["pr_n"] = str(int(pr.loc["total_margin_exphe", "closing_n"]))
V["w_n"] = f"{WS['watchlist_n']:,}"; V["w_t1"] = str(WS["tier1_n"]); V["w_t1_cah"] = pc(WS["tier1_cah_share"], 0)
V["w_states"] = ", ".join(f"{k} ({v})" for k, v in list(WS["top_states_tier12"].items())[:6]); V["w_notscored"] = str(WS["not_scored_n"])
V["w_train_events"] = str(WS["train_events"]); V["w_train_rows"] = f"{WS['train_rows']:,}"
w = pd.read_csv(WATCH / "watchlist_current.csv", dtype={"ccn": str}); V["w_cah_all"] = pc(w.critical_access.mean(), 0)
V["w_top_risk"] = pc(w.risk_score.iloc[0], 1); V["w_median_risk"] = pc(w.risk_score.median(), 2)
V["w_new_hosp"] = str(int((w.reports_in_history <= 3).sum()))

# extra descriptive numbers computed here from the clean files
from config import CLEAN
_cl = pd.read_csv(CLEAN / "sheps_matched.csv", dtype={"ccn": str}, parse_dates=["event_date"]); _reh = pd.read_csv(CLEAN / "reh_matched.csv", parse_dates=["event_date"])
V["reh_n_2326"] = str(int((_reh.event_date.dt.year >= 2023).sum())); V["clo_n_2326"] = str(int((_cl.year >= 2023).sum()))
V["ens_auc_min"] = f2(t5.ensemble.min()); V["ens_auc_max"] = f2(t5.ensemble.max())
_P = pd.read_parquet(CLEAN / "panel.parquet"); _p21 = _P[_P.origin == 2021]
_raw = pd.read_parquet(CLEAN / "hcris_reports_raw.parquet", columns=["FY_END_DT", "G3_L24.5"]); _raw = _raw[pd.to_datetime(_raw.FY_END_DT).dt.year == 2020]
V["phe_share_2020"] = pc((_raw["G3_L24.5"].fillna(0) != 0).mean(), 0)
V["neg_incl_2021"] = pc((_p21.total_margin < 0).mean(), 0); V["neg_excl_2021"] = pc((_p21.total_margin_exphe < 0).mean(), 0)
from pos_utils import load_pos
_pos = load_pos().drop_duplicates("PRVDR_NUM")[["PRVDR_NUM", "term_dt"]]
_m = _cl[(_cl.year >= 2010) & _cl.ccn.notna()].merge(_pos, left_on="ccn", right_on="PRVDR_NUM", how="left")
_m = _m[_m.term_dt.notna()]
V["term_n"] = str(len(_m)); V["term_agree"] = str(int(((_m.term_dt - _m.event_date).abs().dt.days <= 548).sum()))
V["term_agree_pct"] = pc(((_m.term_dt - _m.event_date).abs().dt.days <= 548).mean(), 0)

# ---- tables
def md(df, align=None):
    cols = list(df.columns)
    # dash counts proportional to content width, so pandoc gives wide text columns more room in LaTeX
    wd = [max(8, min(40, max([len(str(c))] + [len(str(x)) for x in df[c].values]))) for c in cols]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["-" * wd[0]] + ["-" * (w - 1) + ":" for w in wd[1:]]) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(x) for x in r.values) + " |")
    return "\n".join(out)
T = {}
T["TABLE_PANEL"] = md(pd.DataFrame({"Origin": t1.origin, "Hospital-years": t1.rows.map(lambda x: f"{x:,}"), "Events in t+1 or t+2": t1.events_12, "Events in t+1": t1.events_1,
                                     "CAH share": t1.cah_share.map(lambda x: pc(x, 0))}))
order = [("base_op_margin", "Patient-service margin alone"), ("base_total_margin", "Total margin alone (excl. relief funds)"), ("base_days_cash", "Days cash on hand alone"),
         ("base_equity", "Equity ratio alone"), ("fdi_proxy", "FDI-variable proxy (logit)"), ("chartis_proxy", "Chartis-indicator proxy (logit)"),
         ("lr_full", "Locked logit"), ("gb_full", "Locked boosting"), ("ensemble", "Locked ensemble (logit + boosting)")]
T["TABLE_HEADLINE"] = md(pd.DataFrame([{"Model": lab, "AUC (95% CI)": f"{V['auc_' + k]} ({V['ci_' + k]})", "Avg. precision": V[f"ap_{k}"], "Precision, top 5%": V[f"p5_{k}"],
    "Recall, top 5%": V[f"r5_{k}"], "Recall, top 10%": V[f"r10_{k}"], "Recall, top 20%": V[f"r20_{k}"]} for k, lab in order]))
T["TABLE_DIFFS"] = md(pd.DataFrame([{"Comparison": c, "AUC difference (95% CI)": V[f"d_{a}_{b}"]} for c, a, b in [
    ("Logit minus total margin alone", "lr_full", "base_total_margin"), ("Logit minus FDI-variable proxy", "lr_full", "fdi_proxy"),
    ("Logit minus Chartis-indicator proxy", "lr_full", "chartis_proxy"), ("Ensemble minus total margin alone", "ensemble", "base_total_margin"),
    ("Ensemble minus FDI-variable proxy", "ensemble", "fdi_proxy"), ("Boosting minus FDI-variable proxy", "gb_full", "fdi_proxy")]]))
sub = t7.reset_index(); sub = sub[["subset", "rows", "events", "base_total_margin", "fdi_proxy", "lr_full", "gb_full", "ensemble"]]
_short = {"Event in second year only (rows with a year-1 event removed)": "Second-year event only", "Next-year event only (y1)": "Next-year event only",
          "REH conversion only, origins 2021-2024 (no refit)": "REH conversion, origins 2021-2024", "Closure or REH conversion, origins 2021-2024 (no refit)": "Closure or REH, origins 2021-2024"}
T["TABLE_SUBGROUPS"] = md(pd.DataFrame({"Subset": sub.subset.replace(_short), "Rows": sub.rows.map(lambda x: f"{x:,}"), "Events": sub.events, "Total margin": sub.base_total_margin.map(f3),
    "FDI proxy": sub.fdi_proxy.map(f3), "Logit": sub.lr_full.map(f3), "Boosting": sub.gb_full.map(f3), "Ensemble": sub.ensemble.map(f3)}))
tk = t4[t4.model.isin(["Baseline: total margin (ex relief funds)", "Proxy of Sheps FDI variables (logit)", "Proposed: ensemble (logit + boosting)"])]
T["TABLE_TOPK"] = md(pd.DataFrame({"Model": tk.model.str.replace("Baseline: total margin (ex relief funds)", "Total margin alone").str.replace("Proxy of Sheps FDI variables (logit)", "FDI-variable proxy").str.replace("Proposed: ensemble (logit + boosting)", "Locked ensemble"),
    "Flagged share": tk.top_fraction.map(lambda x: pc(x, 0)), "Hospital-years flagged": tk.flagged.map(lambda x: f"{x:,}"), "Events inside": tk.closures_in_flagged,
    "Precision": tk.precision.map(lambda x: pc(x, 1)), "Recall": tk.recall.map(lambda x: pc(x, 0)), "Lift": tk.lift.map(lambda x: f"{x:.1f}")}))
e = t6[t6.model == "ensemble"]
T["TABLE_CAL"] = md(pd.DataFrame({"Risk decile (0 = lowest)": e.decile, "Hospital-years": e.n, "Mean predicted": e.pred.map(lambda x: pc(x, 2)), "Observed rate": e.obs.map(lambda x: pc(x, 2))}))
T["TABLE_YEAR"] = md(pd.DataFrame({"Origin": t5.origin, "Events": t5.events, "Total margin": t5.base_total_margin.map(f3), "FDI proxy": t5.fdi_proxy.map(f3),
    "Chartis proxy": t5.chartis_proxy.map(f3), "Logit": t5.lr_full.map(f3), "Boosting": t5.gb_full.map(f3), "Ensemble": t5.ensemble.map(f3)}))
LAB = {"total_margin_exphe": "Total margin (excl. relief funds)", "op_margin": "Patient-service margin", "days_cash": "Days cash on hand", "equity_ratio": "Equity ratio",
       "current_ratio": "Current ratio", "occupancy": "Occupancy (days / bed-days)", "medicare_day_share": "Medicare share of days"}
prof = [{"Measure": LAB[k], "Median, closing or converting within 2 years": (pc(pr.loc[k, "closing_within_2y_median"]) if k in ("total_margin_exphe", "op_margin", "occupancy", "medicare_day_share") else f"{pr.loc[k, 'closing_within_2y_median']:.2f}"),
         "Median, all other hospital-years": (pc(pr.loc[k, "all_other_median"]) if k in ("total_margin_exphe", "op_margin", "occupancy", "medicare_day_share") else f"{pr.loc[k, 'all_other_median']:.2f}")} for k in LAB]
T["TABLE_PROFILE"] = md(pd.DataFrame(prof))
cf = pd.read_csv(TAB / "t9_logit_coefficients.csv").head(8)
NM = {"op_margin": "Patient-service margin", "occupancy": "Occupancy", "other_income_share": "Other-income share (excl. relief funds)", "log_county_pop": "County population (log)",
      "neg_margin_2y": "Operating loss two years running", "equity_ratio": "Equity ratio", "debt_ratio": "Debt ratio", "avg_los": "Average length of stay",
      "medicare_day_share": "Medicare share of days", "margin_2y_mean": "Two-year mean patient-service margin", "ruca": "RUCA code", "uninsured_pct": "County uninsured rate",
      "log_npr": "Size (log net patient revenue)", "is_cah": "Critical access hospital", "days_cash": "Days cash on hand", "own_forprofit": "For-profit", "own_government": "Government-owned",
      "op_charge_share": "Outpatient share of charges", "total_margin_exphe": "Total margin, current year", "total_margin_exphe_l1": "Total margin, prior year", "medicaid_day_share": "Medicaid share of days"}
T["TABLE_COEF"] = md(pd.DataFrame({"Predictor": cf.feature.map(lambda x: NM.get(x, x)), "Std. coefficient": cf.std_coef.map(f2), "Odds ratio per SD": cf.odds_ratio_per_sd.map(f2)}))
T["TABLE_DIST"] = md(pd.DataFrame([{"Model": n, "AUC (95% CI)": f"{f3(t8.loc[k, 'auc'])} ({f3(t8.loc[k, 'auc_lo'])} to {f3(t8.loc[k, 'auc_hi'])})", "Avg. precision": f3(t8.loc[k, "avg_precision"])} for k, n in [
    ("base_total_margin", "Total margin alone"), ("base_op_margin", "Patient-service margin alone"), ("base_days_cash", "Days cash alone"), ("fdi_proxy", "FDI-variable proxy"),
    ("lr_full", "Locked logit"), ("gb_full", "Locked boosting")]]))
selt = sel.assign(val_auc=sel.val_auc.map(f3), val_ap=sel.val_ap.map(f3))[["kind", "features", "params", "val_auc", "val_ap"]]
selt.columns = ["Model", "Feature set", "Parameters", "Validation AUC", "Validation AP"]
T["TABLE_SELECT"] = md(selt)
cand = pd.read_csv(TAB / "t0b_test_auc_all_candidates.csv")
T["TABLE_CAND"] = md(pd.DataFrame({"Feature set": cand.features, "Parameters": cand.params, "Test AUC": cand.test_auc.map(f3), "Locked choice": cand.locked.map(lambda x: "yes" if x else "")}))

# ---- references
def bib_entry(k, r):
    typ = {"article": "article", "techreport": "techreport", "misc": "misc"}[r["type"]]
    lines = [f"@{typ}{{{k},", f"  author = {{{r['author']}}},", f"  title = {{{r['title'].replace('$', chr(92) + '$')}}},", f"  year = {{{r['year']}}},"]
    for f in ["journal", "volume", "number", "pages", "institution", "note", "doi", "url"]:
        if f in r and f != "number" or (f == "number" and "number" in r):
            if f in r: lines.append(f"  {f} = {{{r[f]}}},")
    return "\n".join(lines) + "\n}\n"
Path(ROOT / "refs.bib").write_text("\n".join(bib_entry(k, r) for k, r in REFS.items()))
def ama_authors(a):
    out = []
    for nm in a.split(" and "):
        nm = nm.strip()
        if nm.startswith("{"): out.append(nm.strip("{}").replace("\\&", "&")); continue
        last, first = [x.strip() for x in nm.split(",", 1)]
        out.append(last + " " + "".join(w[0] for w in first.replace("-", " ").replace(".", " ").split()))
    return ", ".join(out[:6]) + (", et al" if len(out) > 6 else "")
def md_ref(r):
    s = f"{ama_authors(r['author'])}. {r['title']}."
    if r["type"] == "article":
        s += f" *{r['journal']}*. {r['year']}" + (f";{r['volume']}" if "volume" in r else "") + (f"({r['number']})" if "number" in r else "") + (f":{r['pages'].replace('--', '-')}" if "pages" in r else "") + "."
        s += f" doi:{r['doi']}"
    else:
        s += (f" {r['institution']};" if r.get("institution") else "") + f" {r['year']}" + (f". {r['number']}" if "number" in r else "") + (f". {r['note']}" if "note" in r else "") + f". {r['url']}"
    return s.replace("\\&", "&")
cited = []
text = (Path(__file__).parent / "paper_src" / "paper_template.md").read_text()
for k, v in T.items():
    text = text.replace("{{" + k + "}}", v)
def sub_var(m):
    k = m.group(1)
    if k == "REFERENCES":
        return m.group(0)
    if k not in V: raise KeyError(f"missing variable {k}")
    return V[k]
text = re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}", sub_var, text)
tex_src = text
def sub_cite(m):
    keys = [x.strip().lstrip("@") for x in m.group(1).split(";")]
    for k in keys:
        if k not in REFS: raise KeyError(k)
        if k not in cited: cited.append(k)
    nums = sorted(cited.index(k) + 1 for k in keys)
    return "[" + ",".join(str(n) for n in nums) + "]"
body_md = re.sub(r"\[(@[a-zA-Z0-9_;@ ]+)\]", sub_cite, text)
refs_md = "\n".join(f"{i + 1}. " + md_ref(REFS[k]) for i, k in enumerate(cited))
body_md = body_md.replace("{{REFERENCES}}", refs_md)
AUTHOR_MD = "**Kartikey Sharma**  \nIndependent researcher  \nsk54az@gmail.com  \nORCID: ORCID_PENDING\n"
body_md = re.sub(r"^(# .+\n)", lambda m: m.group(1) + "\n" + AUTHOR_MD, body_md, count=1, flags=re.M)
Path(ROOT / "paper.md").write_text(body_md)
unused = [k for k in REFS if k not in cited]
print("unused refs:", unused)
def nwords(t):
    t = re.sub(r"^\|.*\|$", "", t, flags=re.M)            # tables
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)            # figure lines
    t = re.sub(r"^\*\*Table [^\n]*$", "", t, flags=re.M)   # table titles
    t = re.sub(r"\[[0-9,]+\]", "", t)                       # citation numbers
    return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'.%-]*", t))
abstract = body_md.split("## Abstract")[1].split("**Keywords")[0]
main = body_md.split("## 1. Introduction")[1].split("## Declarations")[0]
V["words_abstract"] = nwords(abstract); V["words_main"] = nwords(main) + V["words_abstract"]
print("words: abstract", V["words_abstract"], "; abstract through conclusion (excl. tables, figure captions, references):", V["words_main"])
assert V["words_abstract"] <= 250, "abstract over 250 words (JRH limit)"
assert V["words_main"] <= 4500, "abstract through conclusion over 4,500 words (JRH limit)"

# ---- FINDINGS.md and watchlist README from templates
def fill(path):
    s = Path(path).read_text()
    return re.sub(r"\{\{([a-zA-Z0-9_]+)\}\}", lambda m: V[m.group(1)], s)
Path(ROOT / "FINDINGS.md").write_text(fill(Path(__file__).parent / "paper_src" / "findings_template.md"))
Path(ROOT / "watchlist" / "README.md").write_text(fill(Path(__file__).parent / "paper_src" / "watchlist_readme_template.md"))

# ---- LaTeX via pandoc (natbib)
import pypandoc
tex_text = re.sub(r"## References\n+\{\{REFERENCES\}\}\n*", "", tex_src)
assert "{{REFERENCES}}" not in tex_text
tex_text = re.sub(r"\]\(figures/([a-z0-9_]+)\.png\)", r"](figures/\1.pdf)", tex_text)
TITLE = re.search(r"^# (.+)$", tex_text, re.M).group(1)
tex_text = re.sub(r"^# .+\n", "", tex_text, count=1, flags=re.M)
tex_text = tex_text.replace("## Supplementary Appendix", "\\clearpage\n\\bibliography{refs}\n\\clearpage\n\n## Supplementary Appendix")
REPO = "https://github.com/kartikey54/rural-hospital-early-warning"
def build_tex(body, author, extra_inc="", bib="refs"):
    hdr = "---\ntitle: \"" + TITLE + "\"\n" + (("author: \"" + author + "\"\n") if author else "") + "date: \"13 December 2026\"\n---\n"
    out = pypandoc.convert_text(hdr + body, "latex", format="markdown+pipe_tables+implicit_figures+raw_tex", extra_args=["-s", "--natbib", "--wrap=preserve", "-V", "geometry:margin=1in", "-V", "fontsize=11pt", "-V", "natbiboptions=numbers,sort&compress", "-V", "biblio-style=unsrtnat", "-V", "header-includes=\\usepackage{caption}\\captionsetup{labelformat=empty}\\usepackage{etoolbox}\\AtBeginEnvironment{longtable}{\\small}" + extra_inc])
    if "\\bibliography{refs}" not in out:
        out = out.replace("\\end{document}", "\\clearpage\n\\bibliographystyle{unsrtnat}\n\\bibliography{refs}\n\\end{document}")
    out = out.replace(" \\newline ", " \\\\ ")
    return out.replace("\\bibliography{refs}", "\\bibliography{" + bib + "}")
AUTH_TEX = "Kartikey Sharma \\\\newline Independent researcher \\\\newline sk54az@gmail.com \\\\newline ORCID: ORCID\\\\_PENDING"
Path(ROOT / "paper.tex").write_text(build_tex(tex_text, AUTH_TEX))
# Journal of Rural Health: blinded manuscript (no author block, repository link moved to the title page)
(ROOT / "jrh").mkdir(exist_ok=True)
blind = tex_text.replace(REPO, "[repository link given on the title page]").replace("Kartikey Sharma designed", "The author designed")
assert REPO not in blind and "Kartikey" not in blind
Path(ROOT / "jrh" / "paper.tex").write_text(build_tex(blind, "", "\\graphicspath{{../}}", "../refs"))
for path in [ROOT / "jrh" / "paper.tex", ROOT / "paper.md", ROOT / "paper.tex", ROOT / "FINDINGS.md", ROOT / "watchlist" / "README.md", ROOT / "refs.bib"]:
    assert chr(0x2014) not in path.read_text() and chr(0x2013) not in path.read_text(), f"em/en dash in {path}"
json.dump(V, open(TAB / "paper_variables.json", "w"), indent=1)
print("paper.md, paper.tex, refs.bib written")
