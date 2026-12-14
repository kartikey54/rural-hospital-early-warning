"""Current-year watchlist from the latest public cost reports (statistical signal only)."""
import json
import numpy as np, pandas as pd
from config import CLEAN, TAB, WATCH
from modeling import *

R = json.load(open(TAB / "results.json"))
P = prep(pd.read_parquet(CLEAN / "panel.parquet"))
SETS = dict(FEATURES, compact=COMPACT)  # the locked choice is read from results.json (written from tables/locked_spec.json)
lr_set, lr_kw = R["selected"]["lr"]; gb_set, gb_kw = R["selected"]["gb"]
tr = P[(P.origin <= 2023) & P.y12.notna()]          # label windows of origins <= 2023 have closed (lists updated Nov 2026)
lr = model_lr(**lr_kw).fit(make_matrix(tr, SETS[lr_set]), tr.y12)
gb = model_gb(**gb_kw).fit(make_matrix(tr, SETS[gb_set]), tr.y12)

hist = P.groupby("PRVDR_NUM").size().rename("years_of_history")
cur = P[P.origin >= 2024].sort_values("origin").drop_duplicates("PRVDR_NUM", keep="last").copy()
STATES = set("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
active = cur[~cur.FAC_NAME.str.contains("STATE HOSPITAL|VETERANS|INDIAN HEALTH", na=False) & cur.event_date.isna() & cur.reh_date.isna() & cur.term_dt.isna() & cur.STATE_CD.isin(STATES)].copy()
active = active.join(hist, on="PRVDR_NUM")
active["p_lr"] = lr.predict_proba(make_matrix(active, SETS[lr_set]))[:, 1]
active["p_gb"] = gb.predict_proba(make_matrix(active, SETS[gb_set]))[:, 1]
active["risk"] = (active.p_lr + active.p_gb) / 2
active["risk_pct_rank"] = active.risk.rank(pct=True)
active = active.sort_values("risk", ascending=False).reset_index(drop=True)
active["rank"] = np.arange(1, len(active) + 1)
n = len(active)
active["tier"] = np.select([active["rank"] <= .05 * n, active["rank"] <= .10 * n, active["rank"] <= .20 * n],
                           ["1 highest (top 5%)", "2 high (next 5%)", "3 elevated (next 10%)"], "4 lower")

# plain-language drivers from the logistic model: largest positive standardised contributions
Xm = make_matrix(active, SETS[lr_set])
Z = pd.DataFrame(lr[1].transform(lr[0].transform(Xm)), columns=[c for c in SETS[lr_set]], index=active.index)
contrib = Z * lr[-1].coef_[0]
HL = {"total_margin_exphe": ("high total margin", "low total margin"), "total_margin_exphe_l1": ("high margin last year", "low total margin last year"),
      "total_margin_exphe_l2": ("high margin two years ago", "low total margin two years ago"), "tm_mean3": ("high 3-year average margin", "low 3-year average margin"),
      "tm_min3": ("high 3-year minimum margin", "deep 3-year margin low"), "tm_trend": ("margin rising", "margin falling"),
      "days_cash": ("high cash on hand", "low cash on hand"), "neg_years_3": ("repeated operating losses", "few operating losses"),
      "log_npr": ("large revenue base", "small revenue base"), "is_cah": ("critical access status", "not a critical access hospital"),
      "own_forprofit": ("for-profit ownership", "not for-profit"), "own_government": ("government ownership", "not government-owned"),
      "op_charge_share": ("outpatient-heavy revenue", "inpatient-heavy revenue"), "medicaid_day_share": ("Medicaid-heavy days", "low Medicaid share of days"),
      "medicare_day_share": ("Medicare-heavy days", "low Medicare share of days"),
      "op_margin": ("high patient-service margin", "low patient-service margin"), "days_cash_inv": ("high cash and investments", "low cash and investments"),
      "current_ratio": ("high current ratio", "low current ratio"), "equity_ratio": ("high equity ratio", "low equity ratio"),
      "debt_ratio": ("high debt ratio", "low debt ratio"), "lt_debt_ratio": ("high long-term debt", "low long-term debt"),
      "plant_age": ("older plant", "newer plant"), "net_fixed_share": ("high fixed-asset share", "low fixed-asset share"),
      "ar_days": ("slow collections", "fast collections"), "allowance_ratio": ("high contractual allowances", "low contractual allowances"),
      "occupancy": ("high occupancy", "low occupancy"), "avg_los": ("long stays", "short stays"),
      "expense_per_discharge": ("high cost per discharge", "low cost per discharge"), "other_income_share": ("high non-patient income share", "low non-patient income share"),
      "d_op_margin": ("margin improving", "margin falling"), "d_days_cash": ("cash rising", "cash falling"),
      "disch_growth": ("discharges rising", "discharges falling"), "npr_growth": ("revenue rising", "revenue falling"), "opex_growth": ("expenses rising", "expenses falling"),
      "margin_2y_mean": ("high 2-year margin", "low 2-year margin"), "neg_margin_2y": ("two loss years running", "no two-year loss run"),
      "op_margin_l1": ("high margin last year", "low patient-service margin last year"), "days_cash_l1": ("high cash last year", "low cash last year"),
      "ruca": ("more remote location", "less remote location"), "uninsured_pct": ("high county uninsured rate", "low county uninsured rate"),
      "pop_change_3y": ("county population growing", "county population shrinking"), "log_county_pop": ("larger county", "smaller county"),
      "expansion_state": ("Medicaid expansion state", "non-expansion state"), "years_since_expansion": ("long since expansion", "no or recent expansion"),
      "own_nonprofit": ("nonprofit ownership", "not nonprofit")}
def drivers(row):
    c = row[row > 0.1].sort_values(ascending=False).head(3)
    out = []
    for k in c.index:
        hi, lo = HL.get(k, (k + " high", k + " low"))
        out.append(hi if Z.loc[row.name, k] > 0 else lo)
    return "; ".join(out)
active["main_drivers"] = contrib.apply(drivers, axis=1)
out = active[["rank", "PRVDR_NUM", "FAC_NAME", "CITY_NAME", "STATE_CD", "is_cah", "beds", "FY_END_DT", "risk", "tier", "total_margin_exphe", "op_margin",
              "days_cash", "equity_ratio", "years_of_history", "main_drivers"]].copy()
out.columns = ["rank", "ccn", "hospital", "city", "state", "critical_access", "beds_reported", "latest_fiscal_year_end", "risk_score", "tier",
               "total_margin", "operating_margin", "days_cash_on_hand", "equity_ratio", "reports_in_history", "main_statistical_drivers"]
out["critical_access"] = out.critical_access.astype(bool)
out["risk_score"] = out.risk_score.round(4)
for c in ["total_margin", "operating_margin", "equity_ratio"]: out[c] = out[c].round(3)
out["days_cash_on_hand"] = out.days_cash_on_hand.round(1); out["beds_reported"] = out.beds_reported.round(0)
out["notice"] = "Statistical ranking from public cost reports only; not a judgment about this hospital's management or a prediction of its future"
out.to_csv(WATCH / "watchlist_current.csv", index=False)

stale = P[P.origin < 2024].sort_values("origin").drop_duplicates("PRVDR_NUM", keep="last")
stale = stale[~stale.PRVDR_NUM.isin(cur.PRVDR_NUM) & stale.event_date.isna() & stale.reh_date.isna() & stale.term_dt.isna() & (stale.origin >= 2021)]
stale[["PRVDR_NUM", "FAC_NAME", "CITY_NAME", "STATE_CD", "origin"]].rename(columns={"origin": "last_report_fy_end_year"}).to_csv(WATCH / "not_scored_no_recent_report.csv", index=False)
W = {"watchlist_n": int(n), "tier1_n": int((out.tier.str[0] == "1").sum()), "not_scored_n": int(len(stale)),
     "watch_origin_counts": cur.origin.value_counts().to_dict(), "train_events": int(tr.y12.sum()), "train_rows": int(len(tr)),
     "top_states_tier12": out[out.tier.str[0].isin(["1", "2"])].state.value_counts().head(8).to_dict(),
     "tier1_cah_share": float(out[out.tier.str[0] == "1"].critical_access.mean())}
json.dump(W, open(TAB / "watchlist_summary.json", "w"), indent=1, default=float)
print(json.dumps(W, indent=1, default=float)); print(out.head(15).to_string())
