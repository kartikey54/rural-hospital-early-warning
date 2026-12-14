"""All figures (PNG + PDF)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from config import CLEAN, TAB, FIG
from modeling import *

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#7a7a7a", "black": "#222222"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "figure.dpi": 110, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig)

S = pd.read_parquet(CLEAN / "test_predictions.parquet")
R = json.load(open(TAB / "results.json"))

# Fig 1: closures and REH conversions per year
cl = pd.read_csv(CLEAN / "sheps_matched.csv"); reh = pd.read_csv(CLEAN / "reh_matched.csv", parse_dates=["event_date"])
c = cl[cl.year >= 2010].groupby(["year", "conv"]).size().unstack(fill_value=0).reindex(range(2010, 2027), fill_value=0)
r = reh.groupby(reh.event_date.dt.year).size().reindex(range(2010, 2027), fill_value=0)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.bar(c.index, c[0], color=OI["blue"], label="Complete closure")
ax.bar(c.index, c[1], bottom=c[0], color=OI["sky"], label="Converted closure")
ax.bar(c.index, r, bottom=c[0] + c[1], color=OI["orange"], label="Rural Emergency Hospital conversion")
ax.set_ylabel("Hospitals per year"); ax.set_xlabel("Year (2026 is partial, lists updated Sep and Nov 2026)")
ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.set_title("Rural hospital closures, conversions and REH conversions")
save(fig, "fig1_events_by_year")

# Fig 2: ROC
curves = [("base_total_margin", "Total margin alone", OI["grey"], "--"), ("base_days_cash", "Days cash alone", OI["purple"], "--"),
          ("fdi_proxy", "FDI-variable proxy", OI["orange"], "-"), ("chartis_proxy", "Chartis-indicator proxy", OI["green"], "-"),
          ("ensemble", "Locked ensemble", OI["blue"], "-")]
fig, ax = plt.subplots(figsize=(4.6, 4.4))
for k, lab, col, ls in curves:
    fpr, tpr, _ = roc_curve(S.y12, S[k]); ax.plot(fpr, tpr, color=col, ls=ls, lw=1.8, label=f"{lab} (AUC {roc_auc_score(S.y12, S[k]):.2f})")
ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(frameon=False, fontsize=7.5, loc="lower right"); ax.set_title("Out-of-time ROC, origins 2018-2024")
save(fig, "fig2_roc")

# Fig 3: recall at top fractions
fr = (0.02, 0.05, 0.10, 0.20)
fig, ax = plt.subplots(figsize=(6.4, 3.6)); w = .16
for i, (k, lab, col, ls) in enumerate(curves):
    t = topk_table(S, k, fracs=fr)
    ax.bar(np.arange(len(fr)) + (i - 2) * w, t.recall * 100, w, color=col, label=lab)
ax.set_xticks(range(len(fr))); ax.set_xticklabels([f"top {int(f*100)}%" for f in fr]); ax.set_ylabel("Share of events captured (%)")
ax.plot(np.arange(len(fr)), [f * 100 for f in fr], "k_", ms=22, label="Random")
ax.legend(frameon=False, fontsize=7.5); ax.set_title("Share of closures/conversions inside the flagged group")
save(fig, "fig3_recall_topk")

# Fig 4: calibration
cal = pd.read_csv(TAB / "t6_calibration_deciles.csv")
fig, ax = plt.subplots(figsize=(4.6, 4.4))
for m, col, lab in [("lr_full", OI["green"], "Logit"), ("gb_full", OI["orange"], "Boosting"), ("ensemble", OI["blue"], "Ensemble")]:
    d = cal[cal.model == m]; ax.plot(d.pred * 100, d.obs * 100, "o-", color=col, label=lab, ms=4)
mx = max(cal.pred.max(), cal.obs.max()) * 100
ax.plot([0, mx], [0, mx], color="#bbbbbb"); ax.set_xlabel("Mean predicted risk in decile (%)"); ax.set_ylabel("Observed event rate (%)")
ax.legend(frameon=False); ax.set_title("Calibration by risk decile (pooled test)")
save(fig, "fig4_calibration")

# Fig 5: AUC by year
t5 = pd.read_csv(TAB / "t5_auc_by_year.csv")
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for k, lab, col, ls in curves:
    ax.plot(t5.origin, t5[k], "o" + ls, color=col, label=lab, ms=4)
for _, r_ in t5.iterrows():
    ax.annotate(f"n={int(r_.events)}", (r_.origin, 0.405), ha="center", fontsize=7, color="#555")
ax.set_ylim(0.38, 1.0); ax.set_xlabel("Forecast origin (fiscal year end)"); ax.set_ylabel("AUC"); ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
ax.set_title("AUC by test origin (n = events in the two-year window)")
save(fig, "fig5_auc_by_year")

# Fig 6: SHAP + logit coefficients
import shap
sv = np.load(CLEAN / "shap_values.npy"); X = pd.read_parquet(CLEAN / "shap_X.parquet")
LAB = {"total_margin_exphe": "Total margin (ex relief)", "total_margin_exphe_l1": "Total margin, 1 yr earlier", "total_margin_exphe_l2": "Total margin, 2 yrs earlier",
       "op_margin": "Operating margin", "days_cash": "Days cash on hand", "log_npr": "Size (log net patient revenue)", "tm_mean3": "3-yr mean total margin",
       "tm_min3": "3-yr minimum total margin", "tm_trend": "Total margin change over 2 yrs", "is_cah": "Critical access hospital", "medicare_day_share": "Medicare share of days",
       "medicaid_day_share": "Medicaid share of days", "op_charge_share": "Outpatient share of charges", "own_forprofit": "For-profit", "own_government": "Government-owned",
       "neg_years_3": "Loss years in last 3", "equity_ratio": "Equity ratio", "occupancy": "Occupancy", "plant_age": "Plant age (accum. depreciation share)",
       "current_ratio": "Current ratio", "debt_ratio": "Debt ratio", "lt_debt_ratio": "Long-term debt / assets", "ar_days": "Receivable days", "avg_los": "Average length of stay",
       "uninsured_pct": "County uninsured rate", "pop_change_3y": "County 3-yr population change", "expansion_state": "Medicaid expansion state", "ruca": "RUCA code",
       "years_since_expansion": "Years since expansion", "allowance_ratio": "Contractual allowance ratio", "expense_per_discharge": "Expense per discharge",
       "net_fixed_share": "Net fixed assets / assets", "other_income_share": "Other income share", "days_cash_inv": "Days cash incl. investments", "log_county_pop": "County population (log)",
       "d_op_margin": "Change in operating margin", "d_days_cash": "Change in days cash", "disch_growth": "Discharge growth", "npr_growth": "Net revenue growth", "opex_growth": "Expense growth",
       "margin_2y_mean": "2-yr mean operating margin", "neg_margin_2y": "Operating loss two years running", "op_margin_l1": "Operating margin, 1 yr earlier",
       "days_cash_l1": "Days cash, 1 yr earlier", "own_nonprofit": "Nonprofit"}
Xl = X.rename(columns=LAB)
plt.figure(figsize=(6.6, 4.8)); shap.summary_plot(sv, Xl, max_display=12, show=False, plot_size=None)
plt.title("SHAP values, boosting model (positive = higher predicted risk)", fontsize=9)
save(plt.gcf(), "fig6_shap_summary")
co = pd.read_csv(TAB / "t9_logit_coefficients.csv").head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.barh([LAB.get(f, f) for f in co.feature], co.std_coef, color=[OI["red"] if v > 0 else OI["blue"] for v in co.std_coef])
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Standardised logit coefficient (log odds per SD)"); ax.set_title("Largest logistic regression coefficients")
save(fig, "fig7_logit_coefficients")

# Fig 8: profile of closing vs other hospitals
P = pd.read_parquet(CLEAN / "panel.parquet"); P = P[(P.origin <= 2024) & (P.origin >= 2012)]
fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.4))
for ax, col, lab, lim in zip(axs, ["total_margin_exphe", "days_cash", "equity_ratio"], ["Total margin (ex relief funds)", "Days cash on hand", "Equity ratio"], [(-0.4, 0.3), (0, 250), (-0.5, 1)]):
    data = [P.loc[P.y12 == 0, col].dropna(), P.loc[P.y12 == 1, col].dropna()]
    bp = ax.boxplot(data, widths=.55, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
    for patch, cc in zip(bp["boxes"], [OI["sky"], OI["red"]]): patch.set_facecolor(cc); patch.set_alpha(.7)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["No event\nwithin 2 yrs", "Closure/conversion\nwithin 2 yrs"], fontsize=8); ax.set_title(lab, fontsize=9)
    ax.set_ylim(lim); ax.axhline(0, color="#999", lw=.7)
fig.suptitle("Financial profile at the last report before the event window (all origins 2012-2024)", fontsize=9, y=1.02)
save(fig, "fig8_profile")

# Fig 9: lead time
fig, ax = plt.subplots(figsize=(5.4, 3.3))
ld = P.loc[P.y12 == 1, "lead_days"] / 30.4
ax.hist(ld, bins=np.arange(0, 30, 2), color=OI["blue"], edgecolor="white")
ax.set_xlabel("Months from report availability to closure or conversion"); ax.set_ylabel("Hospital-years")
ax.set_title("Warning time for hospitals that later closed or converted"); save(fig, "fig9_lead_time")
print("figures done")
