"""Shared modelling utilities: feature sets, rolling-origin evaluation, metrics."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from config import SEED

FIN = ["op_margin","total_margin_exphe","other_income_share","days_cash","days_cash_inv","current_ratio","equity_ratio","debt_ratio",
       "lt_debt_ratio","plant_age","net_fixed_share","ar_days","allowance_ratio","op_charge_share","occupancy","medicare_day_share",
       "medicaid_day_share","avg_los","log_npr","expense_per_discharge"]
TREND = ["d_op_margin","d_days_cash","disch_growth","npr_growth","opex_growth","margin_2y_mean","neg_margin_2y","op_margin_l1","days_cash_l1",
         "total_margin_exphe_l1","total_margin_exphe_l2","neg_years_3"]
CONTEXT = ["is_cah","ruca","uninsured_pct","pop_change_3y","log_county_pop","expansion_state","years_since_expansion",
           "own_nonprofit","own_forprofit","own_government"]
ENG = ["tm_mean3","tm_min3","tm_trend"]   # added AFTER the test window had been seen once; excluded from the locked candidate menu
# Pre-specified candidate menu (feature sets that existed before any test result was seen), simplest first.
FEATURES = {"financial": FIN, "financial+trend": FIN + TREND, "full": FIN + TREND + CONTEXT}
LOG_COLS = {"days_cash","days_cash_inv","current_ratio","ar_days","expense_per_discharge","log_county_pop"}

def prep(df):
    X = df.copy()
    for o in ("nonprofit","forprofit","government"):
        X[f"own_{o}"] = (X.own == o).astype(float)
    X["is_cah"] = X.is_cah.astype(float)
    tm = X[["total_margin_exphe","total_margin_exphe_l1","total_margin_exphe_l2"]]
    X["tm_mean3"] = tm.mean(axis=1, skipna=False)
    X["tm_min3"] = tm.min(axis=1, skipna=False)
    X["tm_trend"] = X.total_margin_exphe - X.total_margin_exphe_l2
    return X

def make_matrix(df, cols):
    X = df[cols].copy().astype(float)
    for c in cols:
        if c in LOG_COLS:
            X[c] = np.sign(X[c]) * np.log1p(X[c].abs())
    return X

def model_lr(C=0.3):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=False), StandardScaler(),
                         LogisticRegression(C=C, penalty="l2", max_iter=2000))

def model_gb(depth=3, n=250):
    return make_pipeline(SimpleImputer(strategy="median"),
                         GradientBoostingClassifier(n_estimators=n, max_depth=depth, learning_rate=0.03, subsample=0.7,
                                                    min_samples_leaf=40, random_state=SEED))

def precision_at(y, s, k):
    idx = np.argsort(-s, kind="mergesort")[:k]
    return y[idx].mean()

def topk_table(df, score_col, y_col="y12", fracs=(0.02, 0.05, 0.10, 0.20)):
    """Per test year, rank hospitals by score; pool counts across years."""
    out = []
    for f in fracs:
        tp = n = pos = 0
        for _, g in df.groupby("origin"):
            k = max(1, int(round(f * len(g))))
            top = g.sort_values(score_col, ascending=False, kind="mergesort").head(k)
            tp += top[y_col].sum(); n += k; pos += g[y_col].sum()
        out.append({"top_fraction": f, "flagged": n, "closures_in_flagged": int(tp), "precision": tp / n, "recall": tp / pos,
                    "lift": (tp / n) / (pos / len(df))})
    return pd.DataFrame(out)

def calib_slope(y, p):
    from scipy.special import logit
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])

def rolling_predict(panel, cols, kind, y="y12", first=2018, last=2024, lag=2, **kw):
    """For each test origin T, fit on origins <= T-lag (their label windows have closed by T)."""
    preds = []
    for T in range(first, last + 1):
        tr = panel[(panel.origin <= T - lag) & panel[y].notna()]
        te = panel[panel.origin == T]
        if te.empty:
            continue
        m = model_lr(**kw) if kind == "lr" else model_gb(**kw)
        m.fit(make_matrix(tr, cols), tr[y].astype(int))
        p = m.predict_proba(make_matrix(te, cols))[:, 1]
        preds.append(pd.DataFrame({"PRVDR_NUM": te.PRVDR_NUM.values, "origin": T, "p": p}))
    return pd.concat(preds)

def cluster_boot_auc(df, score_cols, y="y12", n=1000, seed=SEED):
    """Hospital-cluster bootstrap of AUC for several scores; returns dict of arrays."""
    rng = np.random.default_rng(seed)
    ids = df.PRVDR_NUM.unique()
    groups = {i: g.index.values for i, g in df.groupby("PRVDR_NUM")}
    res = {c: [] for c in score_cols}
    for _ in range(n):
        samp = rng.choice(ids, len(ids), replace=True)
        idx = np.concatenate([groups[i] for i in samp])
        yy = df.loc[idx, y].values
        if yy.sum() == 0:
            continue
        for c in score_cols:
            res[c].append(roc_auc_score(yy, df.loc[idx, c].values))
    return {c: np.array(v) for c, v in res.items()}

# Reproductions of the *variable families* published for two existing indices (not their proprietary weights).
# Sheps FDI (Pink/Holmes/Malone 2024 brief): total margin t-1 and t-2, outpatient revenue share, Medicaid and Medicare mix, ownership, size.
FDI_PROXY = ["total_margin_exphe","total_margin_exphe_l1","total_margin_exphe_l2","op_charge_share","medicaid_day_share",
             "medicare_day_share","own_forprofit","own_government","is_cah","log_npr"]
# Chartis vulnerability index (indicators named on Chartis web page): occupancy, ALOS, NPR change, years of negative operating margin,
# Medicaid expansion, Medicare share of days, plant age, government control.
CHARTIS_PROXY = ["occupancy","avg_los","npr_growth","neg_years_3","expansion_state","medicare_day_share","plant_age","own_government","is_cah"]

# Post-hoc set, built after seeing test results under an earlier specification. Reported only as a disclosed
# exploratory comparison; never a candidate for the locked specification.
COMPACT = FDI_PROXY + ENG + ["days_cash", "neg_years_3"]

def tune(panel, cols_options, grid, kind, y="y12", first=2014, last=2016, lag=2):
    """Time-based CV inside the development years: for each validation origin V in first..last, fit on origins <= V-2 and
    score origin V; pool the out-of-fold predictions. Pick (feature set, hyper-parameters) with the highest pooled AUC;
    ties within 0.003 AUC go to the earlier (simpler) option. The caller must pass a panel that holds development years only."""
    assert panel.origin.max() <= last, "tune() received rows beyond the development years"
    rows = []
    for cname, cols in cols_options.items():
        for kw in grid:
            pr = rolling_predict(panel, cols, kind, y=y, first=first, last=last, lag=lag, **kw)
            d = panel.merge(pr, on=["PRVDR_NUM", "origin"])
            rows.append({"kind": kind, "features": cname, "params": str(kw), "val_auc": roc_auc_score(d[y], d.p),
                         "val_ap": average_precision_score(d[y], d.p), "_cols": cols, "_kw": kw})
    t = pd.DataFrame(rows)
    top = t.val_auc.max()
    best = t[t.val_auc >= top - 0.003].iloc[0]
    return best, t.drop(columns=["_cols", "_kw"])
