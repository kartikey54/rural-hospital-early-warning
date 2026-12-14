"""Build hospital-year panel: HCRIS features + rurality + context + Sheps outcome labels (no look-ahead)."""
import zipfile
import numpy as np, pandas as pd
from difflib import SequenceMatcher
from config import RAW, CLEAN, TAB, SAHIE_YEARS, FIRST_ORIGIN, LAST_ORIGIN, DEV_LAST
from pos_utils import load_pos, norm

MONTHS = {m: i + 1 for i, m in enumerate(["January","February","March","April","May","June","July","August","September","October","November","December"])}

# ---------------------------------------------------------------- hospitals (POS + RUCA)
pos = load_pos()
ruca = pd.read_csv(RAW/"context"/"RUCA2020_zip.csv", dtype=str)
ruca["ruca"] = pd.to_numeric(ruca.PrimaryRUCA, errors="coerce").floordiv(1)
pos = pos.merge(ruca[["ZIPCode","ruca"]], left_on="zip5", right_on="ZIPCode", how="left")
pos["rural_cbsa"] = pos.CBSA_URBN_RRL_IND.eq("R")
# Rural = CAH or ZIP with primary RUCA >= 4. The POS CBSA urban/rural indicator is NOT used: it reflects payment
# reclassification (e.g. urban hospitals reclassified as rural) and flagged metropolitan hospitals such as one in Dallas.
pos["rural"] = (pos.ruca >= 4) | pos.is_cah
acute = pos[pos.is_acute].drop_duplicates("PRVDR_NUM").copy()

# ---------------------------------------------------------------- Sheps events -> CCN
cl = pd.read_excel(RAW/"closures.xlsx")
cl.columns = ["hospital","address","city","state","zip","county","ruca","cbsa","pay","beds","month","year","conv","note"]
cl = cl.dropna(subset=["hospital"]).copy()
cl["year"] = cl.year.astype(int)
# month names carry stray spaces in the Sheps file ("April "); unstripped they became missing dates and lost labels
cl["month"] = cl.month.astype(str).str.strip()
assert cl.month.isin(MONTHS).all(), cl.month[~cl.month.isin(MONTHS)]
cl["event_date"] = pd.to_datetime(dict(year=cl.year, month=cl.month.map(MONTHS), day=1))
cl["zip5"] = cl.zip.astype(str).str.zfill(5).str[:5]
cl["nname"] = cl.hospital.map(norm)

h = pd.read_parquet(CLEAN/"hcris_reports_raw.parquet", columns=["PRVDR_NUM","FY_END_DT"])
h["end"] = pd.to_datetime(h.FY_END_DT, errors="coerce")
last = h.groupby("PRVDR_NUM").end.max().rename("hc_last")

MANUAL_NONE = {  # ambiguous: campus or micro-hospital closures not tied to a CCN termination
    "Acoma-Canoncito-Laguna Service Unit", "Southern Maine Health Care - Sanford Medical Center",
    "Davie Medical Center \u2013 Mocksville",
    # review 2026-12-13: automatic match pointed to a CCN terminated years before the event (2012 vs 2020; campus later run under another CCN)
    "Mountain View Regional Hospital",
    # review 2026-12-13: Sheps names the South campus; the South CCN (440142) ended in 2003, the match went to the North campus CCN
    "Riverview Regional Medical Center South"}
MANUAL = {"Pinnacle Regional Hospital": "260004", "Takoma Regional Hospital": "440025",
    # review 2026-12-13 corrections (see tables/match_audit.csv). Automatic matches went to the wrong CCN:
    "United Regional Medical Center": "441308",   # was 440007 Unity Medical Center, still open and filing; 441308 (Medical Center of Manchester) terminated 2015-07
    "Shands Live Oak Regional Medical Center": "101301",  # was 100146, terminated 2000, no reports; 101301 Live Oak campus terminated 2020-04
    "New Horizons Medical Center": "181312",      # was 180065, terminated 2001, no reports; 181312 (Owenton) terminated 2016-01
    # previously unmatched, single CCN in the same city with termination near the event
    "Audrain Community Hospital": "260064",       # Mexico MO, terminated 2022-12
    "Care Regional Medical Ctr": "450605"}        # Aransas Pass TX, closed after Hurricane Harvey 2017; CCN terminated 2019-03

def match_events(cl):
    matches = []
    for i, r in cl.iterrows():
        if r.hospital in MANUAL:
            matches.append((i, MANUAL[r.hospital], 9.0)); continue
        if r.hospital in MANUAL_NONE:
            matches.append((i, None, 0)); continue
        c = acute[acute.STATE_CD == r.state].copy()
        c["score"] = c.apply(lambda x: SequenceMatcher(None, x.nname, r.nname).ratio()
                             + (0.5 if x.zip5 == r.zip5 else 0)
                             + (0.2 if str(x.CITY_NAME).upper() == str(r.city).upper() else 0), axis=1)
        c = c.join(last, on="PRVDR_NUM")
        c["gap_term"] = ((c.term_dt - r.event_date).abs().dt.days / 365.25)
        c["gap_last"] = ((c.hc_last - r.event_date).abs().dt.days / 365.25)
        ok = c[(c.score >= 1.35) | ((c.score >= 1.1) & ((c.gap_term <= 1.5) | (c.gap_last <= 1.5)))]
        if ok.empty:
            matches.append((i, None, 0)); continue
        ok = ok.assign(rank=ok.score - 0.1 * ok.gap_term.fillna(5).clip(upper=5) - 0.1 * ok.gap_last.fillna(5).clip(upper=5))
        b = ok.sort_values("rank", ascending=False).iloc[0]
        matches.append((i, b.PRVDR_NUM, b.score))
    m = pd.DataFrame(matches, columns=["i", "ccn", "match_score"]).set_index("i")
    return m

cl = cl.join(match_events(cl))
cl.to_csv(CLEAN/"sheps_matched.csv", index=False)
_pi = pos.drop_duplicates("PRVDR_NUM").set_index("PRVDR_NUM")
aud = cl[cl.year >= 2010][["hospital","city","state","year","month","conv","ccn","match_score"]].copy()
aud["ccn_name"] = aud.ccn.map(_pi.FAC_NAME); aud["ccn_city"] = aud.ccn.map(_pi.CITY_NAME)
aud["ccn_termination"] = aud.ccn.map(_pi.term_dt); aud["ccn_last_report_fy_end"] = aud.ccn.map(last)
aud["method"] = np.where(aud.hospital.isin(MANUAL), "manual", np.where(aud.hospital.isin(MANUAL_NONE), "excluded_ambiguous", np.where(aud.ccn.notna(), "automatic", "unmatched")))
aud.to_csv(TAB/"match_audit.csv", index=False)

# Rural Emergency Hospital conversions (Sheps counts these separately, not as closures)
reh = pd.read_excel(RAW/"reh_conversions.xlsx", header=1)
reh.columns = ["hospital","address","city","state","zip","prev_pay","event_date","operating","status"]
reh = reh.dropna(subset=["hospital"]).copy()
reh["event_date"] = pd.to_datetime(reh.event_date)
reh["zip5"] = reh.zip.astype(str).str.zfill(5).str[:5]
reh["nname"] = reh.hospital.map(norm)
reh = reh.join(match_events(reh))
reh.to_csv(CLEAN/"reh_matched.csv", index=False)
ev = cl.dropna(subset=["ccn"]).sort_values("event_date").drop_duplicates("ccn")[["ccn","event_date","conv","year","pay"]]
ev = ev.rename(columns={"ccn": "PRVDR_NUM", "conv": "converted", "pay": "sheps_payment_type"})
evr = reh.dropna(subset=["ccn"]).sort_values("event_date").drop_duplicates("ccn")[["ccn","event_date"]].rename(columns={"ccn": "PRVDR_NUM", "event_date": "reh_date"})

# ---------------------------------------------------------------- reports -> features
d = pd.read_parquet(CLEAN/"hcris_reports_raw.parquet")
for c in ["FY_BGN_DT","FY_END_DT","FI_RCPT_DT","PROC_DT"]:
    d[c] = pd.to_datetime(d[c], errors="coerce")
d["days"] = (d.FY_END_DT - d.FY_BGN_DT).dt.days + 1
d["origin"] = d.FY_END_DT.dt.year
d = d[(d.days >= 300) & (d.days <= 400)]
d["status"] = pd.to_numeric(d.RPT_STUS_CD)
d = d.sort_values(["PRVDR_NUM","origin","days","status"]).drop_duplicates(["PRVDR_NUM","origin"], keep="last")
# date the report became available to a forecaster: receipt date, else processing date, else statutory due date
d["avail"] = d.FI_RCPT_DT.fillna(d.PROC_DT)
d["avail"] = d.avail.fillna(d.FY_END_DT + pd.Timedelta(days=150))
d["avail"] = np.maximum(d.avail, d.FY_END_DT)

def ratio(a, b):
    b = b.where(b.abs() > 0)
    return a / b

f = pd.DataFrame(index=d.index)
G = lambda n: d[f"G_L{n}"].fillna(0)
npr, opex = d.G3_L3, d.G3_L4
oth_inc = d["G3_L25"]
phe = d["G3_L24.5"].fillna(0)
f["op_margin"] = ratio(d.G3_L5, npr)
f["total_margin"] = ratio(d.G3_L29, npr + oth_inc)
f["total_margin_exphe"] = ratio(d.G3_L29 - phe, npr + oth_inc - phe)
f["other_income_share"] = ratio(oth_inc - phe, npr + oth_inc - phe)   # relief funds (G-3 line 24.50) excluded, as for total margin
f["days_cash"] = ratio(G(1) + G(2), opex / 365)
f["days_cash_inv"] = ratio(G(1) + G(2) + G(31), opex / 365)
f["current_ratio"] = ratio(d.G_L11, d.G_L45)
f["equity_ratio"] = ratio(d.G_L59, d.G_L36)
f["debt_ratio"] = ratio(d.G_L51, d.G_L36)
f["lt_debt_ratio"] = ratio(d.G_L50, d.G_L36)
gross = sum(G(k) for k in (13,15,17,19,21,23,25,27)); accum = -sum(G(k) for k in (14,16,18,20,22,24,26,28))
f["plant_age"] = ratio(accum, gross)
f["net_fixed_share"] = ratio(d.G_L30, d.G_L36)
f["ar_days"] = ratio(d.G_L4, npr / 365)
f["allowance_ratio"] = ratio(d.G3_L2, d.G3_L1)
f["op_charge_share"] = ratio(d.G2_L28_op, d.G2_L28_tot)
f["expense_per_discharge"] = ratio(opex, d.S3_disch_total)
f["occupancy"] = ratio(d.S3_days_total, d.S3_bed_days)
f["medicare_day_share"] = ratio(d.S3_days_mcare, d.S3_days_total)
f["medicaid_day_share"] = ratio(d.S3_days_mcaid, d.S3_days_total)
f["beds"] = d.S3_beds.where(d.S3_beds.between(1, 2000))
f["log_npr"] = np.log(npr.where(npr > 1e5))
f["discharges"] = d.S3_disch_total * 365 / d.days
f["avg_los"] = ratio(d.S3_days_total, d.S3_disch_total)
f["fte"] = d.S3_fte
f["assets"] = d.G_L36
f["opex"] = opex
f["npr"] = npr
f["cash"] = G(1) + G(2)
base = pd.concat([d[["PRVDR_NUM","origin","FY_BGN_DT","FY_END_DT","avail","days","PRVDR_CTRL_TYPE_CD","status"]], f], axis=1)
# winsorise ratios at 1/99 percent of the whole file (distribution only, not outcome-aware)
ratios = ["op_margin","total_margin","total_margin_exphe","other_income_share","days_cash","days_cash_inv","current_ratio",
          "equity_ratio","debt_ratio","lt_debt_ratio","plant_age","net_fixed_share","ar_days","allowance_ratio",
          "op_charge_share","expense_per_discharge","occupancy","medicare_day_share","medicaid_day_share","avg_los"]
DEVMASK = base.origin <= DEV_LAST   # limits from development years only, so test-period values never shape preprocessing
for c in ratios:
    lo, hi = base.loc[DEVMASK, c].quantile([0.01, 0.99])
    base[c] = base[c].clip(lo, hi)
base = base.sort_values(["PRVDR_NUM","origin"]).reset_index(drop=True)

# lag / trend features use only earlier fiscal years of the same provider
g = base.groupby("PRVDR_NUM")
for c in ["op_margin","total_margin","days_cash","discharges","npr","opex","equity_ratio"]:
    base[f"{c}_l1"] = g[c].shift(1)
    # only valid if previous row is exactly the previous year
base["gap"] = g.origin.diff()
for c in ["op_margin","total_margin","days_cash","discharges","npr","opex","equity_ratio"]:
    base.loc[base.gap != 1, f"{c}_l1"] = np.nan
base["d_op_margin"] = base.op_margin - base.op_margin_l1
base["d_days_cash"] = base.days_cash - base.days_cash_l1
base["disch_growth"] = base.discharges / base.discharges_l1 - 1
base["npr_growth"] = base.npr / base.npr_l1 - 1
base["opex_growth"] = base.opex / base.opex_l1 - 1
base["margin_2y_mean"] = base[["op_margin","op_margin_l1"]].mean(axis=1, skipna=False)
base["neg_margin_2y"] = ((base.op_margin < 0) & (base.op_margin_l1 < 0)).astype(float)
base.loc[base.op_margin.isna() | base.op_margin_l1.isna(), "neg_margin_2y"] = np.nan
for c in ["disch_growth","npr_growth","opex_growth","d_op_margin","d_days_cash"]:
    lo, hi = base.loc[base.origin <= DEV_LAST, c].quantile([0.01, 0.99])
    base[c] = base[c].clip(lo, hi)
# second lag (only when years are consecutive) and count of loss years among the last three reports
base["gap2"] = g.origin.diff(2)
for c in ["op_margin","total_margin_exphe"]:
    base[f"{c}_l2"] = g[c].shift(2)
    base.loc[base.gap2 != 2, f"{c}_l2"] = np.nan
base["total_margin_exphe_l1"] = g["total_margin_exphe"].shift(1)
base.loc[base.gap != 1, "total_margin_exphe_l1"] = np.nan
base["neg_years_3"] = (base[["op_margin","op_margin_l1","op_margin_l2"]] < 0).sum(axis=1)
base.loc[base[["op_margin","op_margin_l1","op_margin_l2"]].isna().any(axis=1), "neg_years_3"] = np.nan
base["first_year_in_data"] = (g.cumcount() == 0).astype(int)

# ---------------------------------------------------------------- merge hospital attributes
attrs = acute[["PRVDR_NUM","FAC_NAME","CITY_NAME","STATE_CD","zip5","FIPS_STATE_CD","FIPS_CNTY_CD","is_cah","ruca","rural_cbsa","rural","term_dt","bed_cnt"]]
panel = base.merge(attrs, on="PRVDR_NUM", how="inner")
panel = panel[panel.rural]
panel["county_fips"] = panel.FIPS_STATE_CD.str.zfill(2) + panel.FIPS_CNTY_CD.str.zfill(3)
panel["own"] = pd.to_numeric(panel.PRVDR_CTRL_TYPE_CD, errors="coerce").map(
    lambda x: "nonprofit" if x in (1, 2) else "forprofit" if x in (3, 4, 5, 6) else "government" if x in range(7, 14) else "other")

# context: SAHIE uninsured, population change, Medicaid expansion
rows = []
for y in SAHIE_YEARS:
    z = zipfile.ZipFile(RAW/"context"/"sahie"/f"sahie-{y}-csv.zip")
    nm = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
    s = pd.read_csv(z.open(nm), skiprows=lambda i: False, dtype=str, skipinitialspace=True, on_bad_lines="skip")
    # file has a header block; find the header row
    if "statefips" not in [c.strip().strip('"') for c in s.columns]:
        raw = z.open(nm).read().decode("latin1").splitlines()
        hdr = next(i for i, l in enumerate(raw) if l.replace('"', "").startswith("year,"))
        s = pd.read_csv(z.open(nm), skiprows=hdr, dtype=str, skipinitialspace=True)
    s.columns = [c.strip().strip('"') for c in s.columns]
    s = s[(s.geocat.str.strip() == "50") & (s.agecat.str.strip() == "0") & (s.racecat.str.strip() == "0") &
          (s.sexcat.str.strip() == "0") & (s.iprcat.str.strip() == "0")]
    rows.append(pd.DataFrame({"origin": y, "county_fips": s.statefips.str.strip().str.zfill(2) + s.countyfips.str.strip().str.zfill(3),
                              "uninsured_pct": pd.to_numeric(s.PCTUI.str.strip(), errors="coerce")}))
sah = pd.concat(rows).drop_duplicates(["origin","county_fips"])
sah["origin"] = sah.origin + 2   # SAHIE for year y is released about two years later; use the release a forecaster would have had
panel = panel.merge(sah, on=["origin","county_fips"], how="left")

p1 = pd.read_csv(RAW/"context"/"co-est2019-alldata.csv", encoding="latin1", dtype={"STATE": str, "COUNTY": str})
p2 = pd.read_csv(RAW/"context"/"co-est2024-alldata.csv", encoding="latin1", dtype={"STATE": str, "COUNTY": str})
pl = []
for p, yrs in ((p1, range(2010, 2020)), (p2, range(2020, 2025))):
    p = p[p.COUNTY != "000"]
    for y in yrs:
        pl.append(pd.DataFrame({"county_fips": p.STATE + p.COUNTY, "year": y, "pop": p[f"POPESTIMATE{y}"]}))
pop = pd.concat(pl)
pw = pop.pivot(index="county_fips", columns="year", values="pop")
# population estimates for year y appear the following spring: use the 3-year change ending in origin-1, and population in origin-1
pc = pd.DataFrame({y + 1: np.log(pw[y] / pw[y - 3]) for y in range(2013, 2025)}).stack().rename("pop_change_3y").reset_index()
pc.columns = ["county_fips","origin","pop_change_3y"]
panel = panel.merge(pc, on=["origin","county_fips"], how="left")
lp = pw.stack().rename("lp").reset_index(); lp.columns = ["county_fips","origin","lp"]; lp["origin"] += 1
panel = panel.merge(lp, on=["origin","county_fips"], how="left")
panel["log_county_pop"] = np.log(panel.lp); panel = panel.drop(columns="lp")

mx = pd.read_csv(RAW/"context"/"medicaid_expansion_kff.csv")
mx["impl"] = pd.to_datetime(mx.implementation_date, errors="coerce")
st = {"Alabama":"AL","Alaska":"AK","Arizona":"AZ","Arkansas":"AR","California":"CA","Colorado":"CO","Connecticut":"CT","Delaware":"DE","District of Columbia":"DC","Florida":"FL","Georgia":"GA","Hawaii":"HI","Idaho":"ID","Illinois":"IL","Indiana":"IN","Iowa":"IA","Kansas":"KS","Kentucky":"KY","Louisiana":"LA","Maine":"ME","Maryland":"MD","Massachusetts":"MA","Michigan":"MI","Minnesota":"MN","Mississippi":"MS","Missouri":"MO","Montana":"MT","Nebraska":"NE","Nevada":"NV","New Hampshire":"NH","New Jersey":"NJ","New Mexico":"NM","New York":"NY","North Carolina":"NC","North Dakota":"ND","Ohio":"OH","Oklahoma":"OK","Oregon":"OR","Pennsylvania":"PA","Rhode Island":"RI","South Carolina":"SC","South Dakota":"SD","Tennessee":"TN","Texas":"TX","Utah":"UT","Vermont":"VT","Virginia":"VA","Washington":"WA","West Virginia":"WV","Wisconsin":"WI","Wyoming":"WY"}
mx["STATE_CD"] = mx.state.map(st)
panel = panel.merge(mx[["STATE_CD","impl"]], on="STATE_CD", how="left")
panel["expansion_state"] = ((panel.impl.notna()) & (panel.impl <= pd.to_datetime(panel.origin.astype(str) + "-12-31"))).astype(int)
panel["ever_expansion_state"] = panel.impl.notna().astype(int)
panel["years_since_expansion"] = np.where(panel.expansion_state == 1, panel.origin - panel.impl.dt.year, -1)

# ---------------------------------------------------------------- labels (no leakage)
panel = panel.merge(ev, on="PRVDR_NUM", how="left")
panel = panel.merge(evr, on="PRVDR_NUM", how="left")
panel["event_year"] = panel.event_date.dt.year
rep_after = panel.event_date.notna() & (panel.avail >= panel.event_date)
fy_after = panel.event_date.notna() & (panel.FY_END_DT >= panel.event_date)
panel["drop_reason"] = np.where(fy_after, "fy_ended_after_event", np.where(rep_after, "report_filed_after_event", ""))
panel["y12"] = ((panel.event_year.between(panel.origin + 1, panel.origin + 2)) & (panel.drop_reason == "")).astype(int)
panel["y1"] = ((panel.event_year == panel.origin + 1) & (panel.drop_reason == "")).astype(int)
reh_bad = panel.reh_date.notna() & (panel.avail >= panel.reh_date)
panel["y12_reh"] = ((panel.reh_date.dt.year.between(panel.origin + 1, panel.origin + 2)) & ~reh_bad).astype(float)
panel.loc[reh_bad, "y12_reh"] = np.nan   # report received after the conversion: unusable for the REH outcome, not a negative
panel["y12_any"] = ((panel.y12 == 1) | (panel.y12_reh == 1)).astype(float)
panel.loc[panel.y12_reh.isna() & (panel.y12 == 0), "y12_any"] = np.nan
panel["y12_complete"] = ((panel.y12 == 1) & (panel.converted == 0)).astype(int)
panel["lead_days"] = (panel.event_date - panel.avail).dt.days.where(panel.y12 == 1)

dropped = panel[panel.drop_reason != ""]
dropped.groupby("drop_reason").size().to_csv(TAB/"dropped_rows.csv")
# secondary outcome: persistent distress = total margin (excluding relief funds) < 0 in both of the next two fiscal years
nxt = panel[["PRVDR_NUM","origin","total_margin_exphe"]].copy()
n1 = nxt.assign(origin=nxt.origin - 1).rename(columns={"total_margin_exphe":"m_next1"})
n2 = nxt.assign(origin=nxt.origin - 2).rename(columns={"total_margin_exphe":"m_next2"})
panel = panel.merge(n1, on=["PRVDR_NUM","origin"], how="left").merge(n2, on=["PRVDR_NUM","origin"], how="left")
panel["distress2"] = np.where(panel.m_next1.isna() | panel.m_next2.isna(), np.nan, ((panel.m_next1 < 0) & (panel.m_next2 < 0)).astype(float))

panel = panel[(panel.drop_reason == "") & (panel.origin >= FIRST_ORIGIN) & ~(panel.reh_date.notna() & (panel.FY_END_DT >= panel.reh_date))].copy()
panel.to_parquet(CLEAN/"panel.parquet", index=False)

s = panel[panel.origin <= LAST_ORIGIN]
print("panel rows", len(panel), "hospitals", panel.PRVDR_NUM.nunique())
print("Sheps rows >=2010:", int((cl.year >= 2010).sum()), "matched CCN:", int(cl[cl.year >= 2010].ccn.notna().sum()),
      "with >=1 usable panel row:", int(panel[panel.event_date.notna()].PRVDR_NUM.nunique()))
print("y12 positives (origin<=%d):" % LAST_ORIGIN, int(s.y12.sum()), "rate", round(s.y12.mean(), 4))
print(s.groupby("origin").agg(n=("y12","size"), pos=("y12","sum")).T.to_string())

# ---------------------------------------------------------------- data attrition numbers for the paper
import json
raw = pd.read_parquet(CLEAN/"hcris_reports_raw.parquet", columns=["PRVDR_NUM","FY_BGN_DT","FY_END_DT"])
ev_all = cl[cl.year >= 2010]
ev12 = cl[cl.year >= 2012]
pos_hosp = set(panel[panel.y12 == 1].PRVDR_NUM)
stats = {
  "hcris_report_rows": int(len(raw)), "hcris_providers": int(raw.PRVDR_NUM.nunique()),
  "reports_300_400_days_one_per_provider_year": int(len(d)),
  "rural_acute_hospital_years_in_panel": int(len(panel)), "rural_acute_hospitals_in_panel": int(panel.PRVDR_NUM.nunique()),
  "pos_acute_ccns": int(len(acute)), "rural_acute_ccns": int(acute.rural.sum()),
  "sheps_total": int(len(cl)), "sheps_since_2010": int(len(ev_all)), "sheps_since_2010_matched_ccn": int(ev_all.ccn.notna().sum()),
  "sheps_2012_on": int(len(ev12)), "sheps_2012_on_matched_ccn": int(ev12.ccn.notna().sum()),
  "sheps_2012_on_with_positive_row": int(ev12.ccn.isin(pos_hosp).sum()),
  "sheps_complete_since_2010": int((ev_all.conv == 0).sum()), "sheps_converted_since_2010": int((ev_all.conv == 1).sum()),
  "reh_total": int(len(reh)), "reh_matched_ccn": int(reh.ccn.notna().sum()),
  "rows_dropped_report_after_event": int((dropped.drop_reason == "report_filed_after_event").sum()),
  "rows_dropped_fy_after_event": int((dropped.drop_reason == "fy_ended_after_event").sum()),
  "origin_max": int(panel.origin.max()),
}
json.dump(stats, open(TAB/"data_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
