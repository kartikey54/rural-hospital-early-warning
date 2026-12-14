"""Sanity checks that the deliverables exist and key invariants hold."""
import json
import pandas as pd
from config import ROOT, CLEAN, TAB, FIG, WATCH

R = json.load(open(TAB / "results.json"))
P = pd.read_parquet(CLEAN / "panel.parquet")
assert R["leak_check_positives_with_report_after_event"] == 0, "a positive row used a report filed after the event"
pos = P[P.y12 == 1]
assert (pos.avail < pos.event_date).all()
assert (pos.event_year.between(pos.origin + 1, pos.origin + 2)).all()
assert not P.duplicated(["PRVDR_NUM", "origin"]).any()
spec = json.load(open(TAB / "locked_spec.json"))
assert spec["development_origins"][1] <= 2016 and R["selected"]["spec_sha256"] == spec["sha256"], "evaluation did not use the locked specification"
rp = P[P.y12_reh == 1]
assert (rp.avail < rp.reh_date).all(), "an REH positive used a report received after conversion"
assert not P.rural.eq(False).any()
for f in ["fig1_events_by_year", "fig2_roc", "fig3_recall_topk", "fig4_calibration", "fig5_auc_by_year", "fig6_shap_summary", "fig7_logit_coefficients", "fig8_profile", "fig9_lead_time"]:
    assert (FIG / f"{f}.png").exists() and (FIG / f"{f}.pdf").exists(), f
for t in ["t1_panel_by_origin", "t2_headline_performance", "t3_auc_differences", "t4_topk", "t5_auc_by_year", "t6_calibration_deciles", "t7_subgroups", "t8_secondary_distress"]:
    assert (TAB / f"{t}.csv").exists(), t
w = pd.read_csv(WATCH / "watchlist_current.csv")
assert w.risk_score.is_monotonic_decreasing and w.ccn.is_unique
assert (ROOT / "data" / "raw" / "SOURCES.md").exists()
for f in ["paper.md", "paper.tex", "FINDINGS.md", "watchlist/README.md", "refs.bib"]:
    text = (ROOT / f).read_text()
    assert chr(0x2014) not in text and chr(0x2013) not in text, f"em/en dash in {f}"
print("checks passed:", len(P), "panel rows;", len(w), "watchlist rows")
