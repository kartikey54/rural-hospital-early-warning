"""Lock the model specification using development years only (origins <= DEV_LAST).

This step reads the panel, discards every row with origin > DEV_LAST before doing anything else, and chooses the
feature set and hyper-parameters of each model by time-based cross-validation inside the development years
(validation origins VAL_ORIGINS, each fitted on origins up to two years earlier). The result is written to
tables/locked_spec.json together with a hash. 04_models.py only reads this file and never tunes, so no test-period
row (origins 2018-2024) can influence the specification.

Candidate menu: the feature sets defined before any test result was seen (modeling.FEATURES). The post-hoc
"compact" set and the three engineered margin features are excluded.
"""
import json, hashlib
import pandas as pd
from config import CLEAN, TAB, DEV_LAST, VAL_ORIGINS
from modeling import prep, tune, FEATURES, FDI_PROXY, CHARTIS_PROXY

P = prep(pd.read_parquet(CLEAN / "panel.parquet"))
P = P[P.origin <= DEV_LAST].reset_index(drop=True)          # test years are dropped here, before any fitting
assert P.origin.max() == DEV_LAST

first, last = min(VAL_ORIGINS), max(VAL_ORIGINS)
LRG = [{"C": c} for c in (0.03, 0.1, 0.3, 1.0)]
GBG = [{"depth": d, "n": n} for d in (2, 3) for n in (100, 250)]
best_lr, tab_lr = tune(P, FEATURES, LRG, "lr", first=first, last=last)
best_gb, tab_gb = tune(P, FEATURES, GBG, "gb", first=first, last=last)
best_fdi, tab_fdi = tune(P, {"fdi_proxy": FDI_PROXY}, LRG, "lr", first=first, last=last)
best_ch, tab_ch = tune(P, {"chartis_proxy": CHARTIS_PROXY}, LRG, "lr", first=first, last=last)
pd.concat([tab_lr, tab_gb, tab_fdi, tab_ch]).to_csv(TAB / "t0_validation_selection.csv", index=False)

spec = {
    "rule": "highest pooled AUC over validation origins %d-%d (fit on origins <= V-2); ties within 0.003 go to the simpler option" % (first, last),
    "development_origins": [int(P.origin.min()), DEV_LAST],
    "development_rows": int(len(P)), "development_events": int(P.y12.sum()),
    "validation_events": int(P[P.origin.between(first, last)].y12.sum()),
    "lr": {"features": best_lr.features, "params": best_lr._kw, "val_auc": float(best_lr.val_auc)},
    "gb": {"features": best_gb.features, "params": best_gb._kw, "val_auc": float(best_gb.val_auc)},
    "fdi_proxy": {"features": "fdi_proxy", "params": best_fdi._kw, "val_auc": float(best_fdi.val_auc)},
    "chartis_proxy": {"features": "chartis_proxy", "params": best_ch._kw, "val_auc": float(best_ch.val_auc)},
}
spec["sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
json.dump(spec, open(TAB / "locked_spec.json", "w"), indent=1)
print(json.dumps(spec, indent=1))
