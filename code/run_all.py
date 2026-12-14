#!/usr/bin/env python
"""Regenerate every table, figure, number and the watchlist from raw public data.

    python code/run_all.py            # full run (downloads missing raw files, about 10-15 minutes)

Steps: 01 download + hash, 02 HCRIS extraction, 03 panel + labels, 04a lock the model specification on development years only, 04 models and tables, 05 figures, 06 watchlist, 08 paper + FINDINGS + watchlist README, 07 checks.
"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["01_download.py", "02_build_hcris.py", "03_build_panel.py", "04a_lock_spec.py", "04_models.py", "05_figures.py", "06_watchlist.py", "08_build_paper.py", "07_checks.py"]
t0 = time.time()
for s in STEPS:
    t = time.time()
    print(f"=== {s}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=str(HERE))
    if r.returncode != 0:
        sys.exit(f"step {s} failed with code {r.returncode}")
    print(f"--- {s} ok in {time.time() - t:.0f}s", flush=True)
print(f"all steps finished in {(time.time() - t0) / 60:.1f} min")
