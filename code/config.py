"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
WATCH = ROOT / "watchlist"
for p in (RAW, CLEAN, FIG, TAB, WATCH):
    p.mkdir(parents=True, exist_ok=True)

HCRIS_YEARS = list(range(2010, 2026))  # CMS file-year labels FY2010..FY2025
SAHIE_YEARS = list(range(2010, 2025))

# Origin years: calendar year in which a cost-report fiscal year ends.
# Horizon: event in calendar years t+1 and t+2.
FIRST_ORIGIN = 2011
TEST_FIRST = 2018      # first out-of-time test origin (final test window: origins 2018-2024)
# Development (training) years: origins <= DEV_LAST. Their two-year label windows closed by the end of 2018,
# before any test-period outcome. Feature preprocessing limits and the model specification are fitted on these years only.
DEV_LAST = TEST_FIRST - 2
VAL_ORIGINS = (2014, 2015, 2016)  # time-based CV folds inside the development years
LAST_ORIGIN = 2024     # origin 2024 -> window 2025-2026
SEED = 20261213
