"""Download every raw file (idempotent) and write data/raw/SOURCES.md with URL, date, sha256."""
import hashlib, subprocess, datetime, json
from config import RAW, HCRIS_YEARS, SAHIE_YEARS

TODAY = "2026-12-13"
HCRIS = "https://downloads.cms.gov/FILES/HCRIS/HOSP10FY{y}.zip"
items = []  # (relative path, url, description)
for y in HCRIS_YEARS:
    items.append((f"hcris/HOSP10FY{y}.zip", HCRIS.format(y=y), f"CMS HCRIS hospital cost reports, Form CMS-2552-10, file year {y}"))
items += [
 ("closures.xlsx", "https://www.shepscenter.unc.edu/download/11619/", "UNC Sheps Center rural hospital closures and conversions list (Rural Hospital Closure Data for Download, updated 11/06/2026)"),
 ("reh_conversions.xlsx", "https://www.shepscenter.unc.edu/download/26311/", "UNC Sheps Center Rural Emergency Hospital conversions list (Rural Emergency Hospital Data for Download, updated 9/16/2026)"),
 ("pos/POS_Hospital_and_other_Q3_2026.csv", "https://data.cms.gov/sites/default/files/2026-10/e5a8afbb-a1f4-4d3b-bdb9-3968e194da0e/Hospital_and_other.DATA.Q3_2026.csv", "CMS Provider of Services file, hospital and other, Q3 2026"),
 ("pos/POS_OTHER_DEC16.csv", "https://data.cms.gov/sites/default/files/2021-01/POS_OTHER_DEC16.csv", "CMS Provider of Services file, December 2016"),
 ("context/RUCA2020_zip.csv", "https://www.ers.usda.gov/media/5444/2020-rural-urban-commuting-area-codes-zip-codes.csv", "USDA ERS 2020 Rural-Urban Commuting Area codes by ZIP"),
 ("context/co-est2019-alldata.csv", "https://www2.census.gov/programs-surveys/popest/datasets/2010-2019/counties/totals/co-est2019-alldata.csv", "Census county population estimates 2010-2019"),
 ("context/co-est2024-alldata.csv", "https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/totals/co-est2024-alldata.csv", "Census county population estimates 2020-2024"),
 ("doc/hospital2010-documentation.zip", "https://www.cms.gov/files/zip/hospital2010-documentation.zip", "CMS HCRIS hospital 2010 form documentation"),
]
for y in SAHIE_YEARS:
    items.append((f"context/sahie/sahie-{y}-csv.zip", f"https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-{y}-csv.zip", f"Census SAHIE county health insurance estimates {y}"))

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

rows = []
for rel, url, desc in items:
    p = RAW / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.stat().st_size == 0:
        subprocess.run(["curl", "-sL", "-m", "900", "-o", str(p), url], check=True)
    rows.append((rel, url, desc, p.stat().st_size, sha(p)))

manual = RAW / "context" / "medicaid_expansion_kff.csv"
rows.append(("context/medicaid_expansion_kff.csv",
  "https://www.kff.org/affordable-care-act/state-indicator/state-activity-around-expanding-medicaid-under-the-affordable-care-act/",
  "KFF status and implementation date of state Medicaid expansion (table transcribed by hand from the page, retrieved 2026-12-13)",
  manual.stat().st_size, sha(manual)))

with open(RAW / "SOURCES.md", "w") as f:
    f.write("# Raw data sources\n\nRetrieval date for all files: " + TODAY + ". All are public, no login. SHA-256 is of the file as stored in data/raw.\n\n")
    f.write("| File | Description | URL | Bytes | SHA-256 |\n|---|---|---|---|---|\n")
    for rel, url, desc, n, h in rows:
        f.write(f"| {rel} | {desc} | {url} | {n} | {h} |\n")
    f.write("\nNotes\n- The Sheps list has no CMS Certification Number; it is matched to CCNs by name, state and ZIP (see code/03_build_panel.py).\n- FY2025 HCRIS file is partial (reports are still arriving).\n- The Census API now requires a key, so SAHIE and population-estimate bulk files are used instead (no signup).\n")
print("downloads ok", len(rows))
