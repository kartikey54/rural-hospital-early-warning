"""Stream HCRIS NMRC files, keep only the cells we need, pivot to one row per cost report."""
import zipfile, io
import pandas as pd
from multiprocessing import Pool
from config import RAW, CLEAN, HCRIS_YEARS

RPT_COLS = ["RPT_REC_NUM","PRVDR_CTRL_TYPE_CD","PRVDR_NUM","NPI","RPT_STUS_CD","FY_BGN_DT","FY_END_DT","PROC_DT",
            "INITL_RPT_SW","LAST_RPT_SW","TRNSMTL_NUM","FI_NUM","ADR_VNDR_CD","FI_CREAT_DT","UTIL_CD","NPR_DT","SPEC_IND","FI_RCPT_DT"]

# (worksheet, line, column) -> name.  Lines are x100 in the file (line 1 = 00100).
CELLS = {}
for ln in list(range(100, 6100, 100)):
    CELLS[("G000000", f"{ln:05d}", "00100")] = f"G_L{ln//100}"
for ln in (2800,):
    for c, nm in (("00100", "ip"), ("00200", "op"), ("00300", "tot")):
        CELLS[("G200000", f"{ln:05d}", c)] = f"G2_L{ln//100}_{nm}"
for ln in list(range(100, 3000, 100)) + [2450]:
    CELLS[("G300000", f"{ln:05d}", "00100")] = f"G3_L{ln/100:g}"
for c, nm in (("00200","beds"),("00300","bed_days"),("00600","days_mcare"),("00700","days_mcaid"),("00800","days_total"),
              ("01300","disch_mcare"),("01400","disch_mcaid"),("01500","disch_total"),("01000","fte")):
    CELLS[("S300001", "01400", c)] = f"S3_{nm}"
WKS = {k[0] for k in CELLS}

def one(year):
    z = zipfile.ZipFile(RAW / "hcris" / f"HOSP10FY{year}.zip")
    name = [n for n in z.namelist() if n.endswith("_nmrc.csv")][0]
    out = []
    with z.open(name) as f:
        for ch in pd.read_csv(f, header=None, names=["rec","wk","line","col","val"], dtype=str, chunksize=2_000_000):
            ch = ch[ch.wk.isin(WKS)]
            if ch.empty:
                continue
            key = list(zip(ch.wk, ch.line, ch.col))
            nm = pd.Series([CELLS.get(k) for k in key], index=ch.index)
            ch = ch.assign(name=nm).dropna(subset=["name"])
            out.append(ch[["rec","name","val"]])
    nm = pd.concat(out)
    nm["val"] = pd.to_numeric(nm["val"], errors="coerce")
    nm = nm.groupby(["rec","name"], as_index=False)["val"].last()
    wide = nm.pivot(index="rec", columns="name", values="val").reset_index()
    rname = [n for n in z.namelist() if n.endswith("_rpt.csv")][0]
    with z.open(rname) as f:
        rpt = pd.read_csv(f, header=None, names=RPT_COLS, dtype=str)
    wide["rec"] = wide["rec"].astype(str)
    rpt["rec"] = rpt["RPT_REC_NUM"].astype(str)
    df = rpt.merge(wide, on="rec", how="left")
    df["file_year"] = year
    return df

if __name__ == "__main__":
    with Pool(6) as p:
        parts = p.map(one, HCRIS_YEARS)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(CLEAN / "hcris_reports_raw.parquet", index=False)
    print(df.shape, df.RPT_STUS_CD.value_counts().to_dict())
