import re
import pandas as pd
from difflib import SequenceMatcher
from config import RAW

STOP = {"HOSPITAL","HOSPITALS","MEDICAL","CENTER","CENTRE","MEMORIAL","COMMUNITY","REGIONAL","HEALTH","HEALTHCARE","CARE","INC","OF","THE","AND","SYSTEM","CAMPUS","CRITICAL","ACCESS","DISTRICT","COUNTY","CLINIC","SERVICES","LLC"}

def norm(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper().replace("ST.", "SAINT").replace("ST ", "SAINT "))
    return " ".join(w for w in s.split() if w not in STOP)

def load_pos():
    cols = ["PRVDR_NUM","FAC_NAME","CITY_NAME","STATE_CD","ZIP_CD","ST_ADR","PRVDR_CTGRY_SBTYP_CD","PGM_TRMNTN_CD","TRMNTN_EXPRTN_DT",
            "GNRL_CNTL_TYPE_CD","BED_CNT","CBSA_URBN_RRL_IND","FIPS_STATE_CD","FIPS_CNTY_CD","CRTFCTN_DT","ORGNL_PRTCPTN_DT","GNRL_FAC_TYPE_CD"]
    a = pd.read_csv(RAW/"pos"/"POS_Hospital_and_other_Q3_2026.csv", dtype=str, encoding="latin1", usecols=cols)
    a["pos_src"] = "2026Q3"
    b = pd.read_csv(RAW/"pos"/"POS_OTHER_DEC16.csv", dtype=str, encoding="latin1", usecols=cols)
    b = b[b.PRVDR_NUM.str[2:3].isin(list("0123456789"))]
    b["pos_src"] = "2016Q4"
    # hospital CCNs only: 6 digits, third char 0 (short term, psych, etc), 1 (CAH 1300-1399 etc.)
    pos = pd.concat([a, b[~b.PRVDR_NUM.isin(a.PRVDR_NUM)]], ignore_index=True)
    pos = pos[pos.PRVDR_NUM.str.match(r"^\d{6}$")]
    pos["zip5"] = pos.ZIP_CD.str[:5]
    pos["suffix"] = pos.PRVDR_NUM.str[2:].astype(int)
    pos["is_cah"] = pos.suffix.between(1300, 1399)
    # REH facilities (subtype 28) receive new CCNs after conversion; they are the outcome, not at-risk hospitals
    pos["is_acute"] = (pos.suffix.between(1, 879) | pos.is_cah) & (pos.PRVDR_CTGRY_SBTYP_CD != "28")
    pos["bed_cnt"] = pd.to_numeric(pos.BED_CNT, errors="coerce")
    pos["term_dt"] = pd.to_datetime(pos.TRMNTN_EXPRTN_DT, format="%Y%m%d", errors="coerce")
    pos["nname"] = pos.FAC_NAME.map(norm)
    return pos
