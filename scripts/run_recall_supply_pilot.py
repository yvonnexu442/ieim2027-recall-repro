"""Frozen pilot (docs/recall_remedy_supply/PILOT_PROTOCOL.md): does a text-based supply
signal show a slow-start / catch-up completion signature in NHTSA recall quarterly reports?

    python scripts/run_recall_supply_pilot.py data/raw/nhtsa_recalls \
        outputs/recall_remedy_supply/pilot_results_v1.json

DATA_DIR must contain FLAT_RCL_Qrtly_Rpts.txt and FLAT_RCL_POST_2010.txt (see data/README.md).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

QCOLS = ["MFGTXT", "CAMPNO", "MFGCAMPNO", "RCLSUBJ", "ODATE", "ODATEEND", "RPTNO", "RPTQTR",
         "INVOLVED", "TTLREMEDIED", "TTLUNREACH", "TTLREMOVED", "SUBMDATE"]
RCOLS = ["RECORD_ID", "CAMPNO", "MAKETXT", "MODELTXT", "YEARTXT", "MFGCAMPNO", "COMPNAME",
         "MFGNAME", "BGMAN", "ENDMAN", "RCLTYPECD", "POTAFF", "ODATE", "INFLUENCED_BY", "MFGTXT",
         "RCDATE", "DATEA", "RPNO", "FMVSS", "DESC_DEFECT", "CONSEQUENCE_DEFECT",
         "CORRECTIVE_ACTION", "NOTES", "RCL_CMPT_ID", "F25_COMPONENT", "F26_COMPONENT_DESC",
         "F27_PART_NO", "F28_FLAG", "F29_FLAG"]
SUPPLY_RE = re.compile(
    r"INTERIM|NOT YET AVAILABLE|NOT CURRENTLY AVAILABLE|NOT AVAILABLE AT THIS TIME|"
    r"WHEN (?:THE )?(?:REMEDY PARTS|REMEDY|PARTS?) (?:BECOME|BECOMES|ARE|IS) AVAILABLE|"
    r"SECOND (?:NOTICE|NOTIFICATION|LETTER)|REMEDY (?:IS )?(?:STILL )?UNDER DEVELOPMENT|"
    r"REMEDY IS BEING DEVELOPED")
INTERIM_RE = re.compile(r"INTERIM")
QTR_RE = re.compile(r"^20(1[5-9]|2[0-6])-[1-4]$")


def load_quarterly(path):
    q = pd.read_csv(path, sep="\t", header=None, names=QCOLS, dtype=str, encoding="latin-1",
                    quoting=3)
    q = q[q["CAMPNO"].str[2] == "V"].copy()
    q["RPTQTR"] = q["RPTQTR"].str.strip()
    q = q[q["RPTQTR"].str.match(QTR_RE, na=False)]
    for c in ["RPTNO", "INVOLVED", "TTLREMEDIED"]:
        q[c] = pd.to_numeric(q[c], errors="coerce")
    q = q.dropna(subset=["RPTNO", "INVOLVED", "TTLREMEDIED"])
    q = q.sort_values("SUBMDATE").drop_duplicates(["CAMPNO", "RPTNO"], keep="last")
    return q


def campaign_curves(q, n_reports):
    w = q[q["RPTNO"].between(1, n_reports)]
    piv_r = w.pivot(index="CAMPNO", columns="RPTNO", values="TTLREMEDIED")
    piv_i = w.pivot(index="CAMPNO", columns="RPTNO", values="INVOLVED")
    full = piv_r.notna().sum(axis=1) == n_reports
    piv_r, piv_i = piv_r[full], piv_i[full]
    inv1 = piv_i[1]
    keep = inv1 >= 100
    comp = piv_r[keep].div(piv_i[keep].replace(0, np.nan))
    bad = (comp > 1.05).any(axis=1)
    out = pd.DataFrame({"INVOLVED": inv1[keep]})
    for j in range(1, n_reports + 1):
        out[f"C{j}"] = comp[j]
    return out[~bad], int(bad.sum()), int(full.sum()), int(keep.sum())


def load_campaigns(path):
    r = pd.read_csv(path, sep="\t", header=None, names=RCOLS, dtype=str, encoding="latin-1",
                    quoting=3)
    r["YEAR"] = pd.to_numeric(r["YEARTXT"], errors="coerce")
    r.loc[r["YEAR"] >= 9999, "YEAR"] = np.nan
    r["TXT"] = (r["CORRECTIVE_ACTION"].fillna("") + " " + r["NOTES"].fillna("")).str.upper()
    r["INFL"] = (r["COMPNAME"].fillna("") + " " + r["F25_COMPONENT"].fillna("") + " " +
                 r["F26_COMPONENT_DESC"].fillna("") + " " + r["DESC_DEFECT"].fillna("")).str.upper()
    r["COMPGRP"] = r["COMPNAME"].fillna("UNKNOWN").str.split(":").str[0].str.strip()

    def mode(s):
        s = s.dropna()
        return s.mode().iloc[0] if len(s) else "UNKNOWN"

    g = r.groupby("CAMPNO")
    c = pd.DataFrame({
        "MFGNAME": g["MFGNAME"].agg(mode),
        "RCDATE": g["RCDATE"].agg(lambda s: s.dropna().min() if s.notna().any() else None),
        "MY": g["YEAR"].median(),
        "COMPGRP": g["COMPGRP"].agg(mode),
        "TXT": g["TXT"].agg(lambda s: " ".join(sorted(set(s)))),
        "AIRBAG": g["COMPNAME"].agg(lambda s: s.fillna("").str.upper().str.contains("AIR BAGS").any()),
        "INFL": g["INFL"].agg(lambda s: s.str.contains("INFLATOR").any()),
        "F28": g["F28_FLAG"].agg(lambda s: int((s == "Yes").any())),
        "F29": g["F29_FLAG"].agg(lambda s: int((s == "Yes").any())),
    })
    c["RYEAR"] = pd.to_numeric(c["RCDATE"].str[:4], errors="coerce")
    c["AGE"] = c["RYEAR"] - c["MY"]
    c["S"] = c["TXT"].str.contains(SUPPLY_RE).astype(int)
    c["S_INTERIM"] = c["TXT"].str.contains(INTERIM_RE).astype(int)
    return c


def ols_cluster(y, X, groups):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    gidx = pd.factorize(groups)[0]
    G = gidx.max() + 1
    for g in range(G):
        m = gidx == g
        s = X[m].T @ u[m]
        meat += np.outer(s, s)
    n, k = X.shape
    adj = (G / (G - 1)) * ((n - 1) / (n - k))
    V = adj * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.diag(V)), G


def design(d):
    top_m = d["MFGNAME"].value_counts().index[:30]
    top_c = d["COMPGRP"].value_counts().index[:20]
    mf = np.where(d["MFGNAME"].isin(top_m), d["MFGNAME"], "OTHER")
    cg = np.where(d["COMPGRP"].isin(top_c), d["COMPGRP"], "OTHER")
    base = pd.DataFrame({"const": 1.0, "S": d["S"].astype(float), "AGE": d["AGE"],
                         "LOGINV": np.log(d["INVOLVED"]), "F28": d["F28"], "F29": d["F29"]},
                        index=d.index)
    fe = pd.get_dummies(pd.DataFrame({"yr": d["RYEAR"].astype(int).astype(str), "mf": mf, "cg": cg},
                                     index=d.index), drop_first=True, dtype=float)
    return pd.concat([base, fe], axis=1)


def fit(d, outcome, s_col="S"):
    dd = d.copy()
    dd["S"] = dd[s_col]
    X = design(dd)
    b, se, G = ols_cluster(dd[outcome], X, dd["MFGNAME"])
    j = list(X.columns).index("S")
    t = b[j] / se[j]
    return {"coef_S": float(b[j]), "se": float(se[j]), "p": float(2 * stats.t.sf(abs(t), G - 1)),
            "n": int(len(dd)), "clusters": int(G), "mean_outcome_S0": float(dd.loc[dd.S == 0, outcome].mean()),
            "mean_outcome_S1": float(dd.loc[dd.S == 1, outcome].mean())}


def build(q, camp, n_reports):
    cur, n_bad, n_full, n_inv = campaign_curves(q, n_reports)
    d = cur.join(camp, how="inner")
    n_link = len(d)
    d = d.dropna(subset=["AGE", "RYEAR"])
    d = d[d["AGE"].between(-2, 40)]
    d["E"] = np.where(d[f"C{n_reports}"] >= 0.01, d["C2"] / d[f"C{n_reports}"], np.nan)
    return d, {"campaigns_with_all_reports": n_full, "involved_ge_100": n_inv,
               "excluded_completion_gt_1.05": n_bad, "linked": n_link, "analytic": int(len(d))}


def decide(prev_n, prev_share, h1):
    if prev_n < 100 or prev_share < 0.03:
        return "NARROW (signal too sparse)"
    if h1["coef_S"] > 0 or h1["p"] >= 0.05:
        return "STOP"
    if h1["p"] < 0.01 and abs(h1["coef_S"]) >= 0.05:
        return "GO (feasibility)"
    return "NARROW (weak signature)"


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    q = load_quarterly(data / "FLAT_RCL_Qrtly_Rpts.txt")
    camp = load_campaigns(data / "FLAT_RCL_POST_2010.txt")
    d6, flow6 = build(q, camp, 6)
    dE = d6.dropna(subset=["E"])
    prev_n, prev_share = int(d6["S"].sum()), float(d6["S"].mean())
    res = {"sample_flow": flow6, "prevalence": {"flagged": prev_n, "share": prev_share},
           "H1_E": fit(dE, "E"), "H2_C2": fit(d6, "C2"), "H2_C6": fit(d6, "C6")}
    res["decision"] = decide(prev_n, prev_share, res["H1_E"])
    # robustness (not decisive)
    d8, flow8 = build(q, camp, 8)
    d8E = d8.dropna(subset=["E"])
    rob = {"reports_1_8": {"flow": flow8, "H1_E": fit(d8E, "E")}}
    noinf = dE[~(dE["AIRBAG"] & dE["INFL"])]
    rob["exclude_airbag_inflator"] = {"n_excluded": int(len(dE) - len(noinf)), "H1_E": fit(noinf, "E")}
    rob["interim_only"] = {"flagged": int(dE["S_INTERIM"].sum()), "H1_E": fit(dE, "E", "S_INTERIM")}
    res["robustness"] = rob
    res["descriptive"] = {
        "median_C2_C6_by_S": d6.groupby("S")[["C2", "C6"]].median().round(4).to_dict(),
        "median_age_by_S": d6.groupby("S")["AGE"].median().to_dict(),
        "flagged_by_pattern": {p: int(d6["TXT"].str.contains(p).sum()) for p in
                               ["INTERIM", "NOT YET AVAILABLE", "NOT CURRENTLY AVAILABLE",
                                "SECOND NOTI", "UNDER DEVELOPMENT"]},
    }
    out.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
