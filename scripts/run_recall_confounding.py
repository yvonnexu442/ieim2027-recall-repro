"""Frozen confounding checks (docs/recall_remedy_supply/CONFOUNDING_PROTOCOL.md).

    python scripts/run_recall_confounding.py data/raw/nhtsa_recalls outputs/recall_remedy_supply

Requires remedy_delay_extraction_v2.csv in the output directory (from
run_recall_delay_analysis.py --v2). Writes confounding_results_v1.json.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_here = Path(__file__).parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _here / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pilot = _load("pilot", "run_recall_supply_pilot.py")
delay = _load("delay", "run_recall_delay_analysis.py")

REMEDY = {
    "R_SOFT": r"SOFTWARE|REPROGRAM|OVER-THE-AIR|\bOTA\b|FLASH",
    "R_REPL": r"REPLACE",
    "R_INSP": r"INSPECT",
    "R_REPAIR": r"REPAIR|MODIFY|INSTALL|ADJUST|RETORQUE|TIGHTEN",
}
AGE_BINS = [-np.inf, 0, 1, 2, 4, 7, 10, np.inf]
AGE_LABELS = ["le0", "1", "2", "3-4", "5-7", "8-10", "11+"]


def build(data, outdir, h=4):
    q = pilot.load_quarterly(data / "FLAT_RCL_Qrtly_Rpts.txt")
    camp = pilot.load_campaigns(data / "FLAT_RCL_POST_2010.txt")
    r1 = q[q["RPTNO"] == 1].set_index("CAMPNO")
    base = camp.join(r1[["INVOLVED", "ODATE"]], how="inner")
    base = base[base["INVOLVED"] >= 100].dropna(subset=["AGE", "RYEAR"])
    base = base[base["AGE"].between(-2, 40)].copy()
    ex = pd.read_csv(outdir / "remedy_delay_extraction_v2.csv", index_col=0)
    starts = {}
    for c in base.index:
        if base.loc[c, "S"] == 1:
            if c in ex.index and bool(ex.loc[c, "valid"]):
                starts[c] = pd.Timestamp(ex.loc[c, "start_date"])
        else:
            od = pd.to_datetime(base.loc[c, "ODATE"], format="%Y%m%d", errors="coerce")
            if not pd.isna(od):
                starts[c] = od
    a = delay.aligned_completion(q, starts, h)
    d = base.join(a.rename("A"), how="inner")
    d = d[d["A"] <= 1.05].copy()
    d["D"] = 0.0
    vd = ex.loc[ex["valid"], "D"].astype(float)
    d.loc[d.index.intersection(vd.index), "D"] = vd
    for k, rx in REMEDY.items():
        d[k] = d["TXT"].str.contains(rx, regex=True).astype(float)
    d["AGEBIN"] = pd.cut(d["AGE"], AGE_BINS, labels=AGE_LABELS).astype(str)
    return d


def m1_design(d, age_bins=False, full_fe=False, remedy=False):
    if full_fe:
        mf, cg = d["MFGNAME"], d["COMPGRP"]
    else:
        top_m = d["MFGNAME"].value_counts().index[:30]
        top_c = d["COMPGRP"].value_counts().index[:20]
        mf = np.where(d["MFGNAME"].isin(top_m), d["MFGNAME"], "OTHER")
        cg = np.where(d["COMPGRP"].isin(top_c), d["COMPGRP"], "OTHER")
    cols = {"const": 1.0, "S": d["S"].astype(float), "LOGINV": np.log(d["INVOLVED"]),
            "F28": d["F28"], "F29": d["F29"]}
    if not age_bins:
        cols["AGE"] = d["AGE"]
    base = pd.DataFrame(cols, index=d.index)
    fe_src = {"yr": d["RYEAR"].astype(int).astype(str), "mf": mf, "cg": cg}
    if age_bins:
        fe_src["age"] = d["AGEBIN"]
    fe = pd.get_dummies(pd.DataFrame(fe_src, index=d.index), drop_first=True, dtype=float)
    parts = [base, fe]
    if remedy:
        parts.append(d[list(REMEDY)])
    return pd.concat(parts, axis=1)


def m2_design(f, age_bins=False, full_fe=False, remedy=False):
    cols = {"const": 1.0, "LOGD": np.log1p(f["D"] / 30.0), "LOGINV": np.log(f["INVOLVED"])}
    if not age_bins:
        cols["AGE"] = f["AGE"]
    base = pd.DataFrame(cols, index=f.index)
    fe_src = {"yr": f["RYEAR"].astype(int).astype(str)}
    if age_bins:
        fe_src["age"] = f["AGEBIN"]
    if full_fe:
        fe_src["mf"] = f["MFGNAME"]
    fe = pd.get_dummies(pd.DataFrame(fe_src, index=f.index), drop_first=True, dtype=float)
    parts = [base, fe]
    if remedy:
        parts.append(f[list(REMEDY)])
    return pd.concat(parts, axis=1)


def wls_cluster(y, X, w, groups, name):
    sw = np.sqrt(np.asarray(w, float))
    Xw = X.mul(sw, axis=0)
    yw = np.asarray(y, float) * sw
    return delay.fit_custom(pd.Series(yw, index=X.index), Xw, groups, name)


def cem_weights(d):
    top_c = d["COMPGRP"].value_counts().index[:20]
    cg = np.where(d["COMPGRP"].isin(top_c), d["COMPGRP"], "OTHER")
    tert = pd.qcut(np.log(d["INVOLVED"]), 3, labels=False, duplicates="drop")
    stratum = (pd.Series(cg, index=d.index) + "|" + d["RYEAR"].astype(int).astype(str) + "|" +
               d["AGEBIN"] + "|" + tert.astype(str) + "|" + d["R_REPL"].astype(int).astype(str))
    t = d["S"] == 1
    n_t = stratum[t].value_counts()
    n_c = stratum[~t].value_counts()
    ok = n_t.index.intersection(n_c.index)
    keep = stratum.isin(ok)
    w = pd.Series(0.0, index=d.index)
    w[t & keep] = 1.0
    tot_t, tot_c = n_t[ok].sum(), n_c[ok].sum()
    ctrl = ~t & keep
    w[ctrl] = (stratum[ctrl].map(n_t) / stratum[ctrl].map(n_c)) * (tot_c / tot_t)
    return w, int((t & keep).sum()), int(t.sum()), int(ctrl.sum())


def main():
    data, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    d = build(data, outdir)
    f = d[d["S"] == 1].copy()
    res = {"n_all": int(len(d)), "n_flagged": int(len(f)),
           "remedy_share_by_S": d.groupby("S")[list(REMEDY)].mean().round(3).to_dict()}
    specs = {"baseline": {}, "C1": {"age_bins": True}, "C2": {"full_fe": True},
             "C3": {"remedy": True}, "C4": {"age_bins": True, "full_fe": True, "remedy": True}}
    res["M1"], res["M2"] = {}, {}
    for k, kw in specs.items():
        res["M1"][k] = delay.fit_custom(d["A"], m1_design(d, **kw), d["MFGNAME"], "S")
        res["M2"][k] = delay.fit_custom(f["A"], m2_design(f, **kw), f["MFGNAME"], "LOGD")
    w, n_t_m, n_t, n_c_m = cem_weights(d)
    dm = d[w > 0]
    Xm = m1_design(dm, age_bins=True, full_fe=True, remedy=True)
    res["M1"]["C5"] = wls_cluster(dm["A"], Xm, w[w > 0], dm["MFGNAME"], "S") | {
        "flagged_matched": n_t_m, "flagged_total": n_t, "controls_matched": n_c_m}

    m1_pass = sum(r["coef"] < 0 and r["p"] < 0.05 and abs(r["coef"]) >= 0.025
                  for k, r in res["M1"].items() if k != "baseline")
    m2_pass = sum(r["coef"] < 0 and r["p"] < 0.10
                  for k, r in res["M2"].items() if k != "baseline")
    c1, c2 = m1_pass >= 4, m2_pass >= 3
    res["passes"] = {"M1_checks_passed_of_5": m1_pass, "M2_checks_passed_of_4": m2_pass}
    res["decision"] = ("ROBUST" if c1 and c2 else "PARTLY ROBUST" if (c1 or c2) else "FRAGILE")
    (outdir / "confounding_results_v1.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
