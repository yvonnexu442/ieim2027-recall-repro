"""Frozen remedy-delay analysis (docs/recall_remedy_supply/DELAY_PROTOCOL.md).

    python scripts/run_recall_delay_analysis.py data/raw/nhtsa_recalls \
        outputs/recall_remedy_supply

    python scripts/run_recall_delay_analysis.py data/raw/nhtsa_recalls \
        outputs/recall_remedy_supply --v2

Writes delay_results_{v}.json, remedy_delay_extraction_{v}.csv and delay_audit_{v}.txt,
with v = v1 (frozen protocol) or v2 (addendum v2: same-sentence interim date and an
agreement-gated quarterly ODATE fallback for the remedy start).
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_spec = importlib.util.spec_from_file_location(
    "pilot", Path(__file__).with_name("run_recall_supply_pilot.py"))
pilot = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pilot)

MONTHS = {"JANUARY": 1, "FEBRUARY": 2, "MARCH": 3, "APRIL": 4, "MAY": 5, "JUNE": 6, "JULY": 7,
          "AUGUST": 8, "SEPTEMBER": 9, "OCTOBER": 10, "NOVEMBER": 11, "DECEMBER": 12,
          "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "JUN": 6, "JUL": 7, "AUG": 8, "SEP": 9,
          "SEPT": 9, "OCT": 10, "NOV": 11, "DEC": 12}
MON = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_RES = [
    re.compile(rf"\b({MON})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b"),
    re.compile(rf"\b({MON})\.?\s+(\d{{4}})\b"),
    re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"),
]
START_RE = re.compile(r"RECALL BEGAN|RECALL IS EXPECTED TO BEGIN|RECALL WILL BEGIN|"
                      r"OWNER NOTIFICATION LETTERS WERE MAILED|"
                      r"OWNER NOTIFICATION LETTERS ARE EXPECTED TO BE MAILED")


def find_dates(text, lo, hi):
    lo, hi = max(lo, 0), min(hi, len(text))
    seg = text[lo:hi]
    out, taken = [], []
    for k, rx in enumerate(DATE_RES):
        for m in rx.finditer(seg):
            s, e = m.start() + lo, m.end() + lo
            if any(s < te and e > ts for ts, te in taken):
                continue
            try:
                if k == 0:
                    d = pd.Timestamp(int(m.group(3)), MONTHS[m.group(1)], int(m.group(2)))
                elif k == 1:
                    d = pd.Timestamp(int(m.group(2)), MONTHS[m.group(1)], 15)
                else:
                    d = pd.Timestamp(int(m.group(3)), int(m.group(1)), int(m.group(2)))
            except (ValueError, KeyError):
                continue
            taken.append((s, e))
            out.append((s, d))
    return sorted(out)


def sentence_bounds(text, i):
    lo = text.rfind(". ", 0, i)
    hi = text.find(". ", i)
    return (0 if lo < 0 else lo + 2), (len(text) if hi < 0 else hi)


def extract(text, v2=False):
    res = {"interim_date": None, "start_date": None, "interim_pos": None, "start_pos": None}
    i = text.find("INTERIM")
    if i >= 0:
        cands = find_dates(text, i - 120, i + 200)
        if v2:
            slo, shi = sentence_bounds(text, i)
            cands = [c for c in cands if slo <= c[0] < shi]
        if cands:
            pos, d = min(cands, key=lambda c: abs(c[0] - i))
            res["interim_date"], res["interim_pos"] = d, pos
    for m in START_RE.finditer(text):
        if "INTERIM" in text[max(0, m.start() - 25):m.start()]:
            continue
        cands = find_dates(text, m.end(), m.end() + 80)
        if cands:
            res["start_date"], res["start_pos"] = cands[0][1], cands[0][0]
            break
    return res


def qidx(ts):
    return ts.year * 4 + (ts.month - 1) // 3


def qstr_idx(s):
    y, q = s.split("-")
    return int(y) * 4 + int(q) - 1


def aligned_completion(q, starts, h):
    qq = q.copy()
    qq["QI"] = qq["RPTQTR"].map(qstr_idx)
    qq = qq.set_index(["CAMPNO", "QI"])
    out = {}
    for camp, st in starts.items():
        key = (camp, qidx(st) + h)
        if key in qq.index:
            row = qq.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]
            if row["INVOLVED"] > 0:
                out[camp] = row["TTLREMEDIED"] / row["INVOLVED"]
    return pd.Series(out, dtype=float)


def fit_custom(y, X, groups, name):
    b, se, G = pilot.ols_cluster(y, X, groups)
    j = list(X.columns).index(name)
    t = b[j] / se[j]
    return {"coef": float(b[j]), "se": float(se[j]), "p": float(2 * stats.t.sf(abs(t), G - 1)),
            "n": int(len(y)), "clusters": int(G)}


def main():
    data, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    v2 = "--v2" in sys.argv[3:]
    tag = "v2" if v2 else "v1"
    outdir.mkdir(parents=True, exist_ok=True)
    q = pilot.load_quarterly(data / "FLAT_RCL_Qrtly_Rpts.txt")
    camp = pilot.load_campaigns(data / "FLAT_RCL_POST_2010.txt")
    r1 = q[q["RPTNO"] == 1].set_index("CAMPNO")
    base = camp.join(r1[["INVOLVED", "ODATE"]], how="inner")
    base = base[(base["INVOLVED"] >= 100)].dropna(subset=["AGE", "RYEAR"])
    base = base[base["AGE"].between(-2, 40)].copy()

    flagged = base[base["S"] == 1]
    ex = pd.DataFrame({c: extract(t, v2) for c, t in flagged["TXT"].items()}).T
    ex["start_source"] = np.where(ex["start_date"].notna(), "text", "none")
    agreement = None
    if v2:
        od = pd.to_datetime(base.loc[ex.index, "ODATE"], format="%Y%m%d", errors="coerce")
        ts = pd.to_datetime(ex["start_date"])
        ti = pd.to_datetime(ex["interim_date"])
        txt_valid = ((ts - ti).dt.days).between(1, 730)
        agreement = float(((od - ts).dt.days.abs() <= 14)[txt_valid].mean())
        if agreement >= 0.90:
            fill = ex["start_date"].isna() & od.notna()
            ex.loc[fill, "start_date"] = od[fill]
            ex.loc[fill, "start_source"] = "quarterly_ODATE"
    ex["D"] = (pd.to_datetime(ex["start_date"]) - pd.to_datetime(ex["interim_date"])).dt.days
    ex["valid"] = ex["D"].between(1, 730)
    coverage = float(ex["valid"].mean())

    rng = np.random.default_rng(11)
    pick = rng.choice(len(ex), min(20, len(ex)), replace=False)
    lines = []
    for k in pick:
        c = ex.index[k]
        t = flagged.loc[c, "TXT"]
        row = ex.loc[c]
        snips = []
        for p in [row["interim_pos"], row["start_pos"]]:
            if p is not None and not pd.isna(p):
                snips.append(t[max(0, int(p) - 100):int(p) + 40])
        lines.append(f"{c} | interim={row['interim_date']} start={row['start_date']} D={row['D']}"
                     f"\n   " + "\n   ".join(snips) + "\n")
    (outdir / f"delay_audit_{tag}.txt").write_text("\n".join(lines))

    starts = {}
    for c in base.index:
        if base.loc[c, "S"] == 1:
            if c in ex.index and bool(ex.loc[c, "valid"]):
                starts[c] = pd.Timestamp(ex.loc[c, "start_date"])
        else:
            od = pd.to_datetime(base.loc[c, "ODATE"], format="%Y%m%d", errors="coerce")
            if not pd.isna(od):
                starts[c] = od
    res = {"extraction": {"flagged": int(len(ex)), "valid_D": int(ex["valid"].sum()),
                          "coverage": coverage,
                          "interim_found": int(ex["interim_date"].notna().sum()),
                          "start_found": int(ex["start_date"].notna().sum()),
                          "D_median_days": float(ex.loc[ex["valid"], "D"].median()),
                          "D_quartiles": ex.loc[ex["valid"], "D"].quantile([.25, .75]).tolist(),
                          "odate_agreement_14d": agreement,
                          "start_source_valid": ex.loc[ex["valid"], "start_source"]
                          .value_counts().to_dict()}}
    for h in (4, 6):
        a = aligned_completion(q, starts, h)
        d = base.join(a.rename("A"), how="inner")
        d = d[d["A"] <= 1.05].copy()
        d["D"] = 0.0
        vd = ex.loc[ex["valid"], "D"].astype(float)
        d.loc[d.index.intersection(vd.index), "D"] = vd
        X = pilot.design(d)
        m1 = fit_custom(d["A"], X, d["MFGNAME"], "S")
        m1["mean_S0"], m1["mean_S1"] = float(d.loc[d.S == 0, "A"].mean()), float(
            d.loc[d.S == 1, "A"].mean())
        f = d[d["S"] == 1].copy()
        f["LOGD"] = np.log1p(f["D"] / 30.0)
        X2 = pd.concat([pd.DataFrame({"const": 1.0, "LOGD": f["LOGD"], "AGE": f["AGE"],
                                      "LOGINV": np.log(f["INVOLVED"])}, index=f.index),
                        pd.get_dummies(f["RYEAR"].astype(int).astype(str), prefix="yr",
                                       drop_first=True, dtype=float)], axis=1)
        m2 = fit_custom(f["A"], X2, f["MFGNAME"], "LOGD")
        dd = d.copy()
        dd["B1"] = ((dd.S == 1) & (dd.D <= 90)).astype(float)
        dd["B2"] = ((dd.S == 1) & (dd.D > 90) & (dd.D <= 180)).astype(float)
        dd["B3"] = ((dd.S == 1) & (dd.D > 180)).astype(float)
        X3 = pilot.design(dd).drop(columns=["S"])
        X3 = pd.concat([X3, dd[["B1", "B2", "B3"]]], axis=1)
        m3 = {b: fit_custom(dd["A"], X3, dd["MFGNAME"], b) | {"n_bin": int(dd[b].sum())}
              for b in ["B1", "B2", "B3"]}
        res[f"h{h}"] = {"M1": m1, "M2": m2, "M3": m3, "n_S1": int(d["S"].sum())}

    m1, m2 = res["h4"]["M1"], res["h4"]["M2"]
    if coverage < 0.60:
        dec = "NARROW (extraction fails: coverage)"
    elif (m1["coef"] < 0 and m1["p"] < 0.01 and abs(m1["coef"]) >= 0.02) or (
            m2["coef"] < 0 and m2["p"] < 0.05):
        dec = "PERSISTENT SHORTFALL CONFIRMED (pending audit >= 18/20)"
    else:
        dec = "DELAY ONLY"
    res["decision"] = dec
    ex_out = ex[["interim_date", "start_date", "start_source", "D", "valid"]].copy()
    ex_out.index.name = "CAMPNO"
    ex_out.to_csv(outdir / f"remedy_delay_extraction_{tag}.csv")
    (outdir / f"delay_results_{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
