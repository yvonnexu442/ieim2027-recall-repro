"""Verify the frozen ranking comparison and optionally rebuild the main association."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_recall_confounding as confounding

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def verify_capture():
    directory = RESULTS / "decision_support_extension_v1"
    predictions = pd.read_csv(directory / "test_predictions.csv")
    summary = pd.read_csv(directory / "capacity_summary.csv")
    workload = predictions.observed_unrepaired_nonnegative.to_numpy()
    for row in summary.itertuples():
        k = math.ceil(len(predictions) * float(str(row.capacity).removesuffix("pct")) / 100)
        indexes = np.argsort(-predictions[f"score_{row.ranking}"].to_numpy(), kind="stable")[:k]
        np.testing.assert_allclose(workload[indexes].sum() / workload.sum(), row.capture, atol=1e-12)
    print(f"Verified {len(summary)} capture values across {len(predictions)} campaigns.")


def verify_association(raw):
    hashes = dict(line.split()[::-1] for line in (ROOT / "data/SHA256SUMS").read_text().splitlines())
    for name in ("FLAT_RCL_POST_2010.txt", "FLAT_RCL_Qrtly_Rpts.txt"):
        with (raw / name).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != hashes[name]:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    frame = confounding.build(raw, RESULTS)
    expected = json.loads((RESULTS / "confounding_results_v1.json").read_text())
    assert (len(frame), int(frame.S.sum())) == (expected["n_all"], expected["n_flagged"])
    design = confounding.m1_design(frame, age_bins=True, full_fe=True, remedy=True)
    fit = confounding.delay.fit_custom(frame.A, design, frame.MFGNAME, "S")
    for key in ("coef", "se"):
        np.testing.assert_allclose(fit[key], expected["M1"]["C4"][key], atol=1e-8)
    print(f"Verified main association ({len(frame)} campaigns): {fit['coef']:.5f}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path)
    args = parser.parse_args()
    verify_capture()
    if args.raw is not None:
        verify_association(args.raw)
