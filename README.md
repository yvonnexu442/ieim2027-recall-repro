# Vehicle Recall Remedy Readiness

Replication materials for IEIM 2027 paper M4029, *From Remedy Readiness to Performance Measurement and Decision Support in Vehicle Recalls*.

## Quick start

Use Python 3.11 and run the commands from the repository root.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify.py
```

This checks workload capture for all six rankings at 1%, 5%, 10%, and 20% capacity by rescoring the archived holdout predictions. It uses exposure-scaled unresolved workload and stable descending ranking with the review count rounded up.

## Reconstruct the main association

Obtain the October 31, 2026 campaign and quarterly-report snapshots from your archived inputs or request that snapshot from the data source. The [NHTSA downloads page](https://www.nhtsa.gov/nhtsa-datasets-and-apis) distributes changing snapshots. Use the checksums in `data/SHA256SUMS` to identify the exact files. Place the two extracted text files in one directory.

```sh
python scripts/verify.py --raw /path/to/nhtsa-snapshot
```

This verifies input checksums, rebuilds the aligned cohort using the archived remedy-start extraction, and checks the main adjusted association. To rerun the rule extraction separately, use `python scripts/run_recall_delay_analysis.py /path/to/nhtsa-snapshot /path/to/new-output --v2`.

The release covers the main association and holdout ranking comparison. Rescoring uses frozen predictions. The selected LLM audit is reported at aggregate level and requires no API calls for the included checks.

## License

The source code is licensed under MIT. Raw NHTSA files and narrative excerpts are outside the code license. The `results/` directory contains derived numerical outputs, including aggregate reviewer-response analyses and LLM audit counts.
