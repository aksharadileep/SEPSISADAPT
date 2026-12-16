#!/usr/bin/env python3
"""Supplementary structural smoke test; not the original 57-check audit."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SPLITS = ("train", "validation", "test")
REQUIRED = {"patient_id", "stay_id", "time_step", "action", "reward", "done"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    a = p.parse_args()
    root = Path(a.data_dir)
    failures = []
    for split in SPLITS:
        f = root / f"{split}_cql_corrected.parquet"
        if not f.exists():
            failures.append(f"{split}: missing {f.name}")
            continue
        df = pd.read_parquet(f)
        missing = sorted(REQUIRED - set(df.columns))
        if missing:
            failures.append(f"{split}: missing core columns {missing}")
            continue
        state_cols = [c for c in df.columns if c.startswith("state_")]
        next_cols = [c for c in df.columns if c.startswith("next_state_")]
        if len(state_cols) != 79 or len(next_cols) != 79:
            failures.append(
                f"{split}: expected 79 state_ and 79 next_state_ columns; "
                f"found {len(state_cols)} and {len(next_cols)}"
            )
        if not np.isfinite(pd.to_numeric(df["reward"], errors="coerce")).all():
            failures.append(f"{split}: reward contains NaN or infinity")
        if df.duplicated(["stay_id", "time_step"]).any():
            failures.append(f"{split}: duplicate (stay_id, time_step)")
        print(f"[{'FAIL' if failures else 'INFO'}] {split}: rows={len(df):,}, "
              f"state_features={len(state_cols)}, next_state_features={len(next_cols)}")
    if failures:
        print("\nSmoke test failures:")
        for item in failures:
            print("-", item)
        raise SystemExit(1)
    print("\nSupplementary structural smoke test passed.")
    print("This does not replace the original audit or clinical validation.")

if __name__ == "__main__":
    main()
