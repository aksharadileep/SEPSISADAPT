#!/usr/bin/env python3
"""Create the audited 12-action CQL mapping from the stored 5x5 source bins.

This is an adapter only. It does not infer new treatment amounts, alter rewards,
change rows, or overwrite the source `action` column. The mapping is the one
verified against the supplied CQL-ready/handoff audit:
  fluid bins 0,1 -> level 0; 2 -> 1; 3 -> 2; 4 -> 3
  vaso bins 0 -> level 0; 1,2 -> 1; 3,4 -> 2
  CQL action = fluid_level * 3 + vaso_level

Run on a COPY of the handoff split folders. Requires pandas + pyarrow.
"""
from pathlib import Path
import argparse
import pandas as pd

FLUID_MAP = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}
VASO_MAP = {0: 0, 1: 1, 2: 1, 3: 2, 4: 2}
SPLITS = ("train", "validation", "test")


def transform_file(src: Path, dst: Path) -> dict:
    df = pd.read_parquet(src)
    required = {"action_fluid_bin", "action_vaso_bin"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{src}: missing source bin columns: {sorted(missing)}")
    fb = pd.to_numeric(df["action_fluid_bin"], errors="raise")
    vb = pd.to_numeric(df["action_vaso_bin"], errors="raise")
    if not fb.isin(FLUID_MAP).all() or not vb.isin(VASO_MAP).all():
        raise ValueError(f"{src}: bins outside documented 0..4 range")
    out = df.copy()
    out["fluid_level_cql"] = fb.map(FLUID_MAP).astype("int8")
    out["vaso_level_cql"] = vb.map(VASO_MAP).astype("int8")
    out["action_cql12"] = (out["fluid_level_cql"] * 3 + out["vaso_level_cql"]).astype("int8")
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dst, index=False)
    return {"file": str(src), "rows": len(df), "actions": sorted(map(int, out.action_cql12.unique()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="handoff root containing train/validation/test folders")
    ap.add_argument("--output", required=True, help="new output root; input is never overwritten")
    args = ap.parse_args()
    src_root, dst_root = Path(args.input), Path(args.output)
    reports = []
    for split in SPLITS:
        files = sorted((src_root / split).glob("batch_*.parquet"))
        if not files:
            raise FileNotFoundError(f"No batch_*.parquet files in {src_root / split}")
        for src in files:
            reports.append(transform_file(src, dst_root / split / src.name))
    pd.DataFrame(reports).to_csv(dst_root / "action_mapping_report.csv", index=False)
    print(f"Wrote {len(reports)} mapped batch files to {dst_root}")
    print("Original action columns were preserved; use action_cql12 only after confirming schema compatibility.")

if __name__ == "__main__":
    main()
