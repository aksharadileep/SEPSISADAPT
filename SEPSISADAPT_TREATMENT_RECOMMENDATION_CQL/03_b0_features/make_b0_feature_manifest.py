#!/usr/bin/env python3
"""Create a B0 feature-name manifest; does not read or modify patient datasets."""
import argparse
import json
from pathlib import Path

EXCLUDE = {
    "hours_since_onset",
    "diabetes",
    "heart_failure",
    "chronic_kidney_disease",
    "chronic_liver_disease",
    "cancer",
    "immunosuppression",
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preprocessor", required=True)
    p.add_argument("--out", default="b0_feature_manifest.txt")
    a = p.parse_args()

    payload = json.loads(Path(a.preprocessor).read_text(encoding="utf-8"))
    names = payload.get("feature_names")
    if not isinstance(names, list) or len(names) != 79:
        raise SystemExit("Expected preprocessor.json feature_names to contain exactly 79 features.")
    absent = sorted(EXCLUDE - set(names))
    if absent:
        raise SystemExit(f"Expected excluded features missing from feature_names: {absent}")
    selected = [name for name in names if name not in EXCLUDE]
    if len(selected) != 72:
        raise SystemExit(f"Expected 72 B0 features after exclusions; got {len(selected)}")

    out = Path(a.out)
    out.write_text(
        "# B0 state feature manifest (72 features)\n"
        "# Provisional research feature set; not a claim of clinical validation.\n"
        + "\n".join(selected) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(selected)} feature names to {out}")

if __name__ == "__main__":
    main()
