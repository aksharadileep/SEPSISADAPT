# Post-GitHub adaptation: original processing output -> current CQL dataset

This folder is **not** a replacement for the GitHub preprocessing repository. It contains the downstream adaptation/audit steps that are supported by the uploaded handoff and corrected-dataset artifacts.

## What the supplied files establish

1. The GitHub source repository contains cohort construction, hourly feature extraction, treatment aggregation and 5-bin fluid / 5-bin vasopressor action construction.
2. The supplied `treatment_handoff` is the pre-clipping treatment-step source used in the later audit.
3. The current CQL dataset uses 12 actions with `action_id = fluid_level * 3 + vaso_level`.
4. The audited bin grouping is:
   - fluid: source bins `0,1 -> 0`, `2 -> 1`, `3 -> 2`, `4 -> 3`;
   - vasopressor: source bins `0 -> 0`, `1,2 -> 1`, `3,4 -> 2`.
5. `build_corrected.py` joins the already-created `SEPSISADAPT_CQL_READY`, `02_clinical_clean`, and `treatment_handoff` datasets using stay/step keys. It adds audit columns and reports; it does **not** create the original CQL-ready dataset from raw MIMIC-IV.
6. B0 is a 72-feature experimental input manifest. It is not a new clinical label, reward or treatment action.

## Recommended execution order

### A. Preserve original outputs

Keep the GitHub-generated data, handoff, clinical-clean and CQL-ready folders read-only. Make working copies before running transformations.

### B. Verify / export the 12-action mapping

`01_action_mapping/map_25_to_12_actions.py` reads `action_fluid_bin` and `action_vaso_bin` and writes a new copy with `fluid_level_cql`, `vaso_level_cql`, and `action_cql12`. It never overwrites the source `action` field. This is an explicit adapter based on the mapping verified in the audit; it does not change the existing CQL-ready action column.

### C. Build the corrected audit dataset

`02_corrected_dataset/build_corrected.py` is the supplied corrected builder. It expects:

- `--cql`: `train_cql_ready.parquet`, `validation_cql_ready.parquet`, `test_cql_ready.parquet`, `preprocessor.json`, and `action_mapping.json`;
- `--clinical`: split batch folders and `ranges_used.json`;
- `--handoff`: split batch folders and `sepsis_patients.csv`;
- `--out`: a new output folder.

Example:

```bash
python 02_corrected_dataset/build_corrected.py \
  --cql PATH_TO_SEPSISADAPT_CQL_READY \
  --clinical PATH_TO_02_CLINICAL_CLEAN \
  --handoff PATH_TO_TREATMENT_HANDOFF \
  --out PATH_TO_SEPSISADAPT_CORRECTED
```

The builder preserves all original CQL columns and adds audit/diagnostic columns. It does not repair clinical uncertainties or change rewards/actions.

### D. Select B0 features

Run `03_b0_features/make_b0_feature_manifest.py` to create the B0 manifest from the feature schema. Check its command-line help first (`python ... --help`) and use the exact schema/output paths in your local project. Keep patient IDs, outcomes, `done`, `trajectory_end_type`, `time_limit_truncated`, `eval_hospital_death`, and audit-only columns out of model inputs.

### E. Validate

Run `04_validation/check_corrected_outputs.py` on the corrected output. Do not begin CQL training if schema, row keys, split isolation, finite values, action range or transition checks fail.

## Important limitations / what is not reconstructed here

- The uploaded GitHub source is the original processing repository, not a record of every later manual/scripted change.
- The exact historical script that first produced the current `SEPSISADAPT_CQL_READY` files was not present in the uploaded archives. Therefore this package does not invent a raw-MIMIC-to-CQL-ready builder.
- The 79-feature state includes 24 features that the supplied handoff/clinical-clean sources cannot independently reproduce (`sofa_nocv`, `cv24_est`, 11 observed flags and 11 hours-since fields). The audit only checked internal consistency for these.
- The corrected builder retains the existing reward and source action values. Reward measurement-availability flags are diagnostic; no reward correction is applied.
- The 12-action mapping is an audited grouping of the stored source bins. Do not re-bin using rounded thresholds or silently replace the stored CQL actions.
- This is an exploratory offline-RL dataset pipeline, not clinical validation or approval for patient-care recommendations.
