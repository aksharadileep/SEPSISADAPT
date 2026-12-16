# Final Data Processing for Treatment Recommendation Using CQL

## Folder Structure

```text
SEPSISADAPT_POST_GITHUB_CQL/
|
|-- README.md
|-- requirements.txt
|-- .github/
|-- 01_action_mapping/
|   `-- map_25_to_12_actions.py
|-- 02_corrected_dataset/
|   `-- build_corrected.py
|-- 03_b0_features/
|   `-- make_b0_feature_manifest.py
|-- 04_validation/
|   `-- check_corrected_outputs.py
`-- docs/
    `-- PIPELINE_AFTER_GITHUB.md
```

| File | Description |
|---|---|
| `map_25_to_12_actions.py` | Maps the original 25 actions to 12 CQL actions. |
| `build_corrected.py` | Builds the corrected dataset using available corrections. |
| `make_b0_feature_manifest.py` | Generates the 72-feature B0 manifest. |
| `check_corrected_outputs.py` | Validates the corrected dataset structure. |
| `PIPELINE_AFTER_GITHUB.md` | Documents the downstream workflow and limitations. |
| `requirements.txt` | Lists required Python dependencies. |

## Prerequisites

- Python 3.10 or later.
- Original preprocessing pipeline outputs.
- Required corrected-dataset input files.
- Sufficient storage and memory.
- MIMIC-IV credentialed access where required.

**Data policy:** Do not upload patient-level datasets or credential files to public repositories.

## Installation

```bash
git clone <repository-url>
cd SEPSISADAPT_POST_GITHUB_CQL

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

For Linux/macOS:

```bash
source venv/bin/activate
```

## Configuration

Before execution, verify:

- Input and output directory paths.
- Required dataset files and columns.
- Action-space representation.
- B0 feature configuration.
- Output locations.

Patient-level datasets are not included in this repository.

## Running the Pipeline

Run the scripts from the repository root:

```bash
python 01_action_mapping/map_25_to_12_actions.py

python 02_corrected_dataset/build_corrected.py

python 03_b0_features/make_b0_feature_manifest.py

python 04_validation/check_corrected_outputs.py
```

**Note:** Action mapping is required only for datasets using the original 25-action representation. Do not apply it again to datasets already using 12 actions. Verify script paths and input requirements before execution.

## Processing Steps

1. **Action Mapping:** Converts the original 25-action representation into the target 12-action representation.
2. **Corrected Dataset Construction:** Applies the available correction and audit procedures while preserving original CQL columns.
3. **B0 Feature Selection:** Generates the manifest for the proposed 72-feature baseline.
4. **Structural Validation:** Checks required columns and implemented dataset consistency conditions.

## Output Dataset Structure

| Component | Description |
|---|---|
| State | Clinical state features. |
| Action | 12 discrete treatment actions. |
| Reward | Existing transition reward. |
| Next State | Subsequent patient state. |
| Episode Information | Episode progression and termination details. |
| B0 Features | Selected 72 baseline features. |
| Data Partitions | Training, validation and testing data. |
| Audit Information | Additional dataset inspection fields. |

The processed dataset is intended for offline Conservative Q-Learning (CQL) development.

## Design Decisions

- Separate post-GitHub processing from the original pipeline.
- Use explicit and conditional action mapping.
- Preserve original CQL dataset columns.
- Maintain a reproducible 72-feature B0 specification.
- Perform structural validation separately from clinical validation.
- Exclude patient-level data from the repository.

## Testing and Validation

Run:

```bash
python 04_validation/check_corrected_outputs.py
```

Before CQL training, additionally verify:

- Patient-level separation across data splits.
- State, action, reward and next-state consistency.
- Correct action representation.
- Reward preservation.
- Episode termination and truncation handling.
- Exclusion of identifiers and audit-only fields from model inputs.
- Availability of all B0 features.

## Limitations

This repository contains downstream adaptation code only. It does not include the historical implementations for:

- Raw MIMIC-IV extraction and cohort selection.
- Sepsis-label generation and hourly aggregation.
- Missing-value imputation and feature scaling.
- Original action and reward construction.
- Initial CQL-ready dataset generation.
- Historical clinical-clean clipping.

These stages cannot be reliably reconstructed from the final dataset alone.

**The corrected dataset is structurally prepared for further research but is not clinically validated.**

## Troubleshooting

| Issue | Check |
|---|---|
| Missing Python module | Install dependencies. |
| Input file not found | Verify dataset paths. |
| Missing columns | Check the input schema. |
| Incorrect action count | Verify the action representation. |
| Output directory error | Check the configured path. |
| Validation failure | Inspect the reported inconsistencies. |
| Incorrect feature count | Check the B0 manifest. |

