
# CPIT 601 Research Project

## Research Title

Feasibility-Aware Counterfactual Recourse for
Just-in-Time Software Defect Prediction (JIT-SDP)

## Project Overview

This project evaluates a counterfactual recourse method
for defective commits in OpenStack and Qt.

The proposed method uses real clean development commits,
intervention masks, empirical plausibility, and a unified
evaluation process.

DiCE is used as the baseline method.

## Datasets

The OpenStack and Qt datasets are obtained from PyExplainer:

https://github.com/awsm-research/PyExplainer

## Research Methodology

| Step | Description | File |
| --- | --- | --- |
| 01 | Data preparation and model training | scripts/prepare_assets.py |
| 02 | Model and asset loading | predictor.py |
| 03 | Recourse process | api.py |
| 04A | Proposed counterfactual generation | proposed.py |
| 04B | DiCE counterfactual generation | dice_baseline.py |
| 05 | Unified evaluation | evaluation.py |

The empirical plausibility calculations are implemented
in `plausibility.py`.

The source modules are located in
`src/cpit601_recourse/`.

## Research Questions

### RQ1: Usable Commit Coverage

Compare Proposed-Strict and DiCE-Strict.

Start:
`scripts/regenerate_tables.py`

Function:
`build_primary_paired_coverage_table()`

Next:
`statistics.py`

Function:
`summarize_paired_binary_outcome()`

Manuscript: Section 5.1, Table 6.

### RQ2: Recourse Quality

Compare the quality of the highest-ranked usable
counterfactuals on shared-success commits.

Start:
`scripts/regenerate_tables.py`

Function:
`build_primary_paired_quality_table()`

Next:
`statistics.py`

Functions:
- `build_both_success_quality_pairs()`
- `summarize_paired_quality()`

Manuscript: Section 5.2, Table 7.

### RQ3: Intervention Masks

Evaluate coverage under different intervention settings.

Intervention features:
`evaluation.py`

Function:
`get_allowed_features()`

Results analysis:
`scripts/regenerate_tables.py`

Functions:
- `build_strict_to_extended_tables()`
- `_build_strict_to_extended_transition()`
- `build_main_results_table()`

Manuscript: Section 5.3, Table 8 and Figure 2.

## Scientific Configuration

The research settings are located in:

`src/cpit601_recourse/_data/configs/`

- `final_config.json`
- `validation_config.json`

The held-out test results are not used to adjust
the research settings.

## Installation

Python 3.13 is required.

```bash
python -m pip install -e .
```

## Prepare the Models and Assets

```bash
python scripts/prepare_assets.py --output-dir runtime_assets
```

Set the environment variable
`CPIT601_RUNTIME_ASSET_DIR` to the generated
`runtime_assets` directory.

## Google Colab Demo

Open:

`notebooks/CPIT601_Demo.ipynb`

Run the cells from top to bottom.

The notebook demonstrates the Proposed-Strict
recourse process for one OpenStack commit.

## Regenerate Research Tables

The table generation script requires the original
experimental CSV result files.

```bash
python scripts/regenerate_tables.py --r-root results --output-dir tables
```

The results directory must contain:

- Step_01_Proposed_Strict
- Step_02_DiCE_Strict
- Step_03_DiCE_All
- Step_04_DiCE_Extended
- Step_05_Proposed_Extended

## Research Limitation

Empirical plausibility and metric-level actionability
do not guarantee actual code-level feasibility.
