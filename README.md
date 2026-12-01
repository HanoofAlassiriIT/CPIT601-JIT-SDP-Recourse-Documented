
# Feasibility-Aware Counterfactual Recourse for Just-in-Time Software Defect Prediction

## 1. Introduction

Just-in-Time Software Defect Prediction (JIT-SDP) helps identify defect-prone commits but does not provide developers with direct guidance on appropriate changes.

This study proposes a feasibility-aware counterfactual recourse method that uses real clean development commits under predefined intervention constraints while keeping the prediction model fixed.

The proposed method is compared with DiCE using a unified post-generation evaluator.

## 2. Research Questions

### RQ1: Usable Recourse Coverage

For what proportion of true-positive (TP) commits in the held-out test set can Proposed-Strict and DiCE-Strict each generate at least one usable counterfactual under the same strict intervention masks?

### RQ2: Recourse Quality

How does the quality of usable counterfactuals differ between Proposed-Strict and DiCE-Strict in terms of sparsity, empirical plausibility, robust L1 distance, and predicted defect probability?

### RQ3: Impact of Intervention Constraints

How does expanding the intervention mask from Strict to Extended affect usable commit coverage for the proposed method and DiCE?

## 3. Methodology

### 3.1. Dataset and Prediction Model

The OpenStack and Qt datasets are obtained from the [PyExplainer replication package](https://github.com/awsm-research/PyExplainer).

| Project | Development | Validation | Held-out Test |
| --- | ---: | ---: | ---: |
| OpenStack | 7,396 | 1,850 | 3,963 |
| Qt | 15,449 | 3,863 | 8,277 |

The prediction model is Random Forest with 100 trees and random_state=0.

SMOTE is applied only to the development set with k_neighbors=5 and random_state=42.

Only real clean development commits are used to construct the empirical plausibility reference set.

### 3.2. Proposed Counterfactual Recourse Method

The proposed method retrieves the 20 nearest real clean development commits and generates counterfactual candidates under predefined intervention masks.

| Project | Strict Mask | Extended Mask |
| --- | --- | --- |
| OpenStack | la, nd, ns | la, nd, ns, ent |
| Qt | la, ld, nd, ns | la, ld, nd, ns, ent |

Each candidate is limited to a maximum of three changed features.

Empirical plausibility is assessed using RobustScaler and k-nearest neighbors (kNN), with k=5 and a project-specific threshold based on the 99th percentile of leave-one-out mean neighbor distances.

A candidate is considered empirically plausible when PR ≤ 1.

The generator returns up to three highest-ranked preliminary candidates.

### 3.3. Unified Evaluator and DiCE Baseline

Both methods are evaluated using the same usability criteria:

- Prediction validity
- Empirical plausibility
- Actionability
- Semantic validity

DiCE is configured with method="random", sample_size=1000, desired_class=0, and total_CFs=3.

## 4. Experimental Design

The final evaluation focuses on 124 true-positive commits from OpenStack and 69 from Qt in the held-out test sets.

The comparison settings are:

| Setting | Role |
| --- | --- |
| Proposed-Strict | Primary proposed method |
| DiCE-Strict | Primary baseline |
| Proposed-Extended | Secondary configuration |
| DiCE-Extended | Secondary configuration |
| DiCE-All | Baseline without an intervention mask |

All method configurations remain fixed during the final evaluation.

## 5. Experimental Results

### 5.1. Primary Usable Commit Coverage Results Under Strict

| Project | Proposed-Strict | DiCE-Strict |
| --- | ---: | ---: |
| OpenStack | 118/124 (95.16%) | 54/124 (43.55%) |
| Qt | 60/69 (86.96%) | 8/69 (11.59%) |

### 5.2. Recourse Quality Summaries

The quality comparison is conducted on shared-success commits using the median values of the four quality metrics.

| Project | Method | Sparsity | PR | Robust L1 | Defect Probability |
| --- | --- | ---: | ---: | ---: | ---: |
| OpenStack (n=52) | Proposed-Strict | 1 | 0.307 | 1.30 | 0.415 |
| OpenStack (n=52) | DiCE-Strict | 2 | 0.677 | 10.00 | 0.380 |
| Qt (n=7) | Proposed-Strict | 1 | 0.173 | 3.20 | 0.490 |
| Qt (n=7) | DiCE-Strict | 1 | 0.363 | 9.00 | 0.360 |

### 5.3. Secondary Intervention Results

| Project | Proposed-Extended | DiCE-Extended | DiCE-All |
| --- | ---: | ---: | ---: |
| OpenStack | 122/124 (98.39%) | 79/124 (63.71%) | 97/124 (78.23%) |
| Qt | 67/69 (97.10%) | 17/69 (24.64%) | 53/69 (76.81%) |

## 6. Source Code Organization

### 6.1. Research Methodology

| Step | Description | Source File |
| --- | --- | --- |
| 01 | Data preparation and model training | [prepare_assets.py](scripts/prepare_assets.py) |
| 02 | Model loading and prediction | [predictor.py](src/cpit601_recourse/predictor.py) |
| 03 | Recourse process | [api.py](src/cpit601_recourse/api.py) |
| 04A | Proposed counterfactual generation | [proposed.py](src/cpit601_recourse/proposed.py) |
| 04B | DiCE counterfactual generation | [dice_baseline.py](src/cpit601_recourse/dice_baseline.py) |
| 05 | Unified evaluation | [evaluation.py](src/cpit601_recourse/evaluation.py) |

Empirical plausibility calculations are implemented in [plausibility.py](src/cpit601_recourse/plausibility.py).

### 6.2. Research Question Implementation

#### RQ1: Usable Recourse Coverage

Start:
`scripts/regenerate_tables.py`

Function:
`build_primary_paired_coverage_table()`

Next:
`src/cpit601_recourse/statistics.py`

Function:
`summarize_paired_binary_outcome()`

Manuscript: Section 5.1 and Table 6.

#### RQ2: Recourse Quality

Start:
`scripts/regenerate_tables.py`

Function:
`build_primary_paired_quality_table()`

Next:
`src/cpit601_recourse/statistics.py`

Functions:

- `build_both_success_quality_pairs()`
- `summarize_paired_quality()`

Manuscript: Section 5.2 and Table 7.

#### RQ3: Impact of Intervention Constraints

Intervention masks:
`src/cpit601_recourse/evaluation.py`

Function:
`get_allowed_features()`

Results analysis:
`scripts/regenerate_tables.py`

Functions:

- `build_strict_to_extended_tables()`
- `_build_strict_to_extended_transition()`
- `build_main_results_table()`

Manuscript: Section 5.3, Table 8, and Figure 2.

## 7. Conclusion and Future Work

The proposed method achieved higher usable commit coverage than DiCE-Strict under the same intervention constraints.

However, the proposed method did not outperform DiCE-Strict across all recourse quality metrics.

Metric-level actionability and empirical plausibility do not guarantee actual code-level feasibility.

Future research should validate the suggested changes in practice with developer involvement and extend the evaluation to additional projects.

## 8. Reproducibility and Data Availability

### 8.1. Scientific Configuration

The experimental configurations are located in:

`src/cpit601_recourse/_data/configs/`

### 8.2. Installation

```bash
python -m pip install -e .
```

### 8.3. Data and Model Preparation

```bash
python scripts/prepare_assets.py --output-dir runtime_assets
```

Set `CPIT601_RUNTIME_ASSET_DIR` to the generated assets directory.

### 8.4. Google Colab Demonstration

[CPIT601_Demo.ipynb](notebooks/CPIT601_Demo.ipynb)

### 8.5. Experimental Results Analysis

The table generation script requires the original experimental CSV result files.

```bash
python scripts/regenerate_tables.py --r-root results --output-dir tables
```

The results directory contains the following experiment folders:

- Step_01_Proposed_Strict
- Step_02_DiCE_Strict
- Step_03_DiCE_All
- Step_04_DiCE_Extended
- Step_05_Proposed_Extended
