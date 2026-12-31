# TP-SMOTE: Feature-Type-Aware Oversampling for Clinical Prediction

Code for the paper **"Feature-Type-Aware Oversampling for Clinical Prediction with Hypoxemia in Anesthetized Canine Patients"** (Scientific Reports, under revision).

This repository contains the TP-SMOTE (Type-Preserving SMOTE) oversampler and all evaluation scripts used in the paper.
The clinical data are not included** because of privacy and ethical restrictions.
They are available from the corresponding author on reasonable request (see the Data Availability statement of the paper).

> Naming: the method was called BS-SMOTE during development. In the code, TP-SMOTE is the class `TPSMOTE`
> (`augmentation/tp_smote.py`), which wraps `BoundaryStabilizedSMOTEv2` with clipping turned off.
> The experiment scripts select it with the key `bs_final_noclip`. `bs_final` is the same generator with percentile clipping,
> and `bs_old` / `bs_v2` are earlier versions kept only for comparison.

## How TP-SMOTE generates a sample

For each synthetic sample, one minority seed `x_i`, one of its k nearest minority neighbours `x_nn` (k = min(5, n_minority - 1), Euclidean distance on the raw scale) and one `lambda ~ U(0, 1)` are drawn.

| Variable type | Rule |
|---|---|
| continuous | `x_i + lambda * (x_nn - x_i)` |
| binary | `x_nn` with probability `lambda`, otherwise `x_i` (independent draw per variable) |
| ordinal | same as binary, so only observed levels are produced |
| group (one-hot block, e.g. body position) | the whole block is copied from `x_nn` (probability `lambda`) or from `x_i` |

The minority class is oversampled to 1:1. No clipping is applied.

## Usage

```python
import numpy as np
from augmentation.tp_smote import TPSMOTE

# toy data: col 0 continuous, col 1 binary, col 2 ordinal (0-2), cols 3-5 one-hot group
rng = np.random.RandomState(0)
X = np.c_[rng.randn(60), rng.randint(0, 2, 60), rng.randint(0, 3, 60), np.eye(3)[rng.randint(0, 3, 60)]]
y = np.r_[np.ones(8), np.zeros(52)].astype(int)

types = {0: 'continuous', 1: 'binary', 2: 'ordinal', 3: 'group', 4: 'group', 5: 'group'}
X_res, y_res = TPSMOTE(k_neighbors=5, feature_type_map=types,
                       onehot_groups=[[3, 4, 5]], random_state=0).fit_resample(X, y)
```

Apply it to the training fold only, never to the held-out fold.

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.13 and the versions pinned in `requirements.txt`. Results depend on library versions, so use the pinned versions to reproduce the reported numbers.

## Data format (not distributed)

`data/loader.py` reads an Excel sheet without a header. Row 3 holds the variable names, data start at row 4, column 2 holds the chart number (duplicates are removed), columns 4 to 39 hold the variables, and column 42 holds the label (1 = post-extubation hypoxemia). Rows with missing values are dropped.
Set the path with the environment variable `TPSMOTE_DATA` or place the file at `data/Raw_data.xlsx` (this path is ignored by git).

The analysis uses 30 input columns (27 variables, because body position is one nominal variable stored as 4 one-hot columns). Breed, FiO2 and the recovery blood gas values are removed in the loader, and the two reversal agents (Flumazenil, Naloxone) are removed in `experiments/common.py`.

| Type | Columns (names as in the Excel file) |
|---|---|
| continuous (10) | weight (kg), 나이 (year) [age], min, Hydromorphone (mg/kg), Propofol (mg/kg), Alfaxalone (mg/kg), Compliance (mL/cmH20/kg), Tidal volume, Peak pressure, min post induction |
| binary (9) | 성별 [sex], brachycephalic breeds, Morphological change, RMK, MEAN <45 mmHg, SYS >180 mmHg, Hypercapnia, Bronchospasm, Bradycardia |
| ordinal (7) | BCS (9 stage), ASA(5), respiratory symptoms, Temperature, Intra-Hypoxemia, intra-Hypercapnia, Soft palate enlongation |
| group (1 variable, 4 columns) | Position(RL), Position(LL), Position(VD), Position(DV) |

**Soft palate elongation.** Table 1 of the paper lists it as numerical, but in all reported experiments it is generated with the ordinal rule (observed levels only), as set in `ORDINAL` in `experiments/common.py`. Treating it as continuous would interpolate between levels and change the results.

## Reproducing the paper

All scripts are run from the repository root with `PYTHONPATH=.`. Results go to `results/`, figures to `figures/`, and LaTeX table bodies to `supp_tables/`.

```bash
export PYTHONPATH=.
export TPSMOTE_DATA=/path/to/Raw_data.xlsx      # skip if the file is at data/Raw_data.xlsx

python experiments/bench3.py 30        # 8 strategies + logistic regression, 30 repeated stratified 5-fold CV (main results, OOF predictions)
python experiments/boot_sens.py        # case-level paired bootstrap and feature-timing sensitivity
python experiments/nested.py 10        # nested CV leakage audit
python experiments/shap_save.py 20     # SHAP values of TP-SMOTE (Figs 4, 5)
python experiments/shap_rev.py 20      # SHAP comparison across methods (Supplementary Table S6)
python experiments/drop_reversal.py    # with vs without reversal agents

python experiments/make_fig1.py        # Fig 1
python experiments/make_fig2.py        # Fig 2
python experiments/make_fig3.py        # Fig 3
python experiments/make_fig4_5_final.py  # Figs 4 and 5
python experiments/supp_tables.py      # Supplementary Tables S1-S5
```

`bench3.py` must run before `boot_sens.py`, `make_fig2.py`, `make_fig3.py` and `supp_tables.py`. `shap_save.py` must run before `make_fig4_5_final.py`.

Fixed settings: gradient boosting with 200 trees, depth 3, learning rate 0.05 and subsample 0.8 (no tuning). Repetition `s` uses `StratifiedKFold(5, shuffle=True, random_state=s)`, and augmentation is done inside each training fold only.
As a check, re-running `bench3.py 2` reproduced the metrics of the first two repetitions of the 30-repetition run exactly.

## Repository layout

```
augmentation/   tp_smote.py (TPSMOTE), bs_smote_v2.py (generator), bs_smote.py (earlier version)
data/           loader.py (data are not included)
experiments/    common.py (generator keys, model, metrics) and the scripts above
```

## License

Code is released under the MIT License (see `LICENSE`). The license does not cover the clinical data.

## Citation

If you use this code, please cite the paper and the archived release (DOI: [to be added]).
