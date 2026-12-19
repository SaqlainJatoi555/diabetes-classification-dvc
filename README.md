# Diabetes Classification with Scikit-learn, Git and DVC

Binary classification of diabetes on a synthetic clinical dataset (5,000 patients, 15 features, target `diabetes`).
The whole workflow is a reproducible **DVC pipeline**: data versions, scaler and trained models are tracked by DVC, code and metadata by Git.

## Repository layout

```
├── data/
│   ├── raw/diabetes.csv(.dvc)      # original data, tracked by DVC
│   └── processed/                  # every dataset version, tracked by DVC (output of `preprocess`)
├── models/                         # scaler + 3 trained models, tracked by DVC
├── notebooks/diabetes_classification.ipynb
├── reports/                        # metrics.json, model_comparison.csv / .md
├── src/preprocess.py               # stage 1
├── src/train.py                    # stage 2
├── dvc.yaml  dvc.lock  params.yaml # pipeline, locked hashes, hyper-parameters
└── docs/dvc_evidence.txt           # captured proof of DVC tracking
```

## Workflow

```
data/raw/diabetes.csv ──► preprocess ──► train ──► models/*.joblib + reports/
```

### 1. Preprocessing (`src/preprocess.py`)
1. **Stratified 80/20 split** (`random_state=42`) so train and test keep the same class ratio (about 64.6% positive).
2. **Min-Max scaling** with scikit-learn's `MinMaxScaler`, **fit on the training set only** and then applied to the test set (no data leakage).
3. **SMOTE** (imbalanced-learn) on the **training set only**: 1,416 / 2,584 (neg / pos) becomes 2,584 / 2,584. The test set (354 / 646) is never resampled.
4. Every version is saved and DVC-tracked in `data/processed/`: `train_split`, `test_split` (unscaled), `train_scaled`, `test_scaled`, `train_smote`. The fitted scaler is `models/scaler.joblib`.

### 2. Model training and evaluation (`src/train.py`)
Three scikit-learn classifiers are trained on the SMOTE-balanced training data and evaluated on the untouched (scaled, not resampled) test set of 1,000 rows:

| model | accuracy | precision | recall | f1 |
|---|---|---|---|---|
| logistic_regression | 0.9600 | 0.9856 | 0.9520 | 0.9685 |
| random_forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| gradient_boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Best model: **random_forest** (rule: highest F1, tie broken by accuracy, then the first in the list). It is the model served in the follow-up FastAPI project.

> **Note on the 100% scores.** In this synthetic dataset the label is exactly the standard diagnostic rule `HbA1c >= 6.5 OR fasting_glucose >= 126` (checked: 100% agreement on all 5,000 rows). Tree-based models can learn that rule perfectly; logistic regression, being linear, cannot. The scores therefore describe how the data was generated, not what to expect on real patients.

## Reproduce

```bash
pip install -r requirements.txt
dvc repro            # runs preprocess then train; skips stages that are up to date
dvc metrics show     # prints reports/metrics.json
```

To fetch the DVC-tracked data and models on a fresh clone, configure a remote and pull:

```bash
dvc remote add -d storage <your-remote-url>   # e.g. S3, GDrive, DagsHub, or a shared folder
dvc pull
```

(The remote used while developing was a local folder and is intentionally not committed.)

## Evidence of DVC tracking

`docs/dvc_evidence.txt` contains the output of `dvc status`, `dvc dag`, `dvc status -c` (cache and remote in sync), `dvc metrics show` and the DVC-tracked files. Key artefacts committed to Git: `data/raw/diabetes.csv.dvc`, `dvc.yaml`, `dvc.lock`, `data/.gitignore`, `models/.gitignore`.
