# Fake Job Posting Detector

A machine learning system to detect fraudulent job postings using **TF-IDF + Chi² Feature Selection + LinearSVC**.

> **Current status**: Training, batch prediction, interactive prediction, and tests all work.
> The numbers below come from a fresh run of `python train.py --data cleaned_jobs.csv --out results --model LinearSVC` with the current code.

---

## 🎯 Performance (fresh run, leakage-resistant split)

| Metric | Value |
|--------|-------|
| **F1 Score (fraud, tuned)** | **0.607** |
| Precision (fraud) | 0.761 |
| Recall (fraud) | 0.505 |
| PR-AUC | 0.609 |
| Accuracy | 0.976 |
| Best Threshold | -0.423 |

For comparison, at the default threshold of 0: precision **0.947**, recall **0.356**, F1 **0.518**, accuracy **0.975**.

**5-fold GroupKFold CV on the training portion** (mean ± std): accuracy 0.9683 ± 0.0093, precision 0.8853 ± 0.1391, recall 0.4039 ± 0.0757, F1 0.5480 ± 0.0818, average precision 0.6839 ± 0.1108.

**Dataset flow**: `cleaned_jobs.csv` has 17,880 postings (866 fraud). After dropping 327 exact duplicates: 17,553. MinHash near-duplicate removal (Jaccard ≥ 0.85 on word trigrams of the cleaned text) removes 4,538 more → **13,015 postings (601 fraud)**. A group-aware 20% split by `company_profile` gives train 10,293 (500 fraud) / test 2,722 (101 fraud).

> These figures are lower than earlier runs that skipped MinHash deduplication and used a plain stratified split. Removing templated near-duplicates and keeping same-company postings in the same fold makes the benchmark harder but more realistic.

**No class weights used** — imbalance is handled by tuning the decision threshold.

> The saved model is now a raw sklearn `Pipeline` with `threshold_` = -0.4231893.
> `load_pipeline()` still supports older dict bundles (`{"pipeline": ..., "threshold": ...}`).

---

## 📁 Project Structure

```
fake-job-posting-detector/
├── config.py           # All constants & hyperparameters
├── data.py             # Loading, cleaning, exact + MinHash dedup, group-aware splitting
├── features.py         # TF-IDF vectorizer + SelectKBest(chi2, k=20000)
├── model.py            # LinearSVC, LogisticRegression, NaiveBayes (with class_weight)
├── evaluate.py         # CV, threshold tuning, bootstrap CIs, model comparison, plotting
├── train.py            # Training CLI (leakage prevention, threshold strategies)
├── predict.py          # Batch inference CLI (auto threshold, proper NaN/cleaning)
├── quick_predict.py    # Interactive single prediction (multi-line, coef×TF-IDF ranking)
├── __init__.py
├── __main__.py         # Unified entry: python -m fake_job_posting_detector train|predict
├── pyproject.toml      # Package config, entry points
├── requirements.txt    # Dependency ranges (includes pytest)
├── .gitignore          # Excludes artifacts, cache, venv
├── tests/              # Unit tests (test_basic.py, 11 tests)
├── cleaned_jobs.csv    # Source data (17,880 rows)
├── run.txt             # Command cheat sheet
├── test_cases.txt      # Manual test cases
└── results/            # Generated: model, metrics, plots
    ├── LinearSVC_pipeline.joblib
    ├── metrics.json
    ├── top_terms_LinearSVC.png
    ├── confusion_LinearSVC.png
    ├── pr_curve_test_LinearSVC.png
    └── cv_performance_LinearSVC.png
```

---

## 🔧 Installation

```bash
git clone https://github.com/GDR2005/fake-job-posting-detector.git
cd fake-job-posting-detector
pip install -r requirements.txt
```

**Requirements**: Python 3.8+, pandas, numpy, scikit-learn, matplotlib, joblib, pytest. `requirements.txt` specifies compatible version ranges.

The scripts (`train.py`, `predict.py`, `quick_predict.py`) run directly from this directory. The unified module entry point uses the package name `fake_job_posting_detector`:

```bash
# From the PARENT directory of this folder (the folder itself is the package):
python -m fake_job_posting_detector train --help
python -m fake_job_posting_detector predict --help
```

`pyproject.toml` also declares a `fake-job-detector` console script, but it is not required for normal usage.

---

## 🚀 Quick Start

### Predict on new data

#### Option 1: Batch CSV (recommended)
```bash
# Uses the threshold saved in the model (-0.4232) — recommended
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv

# Override the saved threshold manually
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv --threshold -0.5

# Custom output path / custom text column
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv --output predictions.csv --text-col text
```

**Input CSV** needs columns: `title`, `company_profile`, `description`, `requirements`, `benefits`
(or a single `text` column with combined text). Missing values are handled safely, and text is cleaned with the same `clean_text()` used during training.

**Output**: `new_jobs_pred.csv` with `fraud_pred` (0/1) and `fraud_score` (LinearSVC decision score, **not** a probability). Higher score = more fraud-like; fraud when `score > threshold`.

The same command is available through the module entry point from the parent directory:
```bash
python -m fake_job_posting_detector predict --model fake-job-posting-detector/results/LinearSVC_pipeline.joblib --input fake-job-posting-detector/new_jobs.csv
```

#### Option 2: Interactive single prediction
```bash
python quick_predict.py
```
Paste full text (multi-line, finish with an empty line) or fill the fields one by one. Prints the decision score, threshold, prediction, distance from the threshold, and the terms pushing toward fraud/legitimate (`coefficient × TF-IDF`). Uses the threshold saved in the model automatically (fallback -0.418 only if no threshold is stored; older saved bundles work too).

See `test_cases.txt` for ready-to-paste legitimate and fraud-like examples.

---

### Train the model

```bash
# Default: LinearSVC, chi2 k=20000, bigrams, MinHash dedup, group-aware split
python train.py --data cleaned_jobs.csv --out results --model LinearSVC

# Or via the module entry point, from the parent directory:
python -m fake_job_posting_detector train --data cleaned_jobs.csv
```

**Training options** (as exposed by `train.py --help`):

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `cleaned_jobs.csv` | Input CSV path |
| `--out` | `results/` | Output directory |
| `--model` | `LinearSVC` | `LinearSVC`, `LogisticRegression`, `NaiveBayes`, or `all` |
| `--select-k` | `20000` | Chi² features (0 = disable selection) |
| `--ngram-max` | `2` | 1=unigrams, 2=bigrams |
| `--n-jobs` | `1` | Parallel CV jobs |
| `--class-weight` | `None` | `None` or `balanced` (LinearSVC/LogisticRegression) |
| `--no-dedup` | off | Disable near-duplicate removal (MinHash) |
| `--group-col` | `company_profile` | Column for group-based splitting |
| `--min-precision` | `None` | Set threshold to achieve minimum precision (e.g., 0.9) |
| `--bootstrap` | off | Compute bootstrap 95% confidence intervals |

**Outputs written to `results/`**:
- `LinearSVC_pipeline.joblib` — trained model with saved threshold
- `metrics.json` — CV & test metrics, top terms
- `top_terms_{model}.png` — most discriminative terms
- `confusion_{model}.png` — confusion matrices
- `pr_curve_test_{model}.png` — Precision-Recall curve
- `cv_performance_{model}.png` — CV metrics with error bars
- With `--model all`: `metrics_comparison.json`, `pr_curve_test_comparison.png`, `cv_performance_comparison.png`

---

## 🔬 Technical Details

### Pipeline
```
Raw Text → Clean (lowercase, strip HTML, tokenize URLs/emails as urltoken/emailtoken,
                   keep Unicode letters, $, !, %, short digits; long digit runs → numtoken)
    → TF-IDF (unigrams+bigrams, min_df=3, max_df=0.9, sublinear_tf, max_features=200k)
    → SelectKBest(chi2, k=20000)  [supervised, fit inside each CV fold]
    → LinearSVC(C=1.0, max_iter=10000, no class_weight)
```
Naive Bayes skips chi² selection (MultinomialNB expects non-negative inputs). LogisticRegression defaults to `C=10.0`, `solver=liblinear`.

### Why This Works
- **Chi² feature selection** picks terms most associated with fraud/legit labels
- **Threshold tuning** on the same out-of-fold CV splits maximizes F1 for the fraud class
- **No class_weight** — the decision boundary plus a tuned threshold handles imbalance
- **Bigrams** capture phrases like "using link", "data entry", "work from home"

### Top Fraud Indicators (positive coefficients, from `metrics.json`)
| Term | Coefficient |
|------|-------------|
| link urltoken | +2.024 |
| using link | +1.882 |
| apply using | +1.727 |
| rohan | +1.667 |
| clerical | +1.605 |
| line requirements | +1.378 |
| link | +1.276 |
| junior project | +1.199 |

### Top Legitimate Indicators (negative coefficients, from `metrics.json`)
| Term | Coefficient |
|------|-------------|
| english | -0.850 |
| physical | -0.667 |
| clients | -0.662 |
| companies | -0.645 |
| 50 | -0.642 |
| client | -0.626 |
| days | -0.624 |
| agency | -0.599 |

---

## 🧪 Using Modules in Code

Run from this directory so the modules are importable:

```python
from data import load_data, clean_text
from features import make_feature_pipeline
from model import make_model_pipeline, get_decision_scores
from evaluate import cross_validate_model, find_best_threshold, get_top_terms

# Load data (deduplication is on by default; pass deduplicate=False to skip)
df = load_data("cleaned_jobs.csv")
X, y = df["text"], df["fraudulent"].values

# Build pipeline
pipe = make_model_pipeline("LinearSVC", ngram_max=2, select_k=20000)

# Cross-validate
cv_results = cross_validate_model(pipe, X, y)
# {'accuracy': (0.9683, 0.0093), 'precision': (0.8853, 0.1391), ...}

# Find optimal threshold (out-of-fold decision scores)
best_th, _ = find_best_threshold(pipe, X, y)
# best_th on the recorded run ≈ -0.423

# Train final model
pipe.fit(X, y)
pipe.threshold_ = best_th

# Predict a single text
text = "Amazing work from home opportunity earn $$$ click link"
score = get_decision_scores(pipe, [text])[0]
is_fraud = score > best_th

# Inspect top terms
terms = get_top_terms(pipe, k=10)
print(terms["fraud(1)"])
```

To load the saved artifact, use `predict.load_pipeline()` — it handles raw pipelines and older dict bundles:
```python
from predict import load_pipeline, get_saved_threshold
pipe = load_pipeline("results/LinearSVC_pipeline.joblib")
print(get_saved_threshold(pipe))  # -0.4231893436090378
```

---

## 📊 Workflow Diagram

```
┌─────────────┐   ┌──────────────┐   ┌─────────────┐   ┌──────────────────┐
│  cleaned_   │──▶│ exact+MinHash│──▶│   Train     │──▶│  LinearSVC_      │
│  jobs.csv   │   │   dedup      │   │  (train.py) │   │  pipeline.joblib │
└─────────────┘   └──────────────┘   └──────┬──────┘   └────────┬─────────┘
                          │                 │                   │
                          │                 ▼                   ▼
                          │        ┌─────────────────┐  ┌──────────────────┐
                          │        │ 5-fold GroupKFold│  │   Predict        │
                          │        │   (evaluate)    │  │  (predict.py /   │
                          │        └────────┬────────┘  │   quick_predict) │
                          │                 │           └────────┬─────────┘
                          │                 ▼                    │
                          │        ┌────────────────┐            │
                          │        │ Best Threshold │◀───────────┘
                          │        │  (-0.423)      │
                          │        └────────────────┘
                          ▼
                 ┌──────────────┐
                 │ Group-aware  │
                 │ test split   │
                 └──────────────┘
```

---

## 🛡️ Leakage Prevention & Robust Evaluation

### Exact + Near-Duplicate Removal (MinHash)
Template-based fraud postings often appear in both train and test sets, inflating metrics. `load_data()` drops exact duplicates and then removes near-duplicates using vectorized MinHash over word trigrams of the combined cleaned text (`DEDUP_BY = "text"`, Jaccard ≥ 0.85, 128 permutations).
```bash
python train.py --data cleaned_jobs.csv            # dedup enabled by default
python train.py --data cleaned_jobs.csv --no-dedup # disable MinHash (exact dedup still applied)
```

### Group-Based Splitting (GroupKFold / GroupShuffleSplit)
Keeps all postings from the same company together. Missing group values are treated as unique singletons so they do not collapse into one huge group (`GROUP_BY = "company_profile"`).
```bash
python train.py --data cleaned_jobs.csv --group-col company_profile
```

### Bootstrap Confidence Intervals
Reports 95% CIs for all metrics (important with ~101 fraud cases in test):
```bash
python train.py --data cleaned_jobs.csv --bootstrap
```

### Precision-Targeted Threshold
Set the threshold to guarantee minimum precision (e.g., 90% of flagged postings are truly fraud):
```bash
python train.py --data cleaned_jobs.csv --min-precision 0.9
```

---

## 🔬 Model Comparison & Hyperparameter Tuning

```bash
python train.py --data cleaned_jobs.csv --model all
```
Trains LinearSVC, LogisticRegression, and NaiveBayes (the latter without chi² selection), then writes comparison metrics and plots. Model scoring handles both `decision_function` and `predict_proba`.

```bash
python train.py --data cleaned_jobs.csv --model LinearSVC --class-weight balanced
```
Enable class weights for LinearSVC/LogisticRegression. Custom grids live in `config.py` → `PARAM_GRID`.

---

## 🧪 Tests

```bash
python -m pytest tests/ -v
```
11 tests cover text cleaning (HTML, URLs, emails, Unicode, obfuscation artifacts), NaN handling, feature/model pipelines, feature-name extraction, `load_data`, and threshold storage. `pytest` is included in `requirements.txt`.

---

## 🛠️ Customization

- **Text cleaning**: edit `data.py` → `clean_text()` or the regexes in `config.py` (preserves Unicode, `$`, `!`, `%`, short digits; tokenizes URLs/emails/numbers)
- **TF-IDF parameters**: edit `config.py` → `TFIDF_PARAMS`
- **Feature selection**: edit `features.py` → `make_feature_pipeline()` (e.g., swap `chi2` for `mutual_info_classif`)
- **Add a model**: edit `model.py` → `make_model_pipeline()` and `MODEL_PARAMS` in `config.py`
- **Dedup / grouping columns**: edit `DEDUP_BY` and `GROUP_BY` in `config.py`
- **Threshold strategy**: edit `evaluate.py` → `find_best_threshold()` / `find_threshold_by_precision()`, or use `--min-precision`

---

## ✅ Recently Fixed

1. **Training CLI**: `load_data`, `train_test_split_stratified`, and `get_group_kfold_splits` now accept the arguments `train.py` passes (`deduplicate`, `random_state`/`seed`, `group_col`); CV splits are a reusable list with a StratifiedKFold fallback.
2. **Performance**: MinHash signatures are vectorized, so deduplicating ~18k rows takes ~30s instead of hours; missing group values no longer form one giant group.
3. **Artifacts**: model, metrics, and plots were regenerated with the current code and scikit-learn (no version warning); stale plots were removed.
4. **Evaluation**: `find_best_threshold`/`get_oof_scores` support Naive Bayes (`predict_proba`) and reuse the training folds; `compare_models` imports pandas and no longer self-imports.
5. **Cleaning & tests**: URL/email artifact tokens are now case-insensitive, Unicode letters are preserved, and `pytest` is installed via `requirements.txt` — all 11 tests pass.
