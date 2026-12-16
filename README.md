# Fake Job Posting Detector

A machine learning system to detect fraudulent job postings using **TF-IDF + Chi² Feature Selection + LinearSVC**.

> **Current status**: Batch and interactive prediction work with the saved model in `results/`.
> The training CLI is currently blocked by a code issue — see **Known Issues** at the end of this file.
> All numbers below are taken from the recorded artifacts in `results/metrics.json`, not from a fresh run.

---

## 🎯 Performance (recorded run)

| Metric | Value |
|--------|-------|
| **F1 Score (fraud, tuned)** | **0.838** |
| Precision (fraud) | 0.899 |
| Recall (fraud) | 0.784 |
| PR-AUC | 0.884 |
| Accuracy | 0.985 |
| Best Threshold | -0.563 |

For comparison, at the default threshold of 0: precision **0.982**, recall **0.649**, F1 **0.782**, accuracy **0.982**.

**5-fold CV on the training portion** (mean ± std): accuracy 0.9823 ± 0.0011, precision 0.9849 ± 0.0138, recall 0.6467 ± 0.0264, F1 0.7803 ± 0.0173, average precision 0.8743 ± 0.0157.

**Dataset**: `cleaned_jobs.csv` contains 17,880 postings (866 fraud / 17,014 legit, ~4.8% fraud). The recorded metrics were produced on the deduplicated subset (~17,553 postings / 685 fraud) with a 20% stratified test split (~137 fraud cases).

**No class weights used** — imbalance is handled by tuning the decision threshold.

> The saved model is a legacy bundle: `{"pipeline": <sklearn Pipeline>, "threshold": -0.5627327, ...}`.
> `predict.py` and `quick_predict.py` normalize it automatically and use the saved threshold.

---

## 📁 Project Structure

```
fake-job-posting-detector/
├── config.py           # All constants & hyperparameters
├── data.py             # Loading, cleaning, stratified splitting, MinHash dedup, GroupKFold
├── features.py         # TF-IDF vectorizer + SelectKBest(chi2, k=20000)
├── model.py            # LinearSVC, LogisticRegression, NaiveBayes (with class_weight)
├── evaluate.py         # CV, threshold tuning, bootstrap CIs, model comparison, plotting
├── train.py            # Training CLI (with leakage prevention, threshold strategies)
├── predict.py          # Batch inference CLI (auto threshold, proper NaN/cleaning)
├── quick_predict.py    # Interactive single prediction (multi-line, coef×TF-IDF ranking)
├── __init__.py
├── __main__.py         # Unified entry: python -m fake_job_posting_detector train|predict
├── pyproject.toml      # Package config, entry points
├── requirements.txt    # Dependency ranges
├── .gitignore          # Excludes artifacts, cache, venv
├── tests/              # Unit tests (test_basic.py)
├── cleaned_jobs.csv    # Source data (17,880 rows)
├── run.txt             # Command cheat sheet
├── test_cases.txt      # Manual test cases
└── results/            # Generated: model, metrics, plots
    ├── LinearSVC_pipeline.joblib
    ├── metrics.json
    ├── top_terms_LinearSVC.png
    ├── confusion_LinearSVC.png
    ├── pr_curve_test.png
    └── cv_performance.png
```

---

## 🔧 Installation

```bash
git clone https://github.com/GDR2005/fake-job-posting-detector.git
cd fake-job-posting-detector
pip install -r requirements.txt
```

**Requirements**: Python 3.8+, pandas, numpy, scikit-learn, matplotlib, joblib. `requirements.txt` specifies compatible version ranges.

The scripts (`train.py`, `predict.py`, `quick_predict.py`) run directly from this directory. The unified module entry point uses the package name `fake_job_posting_detector`:

```bash
# From the PARENT directory of this folder (the folder itself is the package):
python -m fake_job_posting_detector train --help
python -m fake_job_posting_detector predict --help
```

`pyproject.toml` also declares a `fake-job-detector` console script, but it is not required for normal usage.

For tests, install the test tools explicitly (they are not in `requirements.txt`):
```bash
pip install pytest pytest-cov
```

---

## 🚀 Quick Start

### Predict on new data (works with the saved model)

#### Option 1: Batch CSV (recommended)
```bash
# Uses the threshold saved in the model (-0.5627) — recommended
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv

# Override the saved threshold manually
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv --threshold -0.418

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
Paste full text (multi-line, finish with an empty line) or fill the fields one by one. Prints the decision score, threshold, prediction, distance from the threshold, and the terms pushing toward fraud/legitimate (`coefficient × TF-IDF`). Uses the threshold saved in the model automatically (fallback -0.418 if no threshold is stored).

See `test_cases.txt` for ready-to-paste legitimate and fraud-like examples.

---

### Train the model (currently blocked — see Known Issues)

```bash
# Intended default command (LinearSVC, chi2 k=20000, bigrams)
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

**Outputs written to `results/` by `train.py`** (current artifacts use the shorter names first listed):
- `LinearSVC_pipeline.joblib` — trained model + saved threshold
- `metrics.json` — CV & test metrics, top terms
- `top_terms_{model}.png` — most discriminative terms
- `confusion_{model}.png` — confusion matrices
- `pr_curve_test.png` / `pr_curve_test_{model}.png` — Precision-Recall curve
- `cv_performance.png` / `cv_performance_{model}.png` — CV metrics with error bars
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
- **Threshold tuning** on CV scores maximizes F1 for the minority (fraud) class
- **No class_weight** — the decision boundary plus a tuned threshold handles imbalance
- **Bigrams** capture phrases like "using link", "data entry", "work from home"

### Top Fraud Indicators (positive coefficients, from `metrics.json`)
| Term | Coefficient |
|------|-------------|
| using link | +3.026 |
| apply using | +2.837 |
| line requirements | +2.432 |
| link url_ | +1.901 |
| timejob | +1.795 |
| assistant accountant | +1.792 |
| clerical | +1.785 |
| subsea | +1.684 |

### Top Legitimate Indicators (negative coefficients, from `metrics.json`)
| Term | Coefficient |
|------|-------------|
| basic computer | -0.528 |
| pass | -0.478 |
| abroad | -0.364 |
| pleasant | -0.360 |
| entry level | -0.347 |
| staffing | -0.339 |
| seekers | -0.311 |
| job seekers | -0.298 |

---

## 🧪 Using Modules in Code

Run from this directory so the modules are importable:

```python
from data import load_data, clean_text
from features import make_feature_pipeline
from model import make_model_pipeline, get_decision_scores
from evaluate import cross_validate_model, find_best_threshold, get_top_terms

# Load data
df = load_data("cleaned_jobs.csv")
X, y = df["text"], df["fraudulent"].values

# Build pipeline
pipe = make_model_pipeline("LinearSVC", ngram_max=2, select_k=20000)

# Cross-validate
cv_results = cross_validate_model(pipe, X, y)
# {'accuracy': (0.9823, 0.0011), 'precision': (0.9849, 0.0138), ...}

# Find optimal threshold (out-of-fold decision scores)
best_th, _ = find_best_threshold(pipe, X, y)
# best_th on the recorded run ≈ -0.563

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

To load the existing artifact, use `predict.load_pipeline()` — it handles both raw pipelines and dict bundles:
```python
from predict import load_pipeline, get_saved_threshold
pipe = load_pipeline("results/LinearSVC_pipeline.joblib")
print(get_saved_threshold(pipe))  # -0.5627327003274564
```

---

## 📊 Workflow Diagram

```
┌─────────────┐     ┌─────────────┐     ┌──────────────────┐
│  cleaned_   │     │   Train     │     │  LinearSVC_      │
│  jobs.csv   │────▶│  (train.py) │────▶│  pipeline.joblib │
└─────────────┘     └─────────────┘     └────────┬─────────┘
       │                    │                    │
       │                    ▼                    ▼
       │           ┌─────────────┐     ┌──────────────────┐
       │           │  5-fold CV  │     │   Predict        │
       │           │  (evaluate) │     │  (predict.py /   │
       │           └──────┬──────┘     │   quick_predict) │
       │                  │            └────────┬─────────┘
       │                  ▼                     │
       │         ┌──────────────┐               │
       │         │ Best Threshold│◀─────────────┘
       │         │ (-0.563)     │
       │         └──────────────┘
       │
       ▼
┌─────────────┐
│  Predict on │
│  new data   │
└─────────────┘
```

---

## 🛡️ Leakage Prevention & Robust Evaluation

These utilities exist in `data.py` / `evaluate.py` and are wired into `train.py` (once the training issue below is fixed).

### Near-Duplicate Removal (MinHash)
Template-based fraud postings often appear in both train and test sets, inflating metrics.
```bash
python train.py --data cleaned_jobs.csv            # dedup enabled by default
python train.py --data cleaned_jobs.csv --no-dedup # disable
```
Configured via `MINHASH_NUM_PERM=128`, `MINHASH_THRESHOLD=0.85`, `DEDUP_BY=company_profile`.

### Group-Based Splitting (GroupKFold)
Keeps all postings from the same company/template together:
```bash
python train.py --data cleaned_jobs.csv --group-col company_profile
```

### Bootstrap Confidence Intervals
Reports 95% CIs for all metrics (important with only ~137 fraud cases in test):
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
Trains LinearSVC, LogisticRegression, and NaiveBayes (the latter without chi² selection), then writes comparison metrics and plots.

```bash
python train.py --data cleaned_jobs.csv --model LinearSVC --class-weight balanced
```
Enable class weights for LinearSVC/LogisticRegression. Custom grids live in `config.py` → `PARAM_GRID`.

---

## 🧪 Tests

```bash
# From this directory (requires pytest)
python -m pytest tests/ -v
```
`tests/test_basic.py` covers text cleaning (HTML, URLs, emails, Unicode, obfuscation artifacts), NaN handling, feature/model pipelines, feature-name extraction, `load_data`, and threshold storage.

---

## 🛠️ Customization

- **Text cleaning**: edit `data.py` → `clean_text()` (preserves Unicode, `$`, `!`, `%`, short digits; tokenizes URLs/emails/numbers)
- **TF-IDF parameters**: edit `config.py` → `TFIDF_PARAMS`
- **Feature selection**: edit `features.py` → `make_feature_pipeline()` (e.g., swap `chi2` for `mutual_info_classif`)
- **Add a model**: edit `model.py` → `make_model_pipeline()` and `MODEL_PARAMS` in `config.py`
- **Threshold strategy**: edit `evaluate.py` → `find_best_threshold()` / `find_threshold_by_precision()`, or use `--min-precision`

---

## ⚠️ Known Issues

1. **Training CLI is currently broken.** `train.py` calls `load_data(args.data, deduplicate=...)`, but `data.load_data()` only accepts `path`; it also calls `train_test_split_stratified(..., random_state=..., group_col=...)`, while that function only accepts `test_size` and `seed`. Running training fails immediately with:
   ```
   TypeError: load_data() got an unexpected keyword argument 'deduplicate'
   ```
   The saved model and all prediction paths are unaffected. Fixing these signatures is required before retraining.
2. **Artifacts come from an earlier run.** `results/` was generated before the latest refactor, so the metrics, top terms, and shortened plot filenames reflect that run. Loading `LinearSVC_pipeline.joblib` with the currently installed scikit-learn emits `InconsistentVersionWarning` (saved with 1.7.1, loaded with 1.9.1); retrain when the CLI is fixed.
3. **Test dependencies are not in `requirements.txt`.** Install `pytest` separately as shown above.
4. **`evaluate.compare_models()`** references `pd` without importing pandas; it is not used by `train.py` but will fail if called directly.
