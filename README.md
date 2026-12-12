# Fake Job Posting Detector

A machine learning system to detect fraudulent job postings using **TF-IDF + Chi² Feature Selection + LinearSVC**.

## 🎯 Performance (on provided dataset)

| Metric | Value |
|--------|-------|
| **F1 Score (fraud, tuned)** | **0.885** |
| Precision (fraud) | 0.941 |
| Recall (fraud) | 0.836 |
| PR-AUC | 0.936 |
| Accuracy | 0.989 |
| Best Threshold | -0.418 |

**Dataset**: 17,553 job postings (685 fraud / 16,868 legit) — ~4% fraud rate
**No class weights used** — handles imbalance via threshold tuning.

---

## 📁 Project Structure

```
fake-job-posting-detector/
├── config.py           # All constants & hyperparameters
├── data.py             # Loading, cleaning, stratified splitting, MinHash dedup, GroupKFold
├── features.py         # TF-IDF vectorizer + SelectKBest(chi2, k=20000)
├── model.py            # LinearSVC, LogisticRegression, NaiveBayes (with class_weight)
├── evaluate.py         # CV, threshold tuning, bootstrap CIs, model comparison, plotting
├── train.py            # Training CLI (with leakage prevention, hyperparameter search)
├── predict.py          # Batch inference CLI (auto threshold, proper NaN/cleaning)
├── quick_predict.py    # Interactive single prediction (multi-line, coef×TF-IDF ranking)
├── __main__.py         # Unified entry: python -m fake_job_detector train|predict
├── pyproject.toml      # Package config, entry points
├── requirements.txt    # Pinned dependencies
├── .gitignore          # Excludes artifacts, cache, venv
├── tests/              # Unit tests
├── cleaned_jobs.csv    # Training data (17,553 rows)
└── results/            # Generated: model, metrics, plots
```

---

## 🔧 Installation

```bash
git clone https://github.com/GDR2005/fake-job-posting-detector.git
cd fake-job-posting-detector
pip install -r requirements.txt
```

**Requirements**: Python 3.8+, pandas, numpy, scikit-learn, matplotlib, joblib
**Install**: `pip install -e .` (editable install, makes `python -m fake_job_detector` work)

---

## 🚀 Quick Start

### Train the Model
```bash
# Default settings (LinearSVC, chi2 k=20000, bigrams)
python train.py --data cleaned_jobs.csv --out results --model LinearSVC

# Or unified CLI
python -m fake_job_detector train --data cleaned_jobs.csv
```

**Training Options**:
| Flag | Default | Description |
|------|---------|-------------|
| `--data` | `cleaned_jobs.csv` | Input CSV path |
| `--out` | `results/` | Output directory |
| `--model` | `LinearSVC` | `LinearSVC`, `LogisticRegression`, `NaiveBayes`, or `all` |
| `--select-k` | `20000` | Chi2 features (0 = disable selection) |
| `--ngram-max` | `2` | 1=unigrams, 2=bigrams |
| `--n-jobs` | `1` | Parallel CV jobs |
| `--class-weight` | `None` | `None` or `balanced` (for LinearSVC/LogisticRegression) |
| `--no-dedup` | `False` | Disable near-duplicate removal (MinHash) |
| `--group-col` | `company_profile` | Column for group-based splitting |
| `--min-precision` | `None` | Set threshold to achieve minimum precision (e.g., 0.9) |
| `--bootstrap` | `False` | Compute bootstrap 95% confidence intervals |

**Outputs in `results/`**:
- `{model}_pipeline.joblib` — trained model (with saved threshold)
- `metrics.json` — CV & test metrics, top terms
- `metrics_comparison.json` — combined metrics (when `--model all`)
- `top_terms_{model}.png` — most discriminative terms
- `confusion_{model}.png` — confusion matrices
- `pr_curve_test_{model}.png` — Precision-Recall curve
- `cv_performance_{model}.png` — CV metrics with error bars
- `pr_curve_test_comparison.png` — PR curve comparison (when `--model all`)
- `cv_performance_comparison.png` — CV comparison (when `--model all`)

---

### Predict on New Data

#### Option 1: Batch CSV (recommended)
```bash
# Use tuned threshold saved in model (recommended)
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv

# Or override threshold manually
python predict.py --model results/LinearSVC_pipeline.joblib --input new_jobs.csv --threshold -0.418
```
**Input CSV** needs columns: `title`, `company_profile`, `description`, `requirements`, `benefits`
(or a single `text` column with combined text)

**Output**: `new_jobs_pred.csv` with `fraud_pred` (0/1) and `fraud_score`

> **Note**: The model now saves the tuned threshold automatically during training.
> Use `--threshold` only to override the saved value.

#### Option 2: Interactive Single Prediction
```bash
python quick_predict.py
```
Prompts for each field, or paste full text. Shows decision score, prediction, and contributing terms.
Uses the threshold saved in the trained model automatically.

---

## 🔬 Technical Details

### Pipeline
```
Raw Text → Clean (lowercase, remove HTML/URLs/emails/digits/punctuation)
    → TF-IDF (unigrams+bigrams, min_df=3, max_df=0.9, sublinear_tf, max_features=200k)
    → SelectKBest(chi2, k=20000)  [supervised, no leakage — fit inside each CV fold]
    → LinearSVC(C=1.0, max_iter=10000, no class_weight)
```

### Why This Works
- **Chi² feature selection** picks terms most associated with fraud/legit labels
- **Threshold tuning** on CV scores maximizes F1 for the minority (fraud) class
- **No class_weight** — LinearSVC's decision boundary + tuned threshold handles imbalance
- **Bigrams** capture phrases like "using link", "data entry", "work from home"

### Top Fraud Indicators (positive coefficients)
| Term | Coefficient |
|------|-------------|
| using link | +2.066 |
| apply using | +1.946 |
| link url_ | +1.445 |
| link | +1.289 |
| data entry | +1.120 |
| earn | +1.019 |
| junior project | +1.296 |
| clerical | +1.167 |

### Top Legitimate Indicators (negative coefficients)
| Term | Coefficient |
|------|-------------|
| english | -0.837 |
| recruitment | -0.800 |
| experience | -0.780 |
| companies | -0.751 |
| agency | -0.690 |
| digital | -0.681 |
| essential | -0.646 |

---

## 🧪 Using Modules in Code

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
# {'accuracy': (0.985, 0.001), 'precision': (0.984, 0.017), ...}

# Find optimal threshold
best_th, _ = find_best_threshold(pipe, X, y)
# best_th ≈ -0.418

# Train final model
pipe.fit(X, y)

# Predict single text
text = "Amazing work from home opportunity earn $$$ click link"
score = get_decision_scores(pipe, [text])[0]
is_fraud = score > best_th

# Inspect top terms
terms = get_top_terms(pipe, k=10)
print(terms["fraud(1)"])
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
       │         │ (-0.418)     │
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

### Near-Duplicate Removal (MinHash)
Template-based fraud postings often appear in both train and test sets, inflating metrics.
```bash
# Enable MinHash deduplication (default: on)
python train.py --data cleaned_jobs.csv

# Disable if needed
python train.py --data cleaned_jobs.csv --no-dedup
```

### Group-Based Splitting (GroupKFold)
Prevents leakage by keeping all postings from the same company/template together.
```bash
# Uses company_profile by default (set in config.py)
python train.py --data cleaned_jobs.csv --group-col company_profile
```

### Bootstrap Confidence Intervals
Reports 95% CIs for all metrics (critical with only ~137 fraud cases in test).
```bash
python train.py --data cleaned_jobs.csv --bootstrap
```

### Precision-Targeted Threshold
Set threshold to guarantee minimum precision (e.g., 90% of flagged are truly fraud).
```bash
python train.py --data cleaned_jobs.csv --min-precision 0.9
```

---

## 🔬 Model Comparison & Hyperparameter Tuning

### Compare All Models
```bash
python train.py --data cleaned_jobs.csv --model all
```
Trains LinearSVC, LogisticRegression, and NaiveBayes with GridSearchCV, outputs comparison plots.

### Enable Class Weights
```bash
python train.py --data cleaned_jobs.csv --model LinearSVC --class-weight balanced
```

### Custom Hyperparameter Grids
Edit `config.py` → `PARAM_GRID` dict for each model.

---

## 🛠️ Customization

### Change Text Cleaning
Edit `data.py` → `clean_text()` function (now preserves Unicode, $, !, short digits)

### Modify TF-IDF Parameters
Edit `config.py` → `TFIDF_PARAMS` dict

### Change Feature Selection
Edit `features.py` → `make_feature_pipeline()` (e.g., use `mutual_info_classif` instead of `chi2`)

### Add New Model
Edit `model.py` → `make_model_pipeline()` and `MODEL_PARAMS` in `config.py`

### Adjust Threshold Strategy
Edit `evaluate.py` → `find_best_threshold()` or use `--min-precision` flag