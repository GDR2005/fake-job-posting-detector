#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TF-IDF + LinearSVC  (والبديل: LogisticRegression)  -- بدون class_weight
الهدف: التنبؤ بالإعلانات الوظيفية الاحتيالية (fraudulent)

التشغيل:
    python train_tfidf_svm.py --data cleaned_jobs.csv --out outputs
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, accuracy_score,
    average_precision_score, classification_report, f1_score,
    precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
TARGET = "fraudulent"

# ----------------------------------------------------------------------
# 1) ما قبل المعالجة
# ----------------------------------------------------------------------
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
EMAIL_RE = re.compile(r"\S+@\S+")
HTML_RE = re.compile(r"<[^>]+>")
# إزالة الإيموجي والرموز غير الـ ASCII (النص إنجليزي)
NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
# إبقاء الحروف فقط (الأرقام تُستبدل بوسم موحّد)
DIGITS_RE = re.compile(r"\d+")
NON_ALPHA_RE = re.compile(r"[^a-z_\s]")
SPACES_RE = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = s.lower()                       # توحيد حالة الأحرف
    s = HTML_RE.sub(" ", s)             # إزالة وسوم HTML
    s = URL_RE.sub(" urltoken ", s)     # الروابط -> وسم موحّد (قد تكون إشارة مفيدة)
    s = EMAIL_RE.sub(" emailtoken ", s) # البريد -> وسم موحّد
    s = NON_ASCII_RE.sub(" ", s)        # إزالة الإيموجي والرموز الخاصة
    s = DIGITS_RE.sub(" numtoken ", s)  # الأرقام -> وسم موحّد
    s = NON_ALPHA_RE.sub(" ", s)        # إزالة علامات الترقيم
    return SPACES_RE.sub(" ", s).strip()


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)  # منع تسرب التكرارات بين التدريب والاختبار
    print(f"[data] rows: {n0} -> {len(df)} after dropping exact duplicates")
    df["text"] = df[TEXT_COLS].fillna("").agg(" ".join, axis=1).map(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


# ----------------------------------------------------------------------
# 2) النماذج
# ----------------------------------------------------------------------
def make_vectorizer():
    return TfidfVectorizer(
        stop_words="english",   # إزالة كلمات التوقف
        ngram_range=(1, 2),     # كلمات مفردة + ثنائيات
        min_df=3,               # تجاهل المصطلحات النادرة جدًا
        max_df=0.9,             # تجاهل المصطلحات شبه الموجودة في كل المستندات
        sublinear_tf=True,      # 1 + log(tf)
        max_features=200_000,
        dtype=np.float32,
    )


def make_models():
    # لا يوجد class_weight في أي نموذج
    return {
        "LinearSVC": Pipeline([
            ("tfidf", make_vectorizer()),
            ("clf", LinearSVC(C=1.0, random_state=SEED, max_iter=10_000)),
        ]),
        "LogisticRegression": Pipeline([
            ("tfidf", make_vectorizer()),
            ("clf", LogisticRegression(C=10.0, solver="liblinear", random_state=SEED)),
        ]),
    }


def scores_of(model, X):
    """درجة القرار (أكبر = أقرب لفئة الاحتيال) بغض النظر عن نوع النموذج."""
    return model.decision_function(X)


# ----------------------------------------------------------------------
# 3) التقييم والرسوم
# ----------------------------------------------------------------------
def top_terms(pipe, k=20):
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    coef = clf.coef_.ravel()
    order = np.argsort(coef)
    return {
        "legit(0)": list(zip(names[order[:k]][::-1], coef[order[:k]][::-1].round(3))),
        "fraud(1)": list(zip(names[order[-k:]][::-1], coef[order[-k:]][::-1].round(3))),
    }


def plot_top_terms(terms, name, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 7))
    for ax, (cls, color) in zip(axes, [("legit(0)", "#2a9d8f"), ("fraud(1)", "#e63946")]):
        words, w = zip(*terms[cls])
        ax.barh(range(len(words)), np.abs(w), color=color)
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words)
        ax.invert_yaxis()
        ax.set_title(f"Top terms: {cls}")
        ax.set_xlabel("|coefficient|")
    fig.suptitle(f"{name} - most discriminative terms")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="cleaned_jobs.csv")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    X, y = df["text"], df[TARGET].values

    # تقسيم 80/20 طبقي
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"[split] train={len(X_tr)} (fraud={y_tr.sum()}) | "
          f"test={len(X_te)} (fraud={y_te.sum()})")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
    }

    summary, fitted, oof = {}, {}, {}
    for name, pipe in make_models().items():
        print(f"\n===== {name} =====")
        # ---- 5-fold CV على التدريب فقط (الـ TF-IDF يُدرَّب داخل كل fold: لا تسرب) ----
        cvres = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
        cv_summary = {m: (cvres[f"test_{m}"].mean().round(4),
                          cvres[f"test_{m}"].std().round(4)) for m in scoring}
        print("[CV 5-fold]", {k: f"{m:.3f}±{s:.3f}" for k, (m, s) in cv_summary.items()})

        # ---- درجات خارج-العيّنة لاختيار العتبة (threshold) من التدريب فقط ----
        oof_scores = cross_val_predict(pipe, X_tr, y_tr, cv=cv,
                                       method="decision_function", n_jobs=-1)
        p, r, th = precision_recall_curve(y_tr, oof_scores)
        f1s = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
        best_th = float(th[np.argmax(f1s)])
        oof[name] = (oof_scores, best_th)

        # ---- التدريب النهائي والتقييم على الاختبار ----
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
        s_te = scores_of(pipe, X_te)
        pred_default = (s_te > 0).astype(int)          # العتبة الافتراضية
        pred_tuned = (s_te > best_th).astype(int)      # العتبة المضبوطة من CV

        def metrics(pred):
            return {
                "accuracy": accuracy_score(y_te, pred),
                "precision": precision_score(y_te, pred, zero_division=0),
                "recall": recall_score(y_te, pred),
                "f1": f1_score(y_te, pred),
                "f1_macro": f1_score(y_te, pred, average="macro"),
            }

        summary[name] = {
            "cv_mean_std": {k: [float(m), float(s)] for k, (m, s) in cv_summary.items()},
            "test_default_threshold": metrics(pred_default),
            "test_tuned_threshold": {**metrics(pred_tuned), "threshold": best_th},
            "test_pr_auc": float(average_precision_score(y_te, s_te)),
        }
        print("[TEST default thr=0]\n",
              classification_report(y_te, pred_default,
                                    target_names=["legit", "fraud"], digits=3))
        print(f"[TEST tuned thr={best_th:.3f}]\n",
              classification_report(y_te, pred_tuned,
                                    target_names=["legit", "fraud"], digits=3))

        # ---- أهم الكلمات ----
        terms = top_terms(pipe)
        summary[name]["top_terms"] = {k: [(w, float(c)) for w, c in v]
                                      for k, v in terms.items()}
        plot_top_terms(terms, name, out / f"top_terms_{name}.png")

        # ---- مصفوفة الالتباس ----
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, pred, ttl in zip(axes, [pred_default, pred_tuned],
                                 ["default threshold", "tuned threshold"]):
            ConfusionMatrixDisplay.from_predictions(
                y_te, pred, display_labels=["legit", "fraud"], ax=ax, colorbar=False)
            ax.set_title(f"{name}\n{ttl}")
        fig.tight_layout()
        fig.savefig(out / f"confusion_{name}.png", dpi=150)
        plt.close(fig)

    # ---- منحنى Precision-Recall للنموذجين على الاختبار ----
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, pipe in fitted.items():
        PrecisionRecallDisplay.from_predictions(
            y_te, scores_of(pipe, X_te), name=name, ax=ax)
    ax.axhline(y_te.mean(), ls="--", c="gray", label=f"baseline ({y_te.mean():.3f})")
    ax.set_title("Precision-Recall curve (test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pr_curve_test.png", dpi=150)
    plt.close(fig)

    # ---- أداء CV: أعمدة مع انحراف معياري ----
    metrics_list = ["precision", "recall", "f1", "pr_auc"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    for i, name in enumerate(summary):
        means = [summary[name]["cv_mean_std"][m][0] for m in metrics_list]
        stds = [summary[name]["cv_mean_std"][m][1] for m in metrics_list]
        ax.bar(np.arange(len(metrics_list)) + i * width, means, width,
               yerr=stds, capsize=4, label=name)
    ax.set_xticks(np.arange(len(metrics_list)) + width / 2)
    ax.set_xticklabels(metrics_list)
    ax.set_ylim(0, 1.05)
    ax.set_title("5-fold CV performance (fraud class, train set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cv_performance.png", dpi=150)
    plt.close(fig)

    # ---- حفظ النتائج والنموذج ----
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    joblib.dump(fitted["LinearSVC"], out / "linear_svc_pipeline.joblib")
    print(f"\nSaved outputs to: {out.resolve()}")


if __name__ == "__main__":
    main()
