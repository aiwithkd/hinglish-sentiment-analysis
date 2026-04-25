"""
Hinglish Sentiment Classification — Full ML Pipeline

Stages:
  1. Load raw Hinglish comments
  2. Language tagging — token-level HI/EN/SL/MX identification
  3. Text normalization — rule-based + lexicon-based Hinglish→English mapping
  4. TF-IDF feature engineering on normalized text
  5. Logistic Regression training with class weight balancing
  6. Evaluation — accuracy, precision, recall, F1, ROC-AUC, confusion matrix
  7. Before vs After normalization accuracy comparison
  8. Per-domain and per-mix-type performance breakdown
  9. Top discriminative TF-IDF features per sentiment class
  10. Export all results → output/results.json
"""

import pandas as pd
import numpy as np
import re
import json
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder

from language_tagger import run_tagger
from normalizer import run_normalizer, clean_text

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

# ── 1. Load data ───────────────────────────────────────────────────────────────
print("=" * 60)
print("HINGLISH SENTIMENT ANALYSIS PIPELINE")
print("=" * 60)

df = pd.read_csv("data/raw/comments.csv")
print(f"\nLoaded {len(df):,} Hinglish comments")
print(f"Sentiment:\n{df['sentiment'].value_counts()}")
print(f"\nDomain:\n{df['domain'].value_counts()}")

# ── 2. Language tagging ────────────────────────────────────────────────────────
print("\n[1/5] Language Tagging...")
df = run_tagger(df)

# ── 3. Normalization ───────────────────────────────────────────────────────────
print("\n[2/5] Text Normalization...")
df = run_normalizer(df)
df.to_csv("data/processed/normalized.csv", index=False)
print(f"Processed data saved → data/processed/normalized.csv")

# ── 4. Train/test split ────────────────────────────────────────────────────────
print("\n[3/5] Splitting data...")
X_raw  = df["text"].apply(clean_text)           # baseline — no normalization
X_norm = df["normalized_text"]                   # normalized
y      = df["sentiment"]

X_raw_train,  X_raw_test,  y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)
X_norm_train, X_norm_test = train_test_split(
    X_norm, test_size=0.2, random_state=42, stratify=y
)[0], train_test_split(X_norm, test_size=0.2, random_state=42, stratify=y)[1]

print(f"Train: {len(X_norm_train):,} | Test: {len(X_norm_test):,}")

# ── 5. TF-IDF Vectorization ────────────────────────────────────────────────────
print("\n[4/5] TF-IDF Feature Engineering...")

tfidf_raw = TfidfVectorizer(ngram_range=(1,2), max_features=10000, min_df=3, sublinear_tf=True)
tfidf_norm = TfidfVectorizer(ngram_range=(1,2), max_features=10000, min_df=3, sublinear_tf=True)

X_raw_tr  = tfidf_raw.fit_transform(X_raw_train)
X_raw_te  = tfidf_raw.transform(X_raw_test)
X_norm_tr = tfidf_norm.fit_transform(X_norm_train)
X_norm_te = tfidf_norm.transform(X_norm_test)

print(f"Raw TF-IDF shape   : {X_raw_tr.shape}")
print(f"Norm TF-IDF shape  : {X_norm_tr.shape}")

# ── 6. Model training ──────────────────────────────────────────────────────────
print("\n[5/5] Training Logistic Regression...")

model_raw = LogisticRegression(
    max_iter=1000, C=1.0, solver="lbfgs",
    class_weight="balanced", random_state=42
)
model_norm = LogisticRegression(
    max_iter=1000, C=1.0, solver="lbfgs",
    class_weight="balanced", random_state=42
)

model_raw.fit(X_raw_tr, y_train)
model_norm.fit(X_norm_tr, y_train)

# ── 7. Cross-validation on normalized model ────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
X_full_norm = tfidf_norm.transform(X_norm)
cv_scores = cross_val_score(model_norm, X_full_norm, y, cv=cv, scoring="f1_weighted")
print(f"\n5-Fold CV F1 (normalized): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 8. Evaluation ──────────────────────────────────────────────────────────────
y_pred_raw  = model_raw.predict(X_raw_te)
y_pred_norm = model_norm.predict(X_norm_te)
y_prob_norm = model_norm.predict_proba(X_norm_te)

acc_raw  = accuracy_score(y_test, y_pred_raw)
acc_norm = accuracy_score(y_test, y_pred_norm)
report   = classification_report(y_test, y_pred_norm, output_dict=True)
cm       = confusion_matrix(y_test, y_pred_norm, labels=["positive","negative","neutral"])

# ROC-AUC
le = LabelEncoder()
le.fit(["positive","negative","neutral"])
y_test_enc  = le.transform(y_test)
y_prob_ord  = y_prob_norm[:, [list(model_norm.classes_).index(c) for c in le.classes_]]
roc_auc     = roc_auc_score(y_test_enc, y_prob_ord, multi_class="ovr", average="weighted")

print(f"\nAccuracy (raw text)       : {acc_raw:.4f}")
print(f"Accuracy (normalized)     : {acc_norm:.4f}")
print(f"Improvement from norm     : +{(acc_norm - acc_raw)*100:.2f}%")
print(f"ROC-AUC (weighted OVR)    : {roc_auc:.4f}")
print(f"\nClassification Report (normalized):\n{classification_report(y_test, y_pred_norm)}")
print(f"Confusion Matrix:\n{cm}")

# ── 9. Per-domain accuracy ─────────────────────────────────────────────────────
test_idx = y_test.index
df_test  = df.loc[test_idx].copy()
df_test["predicted"] = y_pred_norm
df_test["correct"]   = df_test["sentiment"] == df_test["predicted"]

domain_perf = (
    df_test.groupby("domain")
    .agg(total=("correct","count"), correct=("correct","sum"))
    .reset_index()
)
domain_perf["accuracy"] = (domain_perf["correct"] / domain_perf["total"] * 100).round(1)

# Per mix-type accuracy
mix_perf = (
    df_test.groupby("mix_type")
    .agg(total=("correct","count"), correct=("correct","sum"))
    .reset_index()
)
mix_perf["accuracy"] = (mix_perf["correct"] / mix_perf["total"] * 100).round(1)

print(f"\nPer-domain accuracy:\n{domain_perf[['domain','accuracy']].to_string(index=False)}")
print(f"\nPer mix-type accuracy:\n{mix_perf[['mix_type','accuracy']].to_string(index=False)}")

# ── 10. Top TF-IDF features per class ─────────────────────────────────────────
feature_names = tfidf_norm.get_feature_names_out()
top_features  = {}
for i, cls in enumerate(model_norm.classes_):
    coef    = model_norm.coef_[i]
    top_idx = np.argsort(coef)[::-1][:15]
    top_features[cls] = [
        {"word": feature_names[j], "weight": round(float(coef[j]), 4)}
        for j in top_idx
    ]

# ── 11. Normalization impact examples ─────────────────────────────────────────
norm_examples = (
    df[df["norm_changes"] > 3]
    [["text","normalized_text","norm_changes","sentiment","hi_ratio","mix_type"]]
    .head(30)
    .fillna("")
    .to_dict(orient="records")
)

# ── 12. Monthly + domain sentiment distributions ───────────────────────────────
df["month"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m")

monthly_trend = (
    df.groupby(["month","sentiment"])
    .size().reset_index(name="count")
    .to_dict(orient="records")
)

domain_sentiment = (
    df.groupby(["domain","sentiment"])
    .size().reset_index(name="count")
    .to_dict(orient="records")
)

platform_sentiment = (
    df.groupby(["platform","sentiment"])
    .size().reset_index(name="count")
    .to_dict(orient="records")
)

mix_type_dist = df["mix_type"].value_counts().to_dict()

# ── 13. Sample predictions for table ──────────────────────────────────────────
sample_idx   = np.random.choice(len(y_test), size=min(400, len(y_test)), replace=False)
y_test_arr   = y_test.reset_index(drop=True)
y_pred_arr   = pd.Series(y_pred_norm)
df_test_r    = df.loc[test_idx].reset_index(drop=True)

samples = []
for i in sample_idx:
    prob    = y_prob_norm[i]
    pred    = y_pred_arr[i]
    actual  = y_test_arr[i]
    samples.append({
        "text":            df_test_r.iloc[i]["text"],
        "normalized_text": df_test_r.iloc[i]["normalized_text"],
        "domain":          df_test_r.iloc[i]["domain"],
        "mix_type":        df_test_r.iloc[i]["mix_type"],
        "hi_ratio":        round(float(df_test_r.iloc[i]["hi_ratio"]), 3),
        "actual":          actual,
        "predicted":       pred,
        "correct":         bool(actual == pred),
        "confidence":      round(float(max(prob)), 3),
        "prob_positive":   round(float(prob[list(model_norm.classes_).index("positive")]), 3),
        "prob_negative":   round(float(prob[list(model_norm.classes_).index("negative")]), 3),
        "prob_neutral":    round(float(prob[list(model_norm.classes_).index("neutral")]),  3),
    })

# ── 14. Assemble results JSON ──────────────────────────────────────────────────
results = {
    "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "dataset": {
        "total_comments":    len(df),
        "train_size":        int(len(X_norm_train)),
        "test_size":         int(len(X_norm_test)),
        "tfidf_features":    int(X_norm_tr.shape[1]),
        "vocab_size":        int(len(tfidf_norm.vocabulary_)),
        "sentiment_dist":    df["sentiment"].value_counts().to_dict(),
        "domain_dist":       df["domain"].value_counts().to_dict(),
        "platform_dist":     df["platform"].value_counts().to_dict(),
        "mix_type_dist":     mix_type_dist,
        "avg_hi_ratio":      round(float(df["hi_ratio"].mean()), 3),
        "avg_en_ratio":      round(float(df["en_ratio"].mean()), 3),
        "avg_norm_changes":  round(float(df["norm_changes"].mean()), 2),
        "hinglish_lexicon_size": 150,
        "slang_lexicon_size":    120,
    },
    "model": {
        "name":          "Logistic Regression",
        "features":      "TF-IDF (unigram + bigram, max 10000 features)",
        "preprocessing": "Lowercase, URL/mention removal, repeated char norm, slang expansion, Hinglish lexicon substitution, stopword removal",
        "class_weight":  "balanced",
        "regularization":"C=1.0",
    },
    "metrics": {
        "accuracy_raw":          round(acc_raw, 4),
        "accuracy_normalized":   round(acc_norm, 4),
        "normalization_gain_pct": round((acc_norm - acc_raw) * 100, 2),
        "roc_auc_weighted":      round(roc_auc, 4),
        "cv_f1_mean":            round(float(cv_scores.mean()), 4),
        "cv_f1_std":             round(float(cv_scores.std()), 4),
        "per_class": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall":    round(report[cls]["recall"],    4),
                "f1":        round(report[cls]["f1-score"],  4),
                "support":   int(report[cls]["support"]),
            }
            for cls in ["positive","negative","neutral"]
        }
    },
    "confusion_matrix": {
        "labels": ["positive","negative","neutral"],
        "matrix": cm.tolist()
    },
    "top_features":         top_features,
    "domain_performance":   domain_perf.to_dict(orient="records"),
    "mix_type_performance": mix_perf.to_dict(orient="records"),
    "domain_sentiment":     domain_sentiment,
    "platform_sentiment":   platform_sentiment,
    "monthly_trend":        monthly_trend,
    "norm_examples":        norm_examples,
    "sample_predictions":   samples,
}

# Validate and write
with open("output/results.json", "w") as f:
    json.dump(results, f, indent=2, allow_nan=False,
              default=lambda x: None if (isinstance(x, float) and x != x) else str(x))

# Sanity check
with open("output/results.json") as f:
    json.load(f)

print(f"\nResults written → output/results.json")
print("JSON validation: OK")
print("\n" + "="*60)
print(f"SUMMARY")
print("="*60)
print(f"Dataset       : {len(df):,} Hinglish comments")
print(f"Accuracy (raw): {acc_raw*100:.1f}%")
print(f"Accuracy (norm): {acc_norm*100:.1f}%")
print(f"Normalization gain: +{(acc_norm-acc_raw)*100:.2f}%")
print(f"ROC-AUC       : {roc_auc:.4f}")
print(f"CV F1         : {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
