"""Predictive modeling: Logistic Regression vs. XGBoost predicting Indian swing voters.

Strictly excludes party preference and party favorability columns to avoid target leakage.
Predictors are demographics, geography, economic hardship indicators, democracy preference,
religion salience, and social media usage.

Outputs:
  - models/logreg_swing.joblib
  - models/xgb_swing.joblib
  - data/exports/model_metrics.json
  - data/exports/feature_importance.csv
  - reports/figures/roc_comparison.png
  - reports/figures/feature_importance.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
EXPORT_DIR = PROJECT_ROOT / "data" / "exports"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

CAT_FEATURES = [
    "zone",
    "urban_rural_type",
    "age_group",
    "gender",
    "income_bracket",
    "education_level",
    "caste_category",
    "language",
]

NUM_FEATURES = [
    "Q_POV_FOOD",
    "Q_POV_HEALTH",
    "Q_POV_HOUSING",
    "Q_DEMOCRACY",
    "Q_RELIGION_IMP",
    "Q_SOCIAL_MEDIA",
]


def load_modeling_data() -> tuple[pd.DataFrame, pd.Series]:
    resp = pd.read_csv(PROC_DIR / "respondents.csv")
    reg = pd.read_csv(PROC_DIR / "regions.csv")
    res = pd.read_csv(PROC_DIR / "responses.csv")
    q = pd.read_csv(PROC_DIR / "questions.csv")

    df = resp.merge(reg[["region_id", "zone", "urban_rural_type"]], on="region_id", how="left")
    res_q = res.merge(q[["question_id", "question_code"]], on="question_id", how="left")
    piv = res_q.pivot_table(
        index="respondent_id",
        columns="question_code",
        values="sentiment_score",
        aggfunc="first",
    ).reset_index()
    df = df.merge(piv, on="respondent_id", how="left")
    df = df.dropna(subset=["is_swing_voter"]).copy()

    X = df[CAT_FEATURES + NUM_FEATURES].copy()
    y = df["is_swing_voter"].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    cat_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("cat", cat_pipe, CAT_FEATURES),
            ("num", num_pipe, NUM_FEATURES),
        ]
    )


def evaluate_model(name: str, pipe: Pipeline, X_train, y_train, X_test, y_test) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)

    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    cm = confusion_matrix(y_test, preds).tolist()
    return {
        "model": name,
        "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_auc.std()), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "test_f1": round(float(f1_score(y_test, preds)), 4),
        "test_precision": round(float(precision_score(y_test, preds)), 4),
        "test_recall": round(float(recall_score(y_test, preds)), 4),
        "confusion_matrix": cm,
        "_probs": probs,
    }


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_modeling_data()
    print(f"Modeling dataset: {len(X):,} rows | Positive (swing) rate: {y.mean()*100:.2f}%")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    logreg_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )

    scale_pos = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    xgb_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=220,
                    max_depth=4,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    scale_pos_weight=scale_pos,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    res_lr = evaluate_model("Logistic Regression", logreg_pipe, X_train, y_train, X_test, y_test)
    res_xgb = evaluate_model("XGBoost", xgb_pipe, X_train, y_train, X_test, y_test)

    # Save fitted models
    joblib.dump(logreg_pipe, MODEL_DIR / "logreg_swing.joblib")
    joblib.dump(xgb_pipe, MODEL_DIR / "xgb_swing.joblib")

    # Feature names & importances from XGBoost + odds ratios from Logistic Regression
    ohe = xgb_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    feat_names = list(ohe.get_feature_names_out(CAT_FEATURES)) + NUM_FEATURES
    xgb_imp = xgb_pipe.named_steps["clf"].feature_importances_
    lr_coef = logreg_pipe.named_steps["clf"].coef_[0]

    imp_df = (
        pd.DataFrame(
            {
                "feature": feat_names,
                "xgb_importance": np.round(xgb_imp, 5),
                "logreg_coef": np.round(lr_coef, 4),
                "logreg_odds_ratio": np.round(np.exp(lr_coef), 4),
            }
        )
        .sort_values("xgb_importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(EXPORT_DIR / "feature_importance.csv", index=False)

    # Plot ROC comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in (res_lr, res_xgb):
        fpr, tpr, _ = roc_curve(y_test, r["_probs"])
        ax.plot(fpr, tpr, label=f"{r['model']} (AUC = {r['test_roc_auc']:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
    ax.set_title("ROC Curve — Predicting Swing / Undecided Voters (India)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_comparison.png", dpi=150)
    plt.close(fig)

    # Plot Top 15 Feature Importances
    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top15["feature"], top15["xgb_importance"], color="#2b6cb0")
    ax.set_title("Top 15 Drivers of Voter Swing Probability (XGBoost)")
    ax.set_xlabel("Feature Importance (Gain Share)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Save metrics JSON (strip raw probabilities)
    metrics_out = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate_pct": round(float(y.mean() * 100), 2),
        "models": [
            {k: v for k, v in res_lr.items() if k != "_probs"},
            {k: v for k, v in res_xgb.items() if k != "_probs"},
        ],
    }
    (EXPORT_DIR / "model_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    print("\n=== Model Evaluation ===")
    for m in metrics_out["models"]:
        print(
            f"{m['model']:20s} | CV AUC: {m['cv_roc_auc_mean']:.4f} +/- {m['cv_roc_auc_std']:.4f} "
            f"| Test AUC: {m['test_roc_auc']:.4f} | F1: {m['test_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
