"""End-to-end training, hyperparameter tuning, and model benchmarking for gym churn.

Fixes all issues from the original Colab prototype:
1. Evaluates the actual tuned `best_estimator_` (not an untuned loop variable).
2. Computes ROC-AUC and PR-AUC using `predict_proba` (not hard 0/1 predictions).
3. Uses corrected class labels (0 = Stayed, 1 = Cancelled) in all plots.
4. Benchmarks 4 model families inside scikit-learn Pipelines with 5-fold StratifiedKFold CV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.features import TARGET_COLUMN, add_engineered_features, validate_columns

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


def build_model_specs(random_state: int = 42) -> Dict[str, Tuple[Pipeline, Dict[str, Any]]]:
    """Return candidate scikit-learn Pipelines and hyperparameter grids."""
    specs: Dict[str, Tuple[Pipeline, Dict[str, Any]]] = {
        "logistic_regression": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "decision_tree": (
            Pipeline(
                [
                    (
                        "clf",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                    )
                ]
            ),
            {
                "clf__max_depth": [5, 9, 15, None],
                "clf__min_samples_leaf": [1, 10, 25],
                "clf__ccp_alpha": [0.0, 0.001, 0.005],
            },
        ),
        "random_forest": (
            Pipeline(
                [
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    )
                ]
            ),
            {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [8, 14, None],
                "clf__min_samples_leaf": [1, 5],
            },
        ),
    }

    if HAS_XGBOOST:
        specs["xgboost"] = (
            Pipeline(
                [
                    (
                        "clf",
                        XGBClassifier(
                            eval_metric="logloss",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    )
                ]
            ),
            {
                "clf__n_estimators": [150, 300],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
            },
        )
    else:
        specs["hist_gradient_boosting"] = (
            Pipeline(
                [
                    (
                        "clf",
                        HistGradientBoostingClassifier(random_state=random_state),
                    )
                ]
            ),
            {
                "clf__max_depth": [4, 8, None],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_iter": [150, 300],
            },
        )

    return specs


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Compute classification metrics using probability scores for AUC metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def save_eda_plots(df: pd.DataFrame, out_dir: Path) -> None:
    """Save distribution plots with corrected Stayed vs. Cancelled labels."""
    stayed = df[df[TARGET_COLUMN] == 0]
    cancelled = df[df[TARGET_COLUMN] == 1]

    for col, title in [
        ("Lifetime", "Membership Lifetime: Stayed vs. Cancelled"),
        ("Avg_class_frequency_current_month", "Current-Month Class Frequency: Stayed vs. Cancelled"),
        ("freq_drop", "Attendance Frequency Drop (Current - Historical): Stayed vs. Cancelled"),
    ]:
        plt.figure(figsize=(8, 4.5))
        sns.histplot(stayed[col], bins=25, color="#2a9d8f", alpha=0.6, label="Stayed (0)")
        sns.histplot(cancelled[col], bins=25, color="#e76f51", alpha=0.6, label="Cancelled (1)")
        plt.title(title)
        plt.xlabel(col)
        plt.ylabel("Member Count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"eda_{col.lower()}.png", dpi=150)
        plt.close()


def train_and_benchmark(
    data_path: Path,
    artifacts_dir: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run full training, CV tuning, evaluation, and artifact export."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(data_path)
    validate_columns(raw_df.columns, require_target=True)

    df = add_engineered_features(raw_df)
    save_eda_plots(df, artifacts_dir)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results: Dict[str, Any] = {}
    best_name = ""
    best_roc_auc = -1.0
    best_model = None

    for name, (pipeline, param_grid) in build_model_specs(random_state).items():
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        metrics = evaluate_model(search.best_estimator_, X_test, y_test)
        results[name] = {
            "cv_roc_auc": round(float(search.best_score_), 4),
            "best_params": search.best_params_,
            "test_metrics": metrics,
        }
        if metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = metrics["roc_auc"]
            best_name = name
            best_model = search.best_estimator_

    summary = {
        "dataset_rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "feature_count": int(X.shape[1]),
        "best_model": best_name,
        "models": results,
    }

    joblib.dump(best_model, artifacts_dir / "best_churn_model.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export feature importances if supported by the winning estimator
    clf = best_model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp_df = pd.DataFrame(
            {"feature": X.columns, "importance": clf.feature_importances_}
        ).sort_values("importance", ascending=False)
        imp_df.to_csv(artifacts_dir / "feature_importance.csv", index=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark gym churn models.")
    parser.add_argument("--data", type=Path, required=True, help="Path to gym_churn_us.csv")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts"),
        help="Directory for saved model, metrics, and plots",
    )
    args = parser.parse_args()

    summary = train_and_benchmark(args.data, args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
