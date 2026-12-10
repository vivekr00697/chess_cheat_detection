"""Repeated, player-grouped evaluation for the chess cheat detector.

Run from the repository root:
    python src/evaluate_grouped_cv.py

This evaluates models only. It does not train or overwrite the deployment model.
The fixed 0.50 threshold is a diagnostic operating point, not a recommended
real-world enforcement threshold.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "features_public.csv"
OUTPUT_PATH = ROOT / "reports" / "cv_metrics.json"

SEEDS = (42, 123, 2026)
N_SPLITS = 5
THRESHOLD = 0.50

BASE_FEATURES = [
    "elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"
]
FULL_FEATURES = BASE_FEATURES + [
    "time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"
]

METRIC_NAMES = (
    "roc_auc", "accuracy", "balanced_accuracy",
    "precision_at_050", "recall_at_050", "f1_at_050"
)


def make_models():
    return {
        "Logistic regression (all features)": (
            make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight=None),
            ),
            FULL_FEATURES,
        ),
        "Random forest (baseline features)": (
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=30,
                random_state=42,
                n_jobs=-1,
            ),
            BASE_FEATURES,
        ),
        "Random forest (all features)": (
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=30,
                random_state=42,
                n_jobs=-1,
            ),
            FULL_FEATURES,
        ),
    }


def load_and_validate():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run the feature and labeling steps first."
        )

    df = pd.read_csv(DATA_PATH)
    required = set(FULL_FEATURES + ["flagged", "player_id"])
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    if df[["flagged", "player_id"]].isna().any().any():
        raise ValueError("flagged/player_id contains missing values.")

    labels = set(df["flagged"].unique())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary labels 0 and 1; found {sorted(labels)}.")

    # Every game row for one player must carry the same account-level label.
    labels_per_player = df.groupby("player_id", dropna=False)["flagged"].nunique()
    inconsistent = labels_per_player[labels_per_player != 1]
    if not inconsistent.empty:
        raise ValueError(
            f"{len(inconsistent)} player_id groups have inconsistent labels. "
            "Resolve the grouping/labeling issue before evaluation."
        )

    # Fail clearly instead of allowing NaN/inf values to break a model mid-run.
    feature_values = df[FULL_FEATURES].replace([np.inf, -np.inf], np.nan)
    missing_counts = feature_values.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]
    if not missing_counts.empty:
        raise ValueError(
            "Missing/non-finite feature values detected: "
            + missing_counts.to_dict().__str__()
        )

    player_label_counts = df.drop_duplicates("player_id")["flagged"].value_counts()
    if (player_label_counts < N_SPLITS).any():
        raise ValueError(
            "Not enough distinct players in one class for "
            f"{N_SPLITS}-fold grouped stratification: {player_label_counts.to_dict()}"
        )

    return df


def evaluate_fold(model, features, train_idx, test_idx, df):
    X_train = df.iloc[train_idx][features]
    y_train = df.iloc[train_idx]["flagged"]
    X_test = df.iloc[test_idx][features]
    y_test = df.iloc[test_idx]["flagged"]

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError(
            "A CV fold contains only one class. Reduce the number of folds "
            "or inspect the number of distinct players per class."
        )

    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "precision_at_050": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall_at_050": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_at_050": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist(),
        "test_rows": int(len(test_idx)),
        "test_players": int(df.iloc[test_idx]["player_id"].nunique()),
        "test_class_counts": {
            str(k): int(v) for k, v in y_test.value_counts().sort_index().items()
        },
    }


def main():
    df = load_and_validate()
    y = df["flagged"]
    groups = df["player_id"]

    print(f"Rows: {len(df):,}")
    print(f"Distinct players: {groups.nunique():,}")
    print(f"Rows by label: {y.value_counts().sort_index().to_dict()}")
    print(f"Distinct players by label: "
          f"{df.drop_duplicates('player_id')['flagged'].value_counts().sort_index().to_dict()}")
    print(
        f"Running {len(SEEDS)} repeats x {N_SPLITS} folds. "
        "Each player's rows stay together within every repeat."
    )

    all_results = {}
    for model_name, (prototype, features) in make_models().items():
        fold_results = []
        for seed in SEEDS:
            splitter = StratifiedGroupKFold(
                n_splits=N_SPLITS, shuffle=True, random_state=seed
            )
            for fold_number, (train_idx, test_idx) in enumerate(
                splitter.split(df[features], y, groups), start=1
            ):
                # Recreate the estimator for every fold to avoid carrying fitted state.
                model = make_models()[model_name][0]
                result = evaluate_fold(
                    model, features, train_idx, test_idx, df
                )
                result["seed"] = seed
                result["fold"] = fold_number
                fold_results.append(result)
                print(
                    f"{model_name} | seed={seed} fold={fold_number} | "
                    f"AUC={result['roc_auc']:.3f} "
                    f"precision={result['precision_at_050']:.3f} "
                    f"recall={result['recall_at_050']:.3f}"
                )

        summary = {}
        for metric in METRIC_NAMES:
            values = [row[metric] for row in fold_results]
            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
            }

        all_results[model_name] = {
            "features": features,
            "threshold_for_classification_metrics": THRESHOLD,
            "summary_mean_and_std_across_folds": summary,
            "folds": fold_results,
        }

    output = {
        "method": "StratifiedGroupKFold",
        "n_splits": N_SPLITS,
        "repeats": len(SEEDS),
        "seeds": list(SEEDS),
        "group_column": "player_id",
        "positive_label": 1,
        "classification_threshold": THRESHOLD,
        "notes": [
            "All rows for a player are kept in one fold within each repeat.",
            "Mean and standard deviation describe variation across folds; they are not formal confidence intervals.",
            "Precision, recall, F1, and confusion matrices at 0.50 are dataset-specific because this dataset is selected and has a non-representative class prevalence.",
            "Unflagged accounts are not verified honest, and labels are noisy.",
            "This evaluates player separation, not game-level independence: two opponents from the same game may be assigned to different folds.",
            "This script does not select a decision threshold or make cheating determinations.",
        ],
        "models": all_results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nSaved repeated grouped-CV results to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
