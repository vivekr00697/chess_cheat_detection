"""Evaluate player-, game-, and jointly independent validation protocols.

Run after build_features.py and label_players.py:
    python src/build_features.py
    python src/label_players.py
    python src/evaluate_independence.py

The local evaluation CSV contains pseudonymous player IDs and game IDs, but no
usernames. It is ignored by git. The public CSV retains player_id for grouped
validation but excludes usernames and game IDs.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "features_evaluation.csv"
OUTPUT_PATH = ROOT / "reports" / "independence_metrics.json"

SEEDS = (42, 123, 2026)
N_SPLITS = 5
BASE_FEATURES = [
    "elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"
]
FULL_FEATURES = BASE_FEATURES + [
    "time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"
]


def make_models():
    return {
        "Logistic regression (all features)": (
            lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            FULL_FEATURES,
        ),
        "Random forest (baseline features)": (
            lambda: RandomForestClassifier(
                n_estimators=300, min_samples_leaf=30, random_state=42, n_jobs=-1
            ),
            BASE_FEATURES,
        ),
        "Random forest (all features)": (
            lambda: RandomForestClassifier(
                n_estimators=300, min_samples_leaf=30, random_state=42, n_jobs=-1
            ),
            FULL_FEATURES,
        ),
    }


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} is missing. Rebuild the data with "
            "'python src/build_features.py' and 'python src/label_players.py'."
        )
    df = pd.read_csv(DATA_PATH)
    required = set(FULL_FEATURES + ["flagged", "player_id", "game_id"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Evaluation dataset is missing columns: {missing}")

    for column in ("player_id", "game_id"):
        if df[column].isna().any():
            raise ValueError(f"{column} contains missing values.")
        df[column] = df[column].astype(str).str.strip()
        if (df[column] == "").any():
            raise ValueError(f"{column} contains empty identifiers.")

    labels = pd.to_numeric(df["flagged"], errors="coerce")
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("flagged must contain exactly the binary labels 0 and 1.")
    df["flagged"] = labels.astype(int)

    duplicate_rows = int(df.duplicated(["player_id", "game_id"]).sum())
    if duplicate_rows:
        raise ValueError(
            f"Found {duplicate_rows} duplicate player-game rows. "
            "Resolve duplicates before evaluation."
        )
    labels_per_player = df.groupby("player_id")["flagged"].nunique()
    if (labels_per_player != 1).any():
        raise ValueError("At least one player has inconsistent account-level labels.")
    players_per_game = df.groupby("game_id")["player_id"].nunique()
    if (players_per_game > 2).any():
        raise ValueError("At least one game_id is associated with more than two players.")

    features = df[FULL_FEATURES].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    if features.isna().any().any():
        counts = features.isna().sum()
        raise ValueError(f"Missing/non-finite feature values: {counts[counts > 0].to_dict()}")
    df[FULL_FEATURES] = features
    return df


def connected_components(df):
    """Connected components in the bipartite graph of players and games."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left, right):
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for player, game in zip(df["player_id"], df["game_id"]):
        union("player:" + player, "game:" + game)

    roots = [find("player:" + player) for player in df["player_id"]]
    codes, _ = pd.factorize(np.asarray(roots, dtype=object), sort=True)
    return pd.Series(codes, index=df.index, name="component_id")


def make_splits(df, protocol, groups):
    """Build grouped folds and record cross-fold player/game overlap."""
    grouped = df.assign(_group=np.asarray(groups))
    group_labels = grouped.groupby("_group")["flagged"].agg(set)
    positive_groups = sum(1 in labels for labels in group_labels)
    negative_groups = sum(0 in labels for labels in group_labels)
    if min(positive_groups, negative_groups) < N_SPLITS:
        return None, (
            f"Only {positive_groups} groups contain positive rows and "
            f"{negative_groups} contain negative rows; {N_SPLITS} folds are not supportable."
        )

    splits = []
    for seed in SEEDS:
        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS, shuffle=True, random_state=seed
        )
        try:
            seed_splits = list(
                splitter.split(df[FULL_FEATURES], df["flagged"], groups)
            )
        except ValueError as exc:
            return None, f"Could not construct grouped folds: {exc}"

        for fold, (train_idx, test_idx) in enumerate(seed_splits, start=1):
            train = df.iloc[train_idx]
            test = df.iloc[test_idx]
            if train["flagged"].nunique() != 2 or test["flagged"].nunique() != 2:
                return None, (
                    f"seed={seed}, fold={fold} contains only one class; "
                    "ROC-AUC cannot be computed reliably for every fold."
                )

            player_overlap = len(set(train["player_id"]) & set(test["player_id"]))
            game_overlap = len(set(train["game_id"]) & set(test["game_id"]))
            if protocol == "player_disjoint" and player_overlap:
                raise AssertionError("Player-grouped split overlaps player IDs.")
            if protocol == "game_disjoint" and game_overlap:
                raise AssertionError("Game-grouped split overlaps game IDs.")
            if protocol == "player_and_game_disjoint" and (player_overlap or game_overlap):
                raise AssertionError("Component split overlaps player or game IDs.")

            splits.append({
                "seed": seed,
                "fold": fold,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "train_players": int(train["player_id"].nunique()),
                "test_players": int(test["player_id"].nunique()),
                "train_games": int(train["game_id"].nunique()),
                "test_games": int(test["game_id"].nunique()),
                "player_overlap": int(player_overlap),
                "game_overlap": int(game_overlap),
                "test_class_counts": {
                    str(k): int(v)
                    for k, v in test["flagged"].value_counts().sort_index().items()
                },
            })
    return splits, None


def evaluate_protocol(df, protocol, groups):
    splits, reason = make_splits(df, protocol, groups)
    if reason:
        return {"status": "not_feasible", "reason": reason}

    model_results = {}
    for model_name, (factory, features) in make_models().items():
        folds = []
        for split in splits:
            train_idx, test_idx = split["train_idx"], split["test_idx"]
            model = factory()
            model.fit(df.iloc[train_idx][features], df.iloc[train_idx]["flagged"])
            probabilities = model.predict_proba(df.iloc[test_idx][features])[:, 1]
            auc = float(roc_auc_score(df.iloc[test_idx]["flagged"], probabilities))
            folds.append({
                key: value for key, value in split.items()
                if key not in {"train_idx", "test_idx"}
            } | {"roc_auc": auc})

        aucs = [fold["roc_auc"] for fold in folds]
        model_results[model_name] = {
            "mean_roc_auc": float(np.mean(aucs)),
            "std_roc_auc_sample": float(np.std(aucs, ddof=1)),
            "min_roc_auc": float(np.min(aucs)),
            "max_roc_auc": float(np.max(aucs)),
            "folds": folds,
        }
    return {"status": "evaluated", "models": model_results}


def main():
    df = load_data()
    components = connected_components(df)
    print(f"Rows: {len(df):,}")
    print(f"Players: {df['player_id'].nunique():,}")
    print(f"Games: {df['game_id'].nunique():,}")
    print(f"Player-game connected components: {components.nunique():,}")
    print(f"Rows by label: {df['flagged'].value_counts().sort_index().to_dict()}")

    protocols = {
        "player_disjoint": df["player_id"].to_numpy(),
        "game_disjoint": df["game_id"].to_numpy(),
        "player_and_game_disjoint": components.to_numpy(),
    }
    output = {
        "dataset": {
            "rows": int(len(df)),
            "players": int(df["player_id"].nunique()),
            "games": int(df["game_id"].nunique()),
            "connected_components": int(components.nunique()),
            "label_counts": {
                str(k): int(v)
                for k, v in df["flagged"].value_counts().sort_index().items()
            },
        },
        "configuration": {
            "splitter": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "seeds": list(SEEDS),
            "repeats": len(SEEDS),
            "primary_metric": "ROC-AUC",
            "features": FULL_FEATURES,
        },
        "protocols": {},
        "interpretation": [
            "Player-disjoint validation keeps every player's rows together, but games may overlap through an opponent's row.",
            "Game-disjoint validation keeps each game together, but players may appear in different folds through different games.",
            "Player-and-game-disjoint validation groups connected components of the bipartite player-game graph. It is marked not feasible if there are too few independent components for five-fold stratification.",
            "The protocols answer different generalization questions; their scores are not directly interchangeable.",
            "Labels are noisy account-level Lichess tosViolation statuses, not verified chess-engine-cheating labels.",
            "The data contains only games selected from a flagged-account dataset, so its class prevalence and metrics do not represent the general Lichess population.",
            "Fold standard deviation is descriptive variation, not a formal confidence interval.",
        ],
    }

    for protocol, groups in protocols.items():
        print(f"\nEvaluating {protocol}...")
        result = evaluate_protocol(df, protocol, groups)
        output["protocols"][protocol] = result
        if result["status"] != "evaluated":
            print("Not feasible:", result["reason"])
            continue
        for model_name, metrics in result["models"].items():
            print(
                f"{model_name}: AUC={metrics['mean_roc_auc']:.4f} "
                f"+/- {metrics['std_roc_auc_sample']:.4f}"
            )
        folds = result["models"]["Random forest (all features)"]["folds"]
        print(
            "RF all-features maximum overlap across folds: "
            f"players={max(row['player_overlap'] for row in folds)}, "
            f"games={max(row['game_overlap'] for row in folds)}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nSaved results to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
