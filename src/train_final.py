"""Train the demo model and save descriptive player-held-out reference scores."""
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = [
    "elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate",
    "time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late",
]


def make_forest():
    return RandomForestClassifier(
        n_estimators=300, min_samples_leaf=30, random_state=SEED, n_jobs=-1
    )


def main():
    data_path = ROOT / "data" / "processed" / "features_public.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    required = set(FEATURES + ["flagged", "player_id"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if df[FEATURES + ["flagged", "player_id"]].isna().any().any():
        raise ValueError("Training data contains missing feature, label, or player values.")
    if set(df["flagged"].unique()) != {0, 1}:
        raise ValueError("Training labels must contain both 0 and 1.")

    labels = df["flagged"].astype(int)
    groups = df["player_id"]
    train_idx, held_idx = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
        .split(df, labels, groups)
    )

    reference_model = make_forest().fit(
        df.iloc[train_idx][FEATURES], labels.iloc[train_idx]
    )
    held_scores = pd.Series(
        reference_model.predict_proba(df.iloc[held_idx][FEATURES])[:, 1],
        index=held_idx,
    )
    held_labels = labels.iloc[held_idx]
    if held_labels.nunique() != 2:
        raise RuntimeError(
            "The held-out player split has only one class; cannot compute both references."
        )
    reference_scores = {
        "unflagged": float(held_scores[held_labels == 0].mean()),
        "flagged": float(held_scores[held_labels == 1].mean()),
    }

    # Demo model is refit on all available rows after reference-score calculation.
    final_model = make_forest().fit(df[FEATURES], labels)
    medians = df.assign(flagged=labels).groupby("flagged")[FEATURES].median()

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": final_model,
        "features": FEATURES,
        "median_unflagged": medians.loc[0].to_dict(),
        "median_flagged": medians.loc[1].to_dict(),
        "ref_scores": reference_scores,
        "target_description": (
            "Lichess account-level tosViolation flag; not a verified chess-engine-cheating label"
        ),
        "reference_split": (
            "Single player-grouped holdout; game-level independence is not guaranteed"
        ),
    }, model_dir / "model.joblib")

    print("Saved models/model.joblib")
    print("Player-held-out reference score, unflagged rows:",
          round(reference_scores["unflagged"], 3))
    print("Player-held-out reference score, flagged rows:",
          round(reference_scores["flagged"], 3))
    print("These are dataset reference scores, not cheating probabilities.")


if __name__ == "__main__":
    main()
