"""Label players and create local-evaluation and public model datasets.

The local evaluation file contains pseudonymous player IDs and game IDs, never
usernames. It is ignored by git. The public CSV retains pseudonymous player IDs for
player-grouped evaluation, but excludes usernames and game IDs.
"""
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CACHE = PROCESSED / "label_cache.csv"
HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
BATCH = 300

BASE_FEATURES = [
    "elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"
]
FULL_FEATURES = BASE_FEATURES + [
    "time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"
]


def fetch_users(batch):
    while True:
        try:
            response = requests.post(
                "https://lichess.org/api/users",
                data=",".join(batch),
                headers=HEADERS,
                timeout=30,
            )
        except requests.exceptions.RequestException:
            print("Connection problem, retrying in 30 seconds...")
            time.sleep(30)
            continue
        if response.status_code == 429:
            print("Rate limited, waiting 60 seconds...")
            time.sleep(60)
            continue
        response.raise_for_status()
        return response.json()


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    raw_path = PROCESSED / "features_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} is missing. Run src/build_features.py first."
        )

    df = pd.read_csv(raw_path)
    required = set(FULL_FEATURES + ["player", "game_id"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Raw feature dataset is missing columns: {missing}")

    df["player"] = df["player"].astype(str).str.strip().str.lower()
    df["game_id"] = df["game_id"].astype(str).str.strip()
    if (df["player"].isin(["", "?"])).any() or (df["game_id"].isin(["", "?"])).any():
        raise ValueError("Raw data contains missing player or game identifiers.")
    if df.duplicated(["player", "game_id"]).any():
        raise ValueError("Raw data contains duplicate player-game rows.")

    names = sorted(df["player"].unique())
    cache = {}
    if CACHE.exists():
        old = pd.read_csv(CACHE)
        if {"player", "status"}.issubset(old.columns):
            old["player"] = old["player"].astype(str).str.strip().str.lower()
            cache = dict(zip(old["player"], old["status"].astype(int)))

    todo = [name for name in names if name not in cache]
    print(f"Players: {len(names):,} | cached: {len(cache):,} | to check: {len(todo):,}")

    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        status = {}
        for user in fetch_users(batch):
            user_id = str(user.get("id", "")).lower()
            if user.get("tosViolation"):
                status[user_id] = 1
            elif user.get("disabled"):
                status[user_id] = -1
            else:
                status[user_id] = 0

        for name in batch:
            cache[name] = status.get(name, -1)

        pd.DataFrame({
            "player": list(cache.keys()),
            "status": list(cache.values()),
        }).to_csv(CACHE, index=False)
        print(f"Checked {min(start + BATCH, len(todo)):,} of {len(todo):,}")
        time.sleep(5)

    df["status"] = df["player"].map(cache)
    df = df[df["status"].isin([0, 1])].copy()
    if df.empty:
        raise RuntimeError("No rows remain after removing unknown/closed accounts.")

    df["flagged"] = df["status"].astype(int)
    df = df.drop(columns="status")
    df["player_id"] = pd.factorize(df["player"], sort=True)[0].astype(int)
    # Preserve the full labelled intermediate locally; it contains usernames.
    df.to_csv(PROCESSED / "features_labeled.csv", index=False)

    evaluation_columns = [
        "game_id", "player_id", "flagged", "time_control"
    ] + FULL_FEATURES
    df[evaluation_columns].to_csv(
        PROCESSED / "features_evaluation.csv", index=False
    )

    # Keep the existing pseudonymous player_id for player-grouped evaluation.
    # Never publish usernames or game IDs.
    public = df[FULL_FEATURES + ["time_control", "player_id", "flagged"]].copy()
    public.to_csv(PROCESSED / "features_public.csv", index=False)

    print(f"Rows retained: {len(public):,}")
    print(f"Players retained: {df['player_id'].nunique():,}")
    print(f"Games retained: {df['game_id'].nunique():,}")
    print(f"Label counts: {public['flagged'].value_counts().sort_index().to_dict()}")
    print(f"Public dataset: {PROCESSED / 'features_public.csv'}")
    print(f"Local evaluation dataset: {PROCESSED / 'features_evaluation.csv'}")


if __name__ == "__main__":
    main()
