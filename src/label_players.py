"""Label players via the Lichess API and write an anonymized dataset.
status: 1 = flagged (tosViolation), 0 = open and unflagged, -1 = closed/unknown (dropped)."""
import time
import requests
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CACHE = PROCESSED / "label_cache.csv"
HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
BATCH = 300


def fetch_users(batch):
    while True:
        try:
            r = requests.post("https://lichess.org/api/users",
                              data=",".join(batch), headers=HEADERS, timeout=30)
        except requests.exceptions.RequestException:
            print("Connection problem, retrying in 30 seconds...")
            time.sleep(30)
            continue
        if r.status_code == 429:
            print("Rate limited, waiting 60 seconds...")
            time.sleep(60)
            continue
        r.raise_for_status()
        return r.json()


def main():
    df = pd.read_csv(PROCESSED / "features_raw.csv")
    names = sorted(df["player"].unique())

    cache = {}
    if CACHE.exists():
        old = pd.read_csv(CACHE)
        cache = dict(zip(old["player"], old["status"]))
    todo = [n for n in names if n not in cache]
    print(f"Players: {len(names)} | cached: {len(cache)} | to check: {len(todo)}")

    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        status = {}
        for u in fetch_users(batch):
            if u.get("tosViolation"):
                status[u["id"]] = 1
            elif u.get("disabled"):
                status[u["id"]] = -1
            else:
                status[u["id"]] = 0
        for n in batch:
            cache[n] = status.get(n.lower(), -1)
        pd.DataFrame({"player": list(cache), "status": list(cache.values())}).to_csv(CACHE, index=False)
        print(f"Checked {min(i + BATCH, len(todo))} of {len(todo)}")
        time.sleep(5)

    df["status"] = df["player"].map(cache)
    df = df[df["status"] >= 0].copy()
    df["flagged"] = df["status"].astype(int)
    df = df.drop(columns="status")
    df.to_csv(PROCESSED / "features_labeled.csv", index=False)

    # Public version: no usernames, no game IDs
    pub = df.copy()
    pub["player_id"] = pub["player"].factorize()[0]
    pub = pub.drop(columns=["player", "game_id"])
    pub.to_csv(PROCESSED / "features_public.csv", index=False)
    print("Rows:", len(pub))
    print(pub["flagged"].value_counts())


if __name__ == "__main__":
    main()