import time
import requests
import pandas as pd
from pathlib import Path

HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
folder = Path(__file__).parent
cache_path = folder / "label_cache.csv"

df = pd.read_csv(folder / "features_flagged_file.csv")
names = sorted(df["player"].unique())

# Load earlier progress: 1 = flagged, 0 = not flagged, -1 = account not found
cache = {}
if cache_path.exists():
    old = pd.read_csv(cache_path)
    cache = dict(zip(old["player"], old["status"]))

todo = [n for n in names if n not in cache]
print(f"Players total: {len(names)} | already checked: {len(cache)} | to check: {len(todo)}")

BATCH = 300
for i in range(0, len(todo), BATCH):
    batch = todo[i:i + BATCH]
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
        break

    returned = {u["id"]: int(bool(u.get("tosViolation"))) for u in r.json()}
    for n in batch:
        cache[n] = returned.get(n.lower(), -1)

    # save progress after every batch
    pd.DataFrame({"player": list(cache), "status": list(cache.values())}).to_csv(
        cache_path, index=False)
    print(f"Checked {min(i + BATCH, len(todo))} of {len(todo)}")
    time.sleep(5)    # slower than before

# Build the labeled table
df["status"] = df["player"].map(cache)
df = df[df["status"] >= 0].copy()
df["flagged"] = df["status"]
df = df.drop(columns="status")

print("Rows kept:", len(df))
print(df["flagged"].value_counts())
cols = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"]
print(df.groupby("flagged")[cols].mean().round(2))
df.to_csv(folder / "features_labeled.csv", index=False)