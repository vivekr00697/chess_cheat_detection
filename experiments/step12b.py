import time
import requests
import pandas as pd
from pathlib import Path

HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
folder = Path(__file__).parent
cache_path = folder / "label_cache.csv"

cache = pd.read_csv(cache_path)
recheck = cache[cache["status"] == 0]["player"].tolist()
print("Players labeled honest that need rechecking:", len(recheck))

new_status = {}
BATCH = 300
for i in range(0, len(recheck), BATCH):
    batch = recheck[i:i + BATCH]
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

    returned = {}
    for u in r.json():
        if u.get("tosViolation"):
            returned[u["id"]] = 1
        elif u.get("disabled"):
            returned[u["id"]] = -1      # closed account: label unknown
        else:
            returned[u["id"]] = 0       # open account, not flagged
    for n in batch:
        new_status[n] = returned.get(n.lower(), -1)

    # save progress
    cache["status"] = cache.apply(
        lambda row: new_status.get(row["player"], row["status"]), axis=1)
    cache.to_csv(cache_path, index=False)
    print(f"Rechecked {min(i + BATCH, len(recheck))} of {len(recheck)}")
    time.sleep(5)

print(cache["status"].value_counts())

# Rebuild the labeled table, keeping only players with a known label
df = pd.read_csv(folder / "features_flagged_file.csv")
df["status"] = df["player"].map(dict(zip(cache["player"], cache["status"])))
df = df[df["status"] >= 0].copy()
df["flagged"] = df["status"]
df = df.drop(columns="status")

print("Rows kept:", len(df))
print(df["flagged"].value_counts())
cols = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"]
print(df.groupby("flagged")[cols].mean().round(2))
df.to_csv(folder / "features_labeled.csv", index=False)