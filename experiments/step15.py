import time
import requests
import pandas as pd
from pathlib import Path

HEADERS = {"User-Agent": "chess-cheat-detector (learning project)",
           "Accept": "application/x-chess-pgn"}
df = pd.read_csv(Path(__file__).parent / "features_labeled.csv")

flagged = df[df["flagged"] == 1]["player"].value_counts().index[:5]
honest = df[df["flagged"] == 0]["player"].value_counts().index[:3]

for group, names in [("FLAGGED", flagged), ("NOT FLAGGED", honest)]:
    for name in names:
        r = requests.get(f"https://lichess.org/api/games/user/{name}",
                         params={"max": 5, "evals": "true", "clocks": "true"},
                         headers=HEADERS, timeout=30)
        games = r.text.count("[Event ")
        with_evals = r.text.count("[%eval")
        print(f"{group:12} {name:22} status {r.status_code} | games {games} | eval marks {with_evals}")
        time.sleep(3)