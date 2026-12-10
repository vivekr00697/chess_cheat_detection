import requests
from pathlib import Path

HEADERS = {"User-Agent": "chess-cheat-detector (learning project)"}
names = set()

# Top players in several game modes
for mode in ["bullet", "blitz", "rapid", "classical"]:
    r = requests.get(f"https://lichess.org/api/player/top/200/{mode}",
                     headers={**HEADERS, "Accept": "application/vnd.lichess.v3+json"})
    r.raise_for_status()
    for user in r.json()["users"]:
        names.add(user["username"])

print("Usernames collected:", len(names))
Path(__file__).parent.joinpath("usernames.txt").write_text(
    "\n".join(sorted(names)), encoding="utf-8")