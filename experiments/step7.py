import chess.pgn
import requests
from pathlib import Path

path = Path(__file__).parent / "games.pgn"
names = set()

with open(path, encoding="utf-8") as f:
    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break
        names.add(game.headers["White"])
        names.add(game.headers["Black"])

print("Usernames found:", len(names))

response = requests.post(
    "https://lichess.org/api/users",
    data=",".join(names),
    headers={"User-Agent": "chess-cheat-detector (learning project)"},
)
print("Status:", response.status_code)
response.raise_for_status()

for user in response.json():
    flagged = user.get("tosViolation", False)
    print(f"{user['username']:20} flagged: {flagged}")