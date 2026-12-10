import io
import chess.pgn
import zstandard
from pathlib import Path

FILENAME = "lichess_db_standard_rated_2015-01.pgn.zst"   # <- put your real filename
MAX_GAMES = 50000

path = Path(__file__).parent / FILENAME
names = set()

with open(path, "rb") as raw:
    reader = zstandard.ZstdDecompressor().stream_reader(raw)
    text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

    for count in range(MAX_GAMES):
        game = chess.pgn.read_game(text)
        if game is None:
            break
        for key in ("White", "Black"):
            name = game.headers.get(key, "?")
            if name != "?":
                names.add(name)

print("Games read:", count + 1)
print("Unique usernames:", len(names))

out = Path(__file__).parent / "usernames.txt"
out.write_text("\n".join(sorted(names)), encoding="utf-8")
print("Saved to usernames.txt")