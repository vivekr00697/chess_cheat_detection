import chess.pgn
from pathlib import Path

FILENAME = "lichess_db_standard_rated_2026-05_flagged_games.pgn"
path = Path(__file__).parent / FILENAME

with open(path, encoding="utf-8") as f:
    for n in range(3):
        game = chess.pgn.read_game(f)
        h = game.headers
        print(h["White"], h["WhiteElo"], "vs", h["Black"], h["BlackElo"],
              "| time control:", h.get("TimeControl"))
        for node in list(game.mainline())[:6]:
            print("   ", node.san(), "| eval:", node.eval(), "| clock:", node.clock())
        print()