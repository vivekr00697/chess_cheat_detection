import chess.pgn
import statistics
import pandas as pd
from pathlib import Path

path = Path(__file__).parent / "games.pgn"
rows = []   # each game side will become one row

with open(path, encoding="utf-8") as f:
    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break

        board = game.board()
        prev_clock = {True: None, False: None}
        times = {True: [], False: []}

        for node in game.mainline():
            mover = board.turn
            clock = node.clock()
            if clock is not None and prev_clock[mover] is not None:
                times[mover].append(prev_clock[mover] - clock)
            prev_clock[mover] = clock
            board.push(node.move)

        for side, name_key, elo_key in [(True, "White", "WhiteElo"),
                                        (False, "Black", "BlackElo")]:
            t = times[side]
            if len(t) < 2:      # need at least 2 moves to measure variation
                continue
            rows.append({
                "player": game.headers.get(name_key, "?"),
                "elo": game.headers.get(elo_key, "?"),
                "moves": len(t),
                "avg_time": round(statistics.mean(t), 2),
                "time_spread": round(statistics.stdev(t), 2),
            })

df = pd.DataFrame(rows)
print(df)