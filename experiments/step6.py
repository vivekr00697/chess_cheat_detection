import chess
import chess.engine
import chess.pgn
import statistics
import pandas as pd
from pathlib import Path

STOCKFISH_PATH = r"C:\Users\vivek\OneDrive\Desktop\chess_cheat_detector\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe"
MAX_PLIES = 80     # analyse at most the first 80 half-moves
SKIP_PLIES = 10    # ignore opening theory when measuring accuracy

path = Path(__file__).parent / "games.pgn"
engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
rows = []

with open(path, encoding="utf-8") as f:
    while True:
        game = chess.pgn.read_game(f)
        if game is None:
            break

        nodes = list(game.mainline())[:MAX_PLIES]

        # 1) Stockfish score of every position (depth-based = repeatable)
        evals = []
        b = game.board()
        for node in nodes:
            info = engine.analyse(b, chess.engine.Limit(depth=12))
            evals.append(info["score"].pov(b.turn).score(mate_score=10000))
            b.push(node.move)
        if b.is_checkmate():
            evals.append(-10000)
        elif b.is_game_over():
            evals.append(0)
        else:
            info = engine.analyse(b, chess.engine.Limit(depth=12))
            evals.append(info["score"].pov(b.turn).score(mate_score=10000))

        # 2) Collect timing and loss per side
        losses = {True: [], False: []}
        times = {True: [], False: []}
        prev_clock = {True: None, False: None}
        b = game.board()
        for i, node in enumerate(nodes):
            mover = b.turn
            clock = node.clock()
            if clock is not None and prev_clock[mover] is not None:
                times[mover].append(prev_clock[mover] - clock)
            prev_clock[mover] = clock
            if i >= SKIP_PLIES:
                losses[mover].append(max(0, min(evals[i] + evals[i + 1], 1000)))
            b.push(node.move)

        # 3) One row per player per game
        for side, name_key, elo_key in [(True, "White", "WhiteElo"),
                                        (False, "Black", "BlackElo")]:
            if len(losses[side]) < 5 or len(times[side]) < 5:
                continue
            rows.append({
                "player": game.headers.get(name_key, "?"),
                "elo": game.headers.get(elo_key, "?"),
                "time_control": game.headers.get("TimeControl", "?"),
                "avg_time": round(statistics.mean(times[side]), 2),
                "time_spread": round(statistics.stdev(times[side]), 2),
                "avg_loss": round(statistics.mean(losses[side]), 1),
                "best_rate": round(sum(l <= 5 for l in losses[side]) / len(losses[side]), 2),
            })

engine.quit()
df = pd.DataFrame(rows)
print(df)
df.to_csv(Path(__file__).parent / "features.csv", index=False)