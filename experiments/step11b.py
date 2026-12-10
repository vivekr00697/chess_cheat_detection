import chess.pgn
import statistics
import pandas as pd
from pathlib import Path

FILENAME = "lichess_db_standard_rated_2026-05_flagged_games.pgn"
MAX_GAMES = 20000
SKIP_PLIES = 10

folder = Path(__file__).parent
path = folder / FILENAME


def white_cp(node):
    ev = node.eval()
    return None if ev is None else ev.white().score(mate_score=10000)


def longest_streak(losses):
    best = cur = 0
    for x in losses:
        cur = cur + 1 if x <= 5 else 0
        best = max(best, cur)
    return best


rows = []
with open(path, encoding="utf-8") as f:
    for _ in range(MAX_GAMES):
        game = chess.pgn.read_game(f)
        if game is None:
            break
        h = game.headers
        try:
            base, inc = [int(x) for x in h.get("TimeControl", "").split("+")]
        except ValueError:
            continue
        nodes = list(game.mainline())
        if len(nodes) < 30:
            continue

        losses = {True: [], False: []}
        balanced = {True: [], False: []}
        times = {True: [], False: []}
        prev_clock = {True: None, False: None}
        prev_eval = None

        board = game.board()
        for i, node in enumerate(nodes):
            mover = board.turn
            clock = node.clock()
            if clock is not None and prev_clock[mover] is not None:
                times[mover].append(max(0, prev_clock[mover] - clock + inc))
            prev_clock[mover] = clock

            cur = white_cp(node)
            if i >= SKIP_PLIES and cur is not None and prev_eval is not None:
                loss = prev_eval - cur if mover else cur - prev_eval
                loss = max(0, min(loss, 1000))
                losses[mover].append(loss)
                before = prev_eval if mover else -prev_eval   # mover's point of view
                if abs(before) <= 150:
                    balanced[mover].append(loss)
            prev_eval = cur
            board.push(node.move)

        for side, name_key, elo_key in [(True, "White", "WhiteElo"),
                                        (False, "Black", "BlackElo")]:
            l, t, b = losses[side], times[side], balanced[side]
            if len(l) < 8 or len(t) < 8:
                continue
            third = max(3, len(l) // 3)
            mean_t = statistics.mean(t)
            rows.append({
                "game_id": h.get("Site", "?").split("/")[-1],
                "player": h.get(name_key, "?"),
                "elo": int(h.get(elo_key, 0) or 0),
                "time_control": h["TimeControl"],
                "avg_time": round(mean_t, 2),
                "time_spread": round(statistics.stdev(t), 2),
                "time_cv": round(statistics.stdev(t) / mean_t, 3) if mean_t > 0 else 0,
                "avg_loss": round(statistics.mean(l), 1),
                "median_loss": statistics.median(l),
                "best_rate": round(sum(x <= 5 for x in l) / len(l), 2),
                "blunder_rate": round(sum(x >= 100 for x in l) / len(l), 2),
                "max_best_streak": longest_streak(l),
                "loss_balanced": round(statistics.mean(b) if len(b) >= 3 else statistics.mean(l), 1),
                "loss_late": round(statistics.mean(l[-third:]), 1),
            })

df = pd.DataFrame(rows)

# attach labels from the saved cache (1 = flagged, 0 = open and unflagged, -1 = unknown)
cache = pd.read_csv(folder / "label_cache.csv")
df["status"] = df["player"].map(dict(zip(cache["player"], cache["status"])))
df = df[df["status"] >= 0].copy()
df["flagged"] = df["status"].astype(int)
df = df.drop(columns="status")

print("Rows:", len(df))
print(df["flagged"].value_counts())
cols = ["avg_loss", "median_loss", "best_rate", "max_best_streak",
        "loss_balanced", "loss_late", "time_cv"]
print(df.groupby("flagged")[cols].mean().round(2))
df.to_csv(folder / "features_labeled_v2.csv", index=False)