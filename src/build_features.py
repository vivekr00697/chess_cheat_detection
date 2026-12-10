"""Build per-player-per-game features from the evaluated Lichess PGN."""
import statistics
from pathlib import Path

import chess.pgn
import pandas as pd

FILENAME = "lichess_db_standard_rated_2026-05_flagged_games.pgn"
MAX_GAMES = 20000
SKIP_PLIES = 10

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "raw" / FILENAME
OUTPUT_PATH = ROOT / "data" / "processed" / "features_raw.csv"


def white_cp(node):
    ev = node.eval()
    return None if ev is None else ev.white().score(mate_score=10000)


def parse_elo(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def longest_streak(losses):
    best = current = 0
    for value in losses:
        current = current + 1 if value <= 5 else 0
        best = max(best, current)
    return best


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"PGN file not found: {INPUT_PATH}")

    rows = []
    skipped_missing_game_id = 0
    with INPUT_PATH.open(encoding="utf-8") as pgn_file:
        for _ in range(MAX_GAMES):
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break

            headers = game.headers
            site = headers.get("Site", "").strip()
            game_id = site.rstrip("/").split("/")[-1] if site else ""
            if not game_id or game_id == "?":
                skipped_missing_game_id += 1
                continue

            try:
                base, increment = [int(value) for value in headers.get("TimeControl", "").split("+")]
            except (ValueError, TypeError):
                continue

            nodes = list(game.mainline())
            if len(nodes) < 30:
                continue

            losses = {True: [], False: []}
            balanced = {True: [], False: []}
            times = {True: [], False: []}
            previous_clock = {True: None, False: None}
            previous_eval = None

            board = game.board()
            for index, node in enumerate(nodes):
                mover = board.turn
                clock = node.clock()
                if clock is not None and previous_clock[mover] is not None:
                    times[mover].append(
                        max(0, previous_clock[mover] - clock + increment)
                    )
                previous_clock[mover] = clock

                current_eval = white_cp(node)
                if (
                    index >= SKIP_PLIES
                    and current_eval is not None
                    and previous_eval is not None
                ):
                    loss = (
                        previous_eval - current_eval
                        if mover
                        else current_eval - previous_eval
                    )
                    loss = max(0, min(loss, 1000))
                    losses[mover].append(loss)
                    before_move = previous_eval if mover else -previous_eval
                    if abs(before_move) <= 150:
                        balanced[mover].append(loss)

                previous_eval = current_eval
                board.push(node.move)

            for side, name_key, elo_key in (
                (True, "White", "WhiteElo"),
                (False, "Black", "BlackElo"),
            ):
                player = headers.get(name_key, "").strip().lower()
                if not player or player == "?":
                    continue
                player_losses = losses[side]
                player_times = times[side]
                balanced_losses = balanced[side]
                if len(player_losses) < 8 or len(player_times) < 8:
                    continue

                third = max(3, len(player_losses) // 3)
                mean_time = statistics.mean(player_times)
                rows.append({
                    "game_id": game_id,
                    "player": player,
                    "elo": parse_elo(headers.get(elo_key, 0)),
                    "time_control": headers["TimeControl"],
                    "avg_time": round(mean_time, 2),
                    "time_spread": round(statistics.stdev(player_times), 2),
                    "time_cv": (
                        round(statistics.stdev(player_times) / mean_time, 3)
                        if mean_time > 0 else 0
                    ),
                    "avg_loss": round(statistics.mean(player_losses), 1),
                    "median_loss": statistics.median(player_losses),
                    "best_rate": round(
                        sum(value <= 5 for value in player_losses) / len(player_losses), 2
                    ),
                    "blunder_rate": round(
                        sum(value >= 100 for value in player_losses) / len(player_losses), 2
                    ),
                    "max_best_streak": longest_streak(player_losses),
                    "loss_balanced": round(
                        statistics.mean(balanced_losses)
                        if len(balanced_losses) >= 3
                        else statistics.mean(player_losses),
                        1,
                    ),
                    "loss_late": round(statistics.mean(player_losses[-third:]), 1),
                })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No usable player-game rows were extracted from the PGN.")
    duplicate_count = int(df.duplicated(["player", "game_id"]).sum())
    if duplicate_count:
        raise RuntimeError(
            f"Found {duplicate_count} duplicate player-game rows; refusing to write data."
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Rows: {len(df):,}")
    print(f"Unique players: {df['player'].nunique():,}")
    print(f"Unique games: {df['game_id'].nunique():,}")
    print(f"Games skipped because Site/game ID was missing: {skipped_missing_game_id:,}")
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
