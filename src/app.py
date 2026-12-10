"""Streamlit research demo: compare play patterns with a noisy Lichess label."""
import io
import statistics
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import joblib
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Chess play-pattern research demo", page_icon="♟️")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SF = (ROOT / "stockfish-windows-x86-64-universal" / "stockfish"
              / "stockfish-windows-x86-64-universal.exe")
HEADERS = {"User-Agent": "chess-cheat-detector (portfolio demo)",
           "Accept": "application/x-chess-pgn"}


@st.cache_resource
def load_bundle():
    model_path = ROOT / "models" / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'python src/train_final.py' first."
        )
    return joblib.load(model_path)


@st.cache_data(ttl=600, show_spinner=False)
def fetch_pgn(username, n):
    response = requests.get(
        f"https://lichess.org/api/games/user/{username}",
        params={"max": n, "rated": "true", "evals": "true", "clocks": "true",
                "perfType": "bullet,blitz,rapid,classical"},
        headers=HEADERS, timeout=60)
    if response.status_code == 404:
        raise ValueError("User not found (or the account is closed).")
    response.raise_for_status()
    return response.text


def longest_streak(losses):
    best = current = 0
    for value in losses:
        current = current + 1 if value <= 5 else 0
        best = max(best, current)
    return best


def terminal_cp(board):
    if board.is_checkmate():
        return -10000 if board.turn else 10000
    return 0


def get_evals(game, nodes, engine, depth):
    """Evaluation (white's point of view) after every ply."""
    pgn_evals = []
    for node in nodes:
        evaluation = node.eval()
        pgn_evals.append(
            None if evaluation is None
            else evaluation.white().score(mate_score=10000)
        )
    if sum(value is not None for value in pgn_evals) >= 0.9 * len(nodes):
        return pgn_evals, "Lichess analysis"
    if engine is None:
        return None, None

    evals = [None] * len(nodes)
    board = game.board()
    for index, node in enumerate(nodes):
        board.push(node.move)
        if index >= 9:
            if board.is_game_over():
                evals[index] = terminal_cp(board)
            else:
                info = engine.analyse(board, chess.engine.Limit(depth=depth))
                evals[index] = info["score"].white().score(mate_score=10000)
    return evals, f"Stockfish depth {depth}"


def side_features(nodes, evals, is_white, increment, elo):
    """Same feature definitions as src/build_features.py, for one player."""
    losses, balanced, times = [], [], []
    previous_clock = previous_eval = None
    for index, node in enumerate(nodes):
        mover_white = index % 2 == 0
        current_eval = evals[index]
        if mover_white == is_white:
            clock = node.clock()
            if clock is not None and previous_clock is not None:
                times.append(max(0, previous_clock - clock + increment))
            previous_clock = clock
            if index >= 10 and current_eval is not None and previous_eval is not None:
                loss = (
                    previous_eval - current_eval
                    if mover_white else current_eval - previous_eval
                )
                loss = max(0, min(loss, 1000))
                losses.append(loss)
                before = previous_eval if mover_white else -previous_eval
                if abs(before) <= 150:
                    balanced.append(loss)
        previous_eval = current_eval

    if len(losses) < 8 or len(times) < 8:
        return None
    third = max(3, len(losses) // 3)
    mean_time = statistics.mean(times)
    time_sd = statistics.stdev(times)
    return {
        "elo": elo,
        "avg_time": mean_time,
        "time_spread": time_sd,
        "time_cv": time_sd / mean_time if mean_time > 0 else 0,
        "avg_loss": statistics.mean(losses),
        "median_loss": statistics.median(losses),
        "best_rate": sum(value <= 5 for value in losses) / len(losses),
        "blunder_rate": sum(value >= 100 for value in losses) / len(losses),
        "max_best_streak": longest_streak(losses),
        "loss_balanced": (
            statistics.mean(balanced) if len(balanced) >= 3
            else statistics.mean(losses)
        ),
        "loss_late": statistics.mean(losses[-third:]),
    }


bundle = load_bundle()
FEATURES = bundle["features"]

st.title("♟️ Chess play-pattern research demo")
st.warning(
    "Research prototype only — not a cheating detector or accusation tool. "
    "The training target is a Lichess account-level tosViolation flag, which is "
    "not proof of engine use. The source data is selected and labels are noisy. "
    "A high score means the supplied games resemble rows with that account flag "
    "in this dataset; it is not a calibrated real-world probability of cheating."
)

with st.sidebar:
    n_games = st.slider("Games to analyze", 1, 20, 5)
    depth = st.slider("Stockfish depth (for games without Lichess analysis)", 8, 16, 12)
    sf_path = st.text_input("Stockfish path", value=str(DEFAULT_SF))

username = st.text_input("Lichess username")
run = st.button("Analyze", type="primary")

if run and username.strip():
    user = username.strip()
    try:
        pgn_text = fetch_pgn(user, n_games)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    except requests.RequestException as error:
        st.error(f"Could not reach Lichess: {error}")
        st.stop()

    stream = io.StringIO(pgn_text)
    games = []
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        games.append(game)
    if not games:
        st.warning("No rated games found for this user.")
        st.stop()

    engine = None
    if Path(sf_path).exists():
        try:
            engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        except Exception:
            engine = None

    rows, feature_rows = [], []
    progress = st.progress(0.0, text="Analyzing games...")
    try:
        for index, game in enumerate(games):
            progress.progress(index / len(games), text=f"Game {index + 1} of {len(games)}")
            headers = game.headers
            nodes = list(game.mainline())
            try:
                _, increment = [int(value) for value in headers["TimeControl"].split("+")]
            except (KeyError, ValueError):
                continue
            if len(nodes) < 30:
                continue

            is_white = headers.get("White", "").lower() == user.lower()
            elo = int(headers.get("WhiteElo" if is_white else "BlackElo", 0) or 0)
            evals, source = get_evals(game, nodes, engine, depth)
            if evals is None:
                continue
            features = side_features(nodes, evals, is_white, increment, elo)
            if features is None:
                continue
            feature_rows.append(features)
            rows.append({
                "game": headers.get("Site", "?").rstrip("/").split("/")[-1],
                "time control": headers["TimeControl"],
                "evaluations from": source,
            })
    finally:
        progress.empty()
        if engine is not None:
            engine.quit()

    if not rows:
        st.warning(
            "No usable games. They may be too short, lack clock data, or lack "
            "evaluations (check the Stockfish path in the sidebar)."
        )
        st.stop()

    features_df = pd.DataFrame(feature_rows)[FEATURES]
    scores = bundle["model"].predict_proba(features_df)[:, 1]
    results = pd.DataFrame(rows)
    results["flagged-account model score"] = scores.round(3)
    reference = bundle["ref_scores"]

    col1, col2, col3 = st.columns(3)
    col1.metric("Average model score", f"{scores.mean():.2f}")
    unflagged_reference = reference.get("unflagged", reference.get("honest"))
    col2.metric("Typical unflagged rows", f"{unflagged_reference:.2f}")
    col3.metric("Typical flagged rows", f"{reference['flagged']:.2f}")
    st.caption(
        "Reference scores use a player-held-out split. They are descriptive "
        "dataset comparisons, not cheating probabilities or proof about this player."
    )

    st.subheader("Per game")
    st.dataframe(results, use_container_width=True)
    st.bar_chart(results.set_index("game")["flagged-account model score"])

    st.subheader("Feature comparison")
    comparison = pd.DataFrame({
        "this player's games (mean)": features_df.mean(),
        "typical unflagged": pd.Series(bundle.get("median_unflagged", bundle.get("median_honest"))),
        "typical flagged": pd.Series(bundle["median_flagged"]),
    }).round(2)
    st.dataframe(comparison, use_container_width=True)
