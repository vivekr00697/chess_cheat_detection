"""Streamlit demo: engine-likeness score for a Lichess player's recent games."""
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

st.set_page_config(page_title="Chess engine-likeness demo", page_icon="♟️")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SF = (ROOT / "stockfish-windows-x86-64-universal" / "stockfish"
              / "stockfish-windows-x86-64-universal.exe")
HEADERS = {"User-Agent": "chess-cheat-detector (portfolio demo)",
           "Accept": "application/x-chess-pgn"}


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "model.joblib")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_pgn(username, n):
    r = requests.get(
        f"https://lichess.org/api/games/user/{username}",
        params={"max": n, "rated": "true", "evals": "true", "clocks": "true",
                "perfType": "bullet,blitz,rapid,classical"},
        headers=HEADERS, timeout=60)
    if r.status_code == 404:
        raise ValueError("User not found (or the account is closed).")
    r.raise_for_status()
    return r.text


def longest_streak(losses):
    best = cur = 0
    for x in losses:
        cur = cur + 1 if x <= 5 else 0
        best = max(best, cur)
    return best


def terminal_cp(board):
    if board.is_checkmate():
        return -10000 if board.turn else 10000   # side to move has been mated
    return 0


def get_evals(game, nodes, engine, depth):
    """Evaluation (white's point of view) after every ply."""
    pgn_evals = []
    for n in nodes:
        ev = n.eval()
        pgn_evals.append(None if ev is None else ev.white().score(mate_score=10000))
    if sum(e is not None for e in pgn_evals) >= 0.9 * len(nodes):
        return pgn_evals, "Lichess analysis"
    if engine is None:
        return None, None
    evals = [None] * len(nodes)
    board = game.board()
    for i, node in enumerate(nodes):
        board.push(node.move)
        if i >= 9:                      # features start at ply 11, so skip the opening
            if board.is_game_over():
                evals[i] = terminal_cp(board)
            else:
                info = engine.analyse(board, chess.engine.Limit(depth=depth))
                evals[i] = info["score"].white().score(mate_score=10000)
    return evals, f"Stockfish depth {depth}"


def side_features(nodes, evals, is_white, inc, elo):
    """Same feature definitions as src/build_features.py, for one player."""
    losses, balanced, times = [], [], []
    prev_clock = prev_eval = None
    for i, node in enumerate(nodes):
        mover_white = (i % 2 == 0)
        cur = evals[i]
        if mover_white == is_white:
            clock = node.clock()
            if clock is not None and prev_clock is not None:
                times.append(max(0, prev_clock - clock + inc))
            prev_clock = clock
            if i >= 10 and cur is not None and prev_eval is not None:
                loss = prev_eval - cur if mover_white else cur - prev_eval
                loss = max(0, min(loss, 1000))
                losses.append(loss)
                before = prev_eval if mover_white else -prev_eval
                if abs(before) <= 150:
                    balanced.append(loss)
        prev_eval = cur
    if len(losses) < 8 or len(times) < 8:
        return None
    third = max(3, len(losses) // 3)
    mean_t, sd_t = statistics.mean(times), statistics.stdev(times)
    return {
        "elo": elo,
        "avg_time": mean_t,
        "time_spread": sd_t,
        "time_cv": sd_t / mean_t if mean_t > 0 else 0,
        "avg_loss": statistics.mean(losses),
        "median_loss": statistics.median(losses),
        "best_rate": sum(x <= 5 for x in losses) / len(losses),
        "blunder_rate": sum(x >= 100 for x in losses) / len(losses),
        "max_best_streak": longest_streak(losses),
        "loss_balanced": statistics.mean(balanced) if len(balanced) >= 3 else statistics.mean(losses),
        "loss_late": statistics.mean(losses[-third:]),
    }


bundle = load_bundle()
FEATS = bundle["features"]

st.title("♟️ Engine-likeness score for Lichess games")
st.warning(
    "Research demo, not an accusation tool. The model has a ROC AUC of about 0.71 on noisy "
    "labels, so it is far too weak to say anyone cheated. A high score only means the games "
    "resemble those of accounts Lichess flagged.")

with st.sidebar:
    n_games = st.slider("Games to analyze", 1, 20, 5)
    depth = st.slider("Stockfish depth (for games without Lichess analysis)", 8, 16, 12)
    sf_path = st.text_input("Stockfish path", value=str(DEFAULT_SF))

username = st.text_input("Lichess username")
run = st.button("Analyze", type="primary")

if run and username.strip():
    user = username.strip()
    try:
        text = fetch_pgn(user, n_games)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    except requests.RequestException as e:
        st.error(f"Could not reach Lichess: {e}")
        st.stop()

    stream = io.StringIO(text)
    games = []
    while True:
        g = chess.pgn.read_game(stream)
        if g is None:
            break
        games.append(g)
    if not games:
        st.warning("No rated games found for this user.")
        st.stop()

    engine = None
    if Path(sf_path).exists():
        try:
            engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        except Exception:
            engine = None

    rows, feat_rows = [], []
    bar = st.progress(0.0, text="Analyzing games...")
    try:
        for k, game in enumerate(games):
            bar.progress(k / len(games), text=f"Game {k + 1} of {len(games)}")
            h = game.headers
            nodes = list(game.mainline())
            try:
                _, inc = [int(x) for x in h["TimeControl"].split("+")]
            except (KeyError, ValueError):
                continue
            if len(nodes) < 30:
                continue
            is_white = h.get("White", "").lower() == user.lower()
            elo = int(h.get("WhiteElo" if is_white else "BlackElo", 0) or 0)
            evals, source = get_evals(game, nodes, engine, depth)
            if evals is None:
                continue
            feats = side_features(nodes, evals, is_white, inc, elo)
            if feats is None:
                continue
            feat_rows.append(feats)
            rows.append({"game": h.get("Site", "?").split("/")[-1],
                         "time control": h["TimeControl"],
                         "evaluations from": source})
    finally:
        bar.empty()
        if engine is not None:
            engine.quit()

    if not rows:
        st.warning("No usable games. They may be too short, lack clock data, or lack "
                   "evaluations (check the Stockfish path in the sidebar).")
        st.stop()

    X = pd.DataFrame(feat_rows)[FEATS]
    probs = bundle["model"].predict_proba(X)[:, 1]
    res = pd.DataFrame(rows)
    res["score"] = probs.round(3)
    ref = bundle["ref_scores"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Average score", f"{probs.mean():.2f}")
    c2.metric("Typical honest rows", f"{ref['honest']:.2f}")
    c3.metric("Typical flagged rows", f"{ref['flagged']:.2f}")
    st.caption("Reference scores come from players the model never saw during training. "
               "Scores are not probabilities of cheating.")

    st.subheader("Per game")
    st.dataframe(res, use_container_width=True)
    st.bar_chart(res.set_index("game")["score"])

    st.subheader("What the model looked at")
    comp = pd.DataFrame({
        "this player (mean)": X.mean(),
        "typical honest": pd.Series(bundle["median_honest"]),
        "typical flagged": pd.Series(bundle["median_flagged"]),
    }).round(2)
    st.dataframe(comp, use_container_width=True)