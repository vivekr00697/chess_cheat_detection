import chess
import chess.engine
import chess.pgn
from pathlib import Path

STOCKFISH_PATH = r"C:\Users\vivek\OneDrive\Desktop\chess_cheat_detector\stockfish-windows-x86-64-universal\stockfish\stockfish-windows-x86-64-universal.exe"
MAX_PLIES = 40   # only analyse the first 40 moves to keep it fast

path = Path(__file__).parent / "games.pgn"
with open(path, encoding="utf-8") as f:
    game = chess.pgn.read_game(f)

print(game.headers["White"], "vs", game.headers["Black"])

engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)

# Score every position from the point of view of the player to move
board = game.board()
moves = list(game.mainline_moves())[:MAX_PLIES]
evals = []
for move in moves:
    info = engine.analyse(board, chess.engine.Limit(time=0.05))
    evals.append(info["score"].pov(board.turn).score(mate_score=10000))
    board.push(move)
info = engine.analyse(board, chess.engine.Limit(time=0.05))
evals.append(info["score"].pov(board.turn).score(mate_score=10000))
engine.quit()

# Centipawn loss per move
board = game.board()
for i, move in enumerate(moves):
    loss = evals[i] - (-evals[i + 1])
    loss = max(0, min(loss, 1000))
    side = "White" if board.turn else "Black"
    print(f"{side:5} {board.san(move):8} loss: {loss}")
    board.push(move)
    import statistics

white_losses = []
black_losses = []
board = game.board()
for i, move in enumerate(moves):
    loss = max(0, min(evals[i] + evals[i + 1], 1000))
    (white_losses if board.turn else black_losses).append(loss)
    board.push(move)

for name, losses in [("White", white_losses), ("Black", black_losses)]:
    print(f"{name}: avg loss {statistics.mean(losses):.1f}, "
          f"best-move rate {sum(l <= 5 for l in losses) / len(losses):.0%}")