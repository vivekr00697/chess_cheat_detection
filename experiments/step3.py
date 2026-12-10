import chess.pgn
import statistics
from pathlib import Path

path = Path(__file__).parent / "games.pgn"

with open(path, encoding="utf-8") as f:
    game = chess.pgn.read_game(f)

board = game.board()
prev_clock = {True: None, False: None}
times = {True: [], False: []}   # True = White, False = Black

for node in game.mainline():
    move = node.move
    mover = board.turn
    clock = node.clock()

    if clock is not None and prev_clock[mover] is not None:
        times[mover].append(prev_clock[mover] - clock)
    prev_clock[mover] = clock

    board.push(move)

for side, name in [(True, "White"), (False, "Black")]:
    avg = statistics.mean(times[side])
    spread = statistics.stdev(times[side])
    print(f"{name}: average {avg:.2f} sec per move, variation {spread:.2f}")