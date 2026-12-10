import chess.pgn

with open("games.pgn", encoding="utf-8") as f:
    game = chess.pgn.read_game(f)

print(game.headers["White"], "vs", game.headers["Black"])

board = game.board()
prev_clock = {True: None, False: None}   # True = white, False = black

for node in game.mainline():
    move = node.move
    san = board.san(move)
    mover_is_white = board.turn
    clock = node.clock()                  # seconds left after this move

    if clock is not None and prev_clock[mover_is_white] is not None:
        time_spent = prev_clock[mover_is_white] - clock
    else:
        time_spent = None
    prev_clock[mover_is_white] = clock

    side = "White" if mover_is_white else "Black"
    print(f"{side:5} {san:8} clock left: {clock}  time spent: {time_spent}")

    board.push(move)