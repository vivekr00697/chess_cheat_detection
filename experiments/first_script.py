import io
import requests
import chess.pgn

# Download 20 recent games of a Lichess player
username = "DrNykterstein"   # Magnus Carlsen's account
url = f"https://lichess.org/api/games/user/{username}"
params = {"max": 20, "evals": "true", "clocks": "true"}
headers = {
    "Accept": "application/x-chess-pgn",
    "User-Agent": "chess-cheat-detector (learning project)",
}

response = requests.get(url, params=params, headers=headers)
print(response.status_code)
print(response.text[:300])
pgn_text = io.StringIO(response.text)

# Read the games one by one
while True:
    game = chess.pgn.read_game(pgn_text)
    if game is None:
        break

    white = game.headers["White"]
    black = game.headers["Black"]
    white_elo = game.headers.get("WhiteElo", "?")
    black_elo = game.headers.get("BlackElo", "?")
    num_moves = len(list(game.mainline_moves()))

    print(f"{white} ({white_elo}) vs {black} ({black_elo}) - {num_moves} moves")