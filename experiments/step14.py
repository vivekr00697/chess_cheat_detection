import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

MIN_GAMES = 3    # lower this if too few players qualify

df = pd.read_csv(Path(__file__).parent / "features_labeled.csv")

# What is "normal" accuracy at this rating? (uses no labels)
df["elo_bin"] = (df["elo"] // 100) * 100
df["loss_vs_expected"] = df["avg_loss"] - df.groupby("elo_bin")["avg_loss"].transform("median")
df["best_vs_expected"] = df["best_rate"] - df.groupby("elo_bin")["best_rate"].transform("median")

players = df.groupby("player").agg(
    n_games=("game_id", "count"),
    elo=("elo", "mean"),
    avg_loss=("avg_loss", "mean"),
    loss_std=("avg_loss", "std"),
    best_rate=("best_rate", "mean"),
    blunder_rate=("blunder_rate", "mean"),
    time_spread=("time_spread", "mean"),
    loss_vs_expected=("loss_vs_expected", "mean"),
    best_vs_expected=("best_vs_expected", "mean"),
    flagged=("flagged", "first"),
).reset_index()

print("Games per player (how many players have each count):")
print(players["n_games"].clip(upper=10).value_counts().sort_index())

players = players[players["n_games"] >= MIN_GAMES].dropna()
print(f"\nPlayers with {MIN_GAMES}+ games:", len(players))
print(players["flagged"].value_counts())

base = ["elo", "avg_loss", "loss_std", "best_rate", "blunder_rate",
        "time_spread", "loss_vs_expected", "best_vs_expected"]

for label, feats in [("WITHOUT n_games", base), ("WITH n_games", ["n_games"] + base)]:
    X, y = players[feats], players["flagged"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42)
    print(f"\n##### {label} #####")
    for name, model in {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42),
    }.items():
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]
        print(f"{name}: ROC AUC {roc_auc_score(y_te, prob):.3f} | "
              f"PR AUC {average_precision_score(y_te, prob):.3f}")