"""Train the final model on all data and save it for the demo app."""
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FEATURES = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate",
            "time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"]

df = pd.read_csv(ROOT / "data" / "processed" / "features_public.csv")
y = df["flagged"]


def forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=30,
                                  random_state=SEED, n_jobs=-1)


# Reference scores: what a model gives each group on players it has NOT seen
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
              .split(df, y, df["player_id"]))
m = forest().fit(df.iloc[tr][FEATURES], y.iloc[tr])
held = pd.Series(m.predict_proba(df.iloc[te][FEATURES])[:, 1], index=df.index[te])
ref = {"honest": float(held[y.iloc[te] == 0].mean()),
       "flagged": float(held[y.iloc[te] == 1].mean())}

# Final model for the demo: trained on all rows
final = forest().fit(df[FEATURES], y)
medians = df.groupby("flagged")[FEATURES].median()

joblib.dump({
    "model": final,
    "features": FEATURES,
    "median_honest": medians.loc[0].to_dict(),
    "median_flagged": medians.loc[1].to_dict(),
    "ref_scores": ref,
}, ROOT / "models" / "model.joblib")

print("Saved models/model.joblib")
print("Typical held-out score, honest rows: ", round(ref["honest"], 3))
print("Typical held-out score, flagged rows:", round(ref["flagged"], 3))