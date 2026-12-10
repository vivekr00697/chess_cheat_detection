import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

df = pd.read_csv(Path(__file__).parent / "features_labeled_v2.csv")
feats = ["elo", "avg_time", "time_spread", "time_cv", "avg_loss", "median_loss",
         "best_rate", "blunder_rate", "max_best_streak", "loss_balanced", "loss_late"]

base = df["time_control"].str.split("+").str[0].astype(int)
df["speed"] = pd.cut(base, [0, 179, 479, 10**6], labels=["bullet", "blitz", "rapid+"])
y, groups = df["flagged"], df["player"]

tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
              .split(df, y, groups))
m = RandomForestClassifier(n_estimators=300, min_samples_leaf=30,
                           random_state=42, n_jobs=-1)
m.fit(df.iloc[tr][feats], y.iloc[tr])
test = df.iloc[te].copy()
test["prob"] = m.predict_proba(test[feats])[:, 1]

print("Flagged share by speed (all data):")
print(df.groupby("speed", observed=True)["flagged"].agg(["mean", "count"]).round(2))

print("\nAUC inside each speed group (test set):")
for speed, g in test.groupby("speed", observed=True):
    if g["flagged"].nunique() == 2:
        print(f"{speed:7} AUC {roc_auc_score(g['flagged'], g['prob']):.3f} ({len(g)} rows)")