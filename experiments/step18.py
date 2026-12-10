import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

df = pd.read_csv(Path(__file__).parent / "features_labeled_v2.csv")
old = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"]
new = old + ["time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"]
y, groups = df["flagged"], df["player"]

tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
              .split(df, y, groups))


def fit(feats):
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=30,
                               random_state=42, n_jobs=-1)
    m.fit(df.iloc[tr][feats], y.iloc[tr])
    return m


for name, feats in [("old features", old), ("new features", new)]:
    m = fit(feats)
    auc = roc_auc_score(y.iloc[te], m.predict_proba(df.iloc[te][feats])[:, 1])
    print(f"{name}: test AUC {auc:.3f}")

m = fit(new)
r = permutation_importance(m, df.iloc[te][new], y.iloc[te],
                           scoring="roc_auc", n_repeats=5, random_state=0)
print("\nHow much AUC drops when each feature is shuffled:")
print(pd.Series(r.importances_mean, index=new).sort_values(ascending=False).round(4))