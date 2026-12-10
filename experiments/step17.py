import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

df = pd.read_csv(Path(__file__).parent / "features_labeled.csv")
features = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"]
X, y, groups = df[features], df["flagged"], df["player"]

split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
tr, te = next(split.split(X, y, groups))
X_tr, y_tr = X.iloc[tr], y.iloc[tr]
X_te, y_te = X.iloc[te], y.iloc[te]

for frac in [0.05, 0.1, 0.2, 0.4, 0.7, 1.0]:
    n = int(len(X_tr) * frac)
    sample = X_tr.sample(n, random_state=1)
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=42)
    model.fit(sample, y_tr.loc[sample.index])
    print(f"{frac:>4.0%} of training data ({n:>6} rows): "
          f"train AUC {roc_auc_score(y_tr.loc[sample.index], model.predict_proba(sample)[:, 1]):.3f} | "
          f"test AUC {roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]):.3f}")