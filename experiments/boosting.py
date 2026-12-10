"""Compare candidate models by grouped cross-validation, then test the winner once."""
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "features_public.csv")

BASE = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"]
FULL = BASE + ["time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"]

# Rating- and speed-relative features (no labels used)
base_time = df["time_control"].str.split("+").str[0].astype(int)
df["speed"] = pd.cut(base_time, [0, 179, 479, 10**6], labels=["bullet", "blitz", "rapid"])
df["elo_bin"] = (df["elo"] // 100) * 100
grp = df.groupby(["speed", "elo_bin"], observed=True)
REL = []
for col in ["avg_loss", "loss_late", "loss_balanced", "time_cv", "best_rate"]:
    df[col + "_rel"] = df[col] - grp[col].transform("median")
    REL.append(col + "_rel")
df["log_base_time"] = base_time.clip(lower=1).apply(lambda x: __import__("math").log(x))
EXTRA = REL + ["log_base_time"]

y, groups = df["flagged"], df["player_id"]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
              .split(df, y, groups))     # same split as train_evaluate.py
X_tr, y_tr, g_tr = df.iloc[tr], y.iloc[tr], groups.iloc[tr]


def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=30,
                                  random_state=42, n_jobs=-1)


def hgb(lr=0.05, iters=200, leaf=50):
    return HistGradientBoostingClassifier(learning_rate=lr, max_iter=iters,
                                          min_samples_leaf=leaf, l2_regularization=1.0,
                                          early_stopping=False, random_state=42)


candidates = {
    "RF  current features":      (rf(),  FULL),
    "RF  + relative features":   (rf(),  FULL + EXTRA),
    "HGB + relative features":   (hgb(), FULL + EXTRA),
    "HGB slower, shallower":     (hgb(lr=0.03, iters=250, leaf=100), FULL + EXTRA),
}

cv = GroupKFold(n_splits=5)
scores = {}
for name, (model, feats) in candidates.items():
    s = cross_val_score(model, X_tr[feats], y_tr, groups=g_tr, cv=cv, scoring="roc_auc")
    scores[name] = s.mean()
    print(f"{name:28} CV AUC {s.mean():.3f} (+/- {s.std():.3f})")

best = max(scores, key=scores.get)
model, feats = candidates[best]
model.fit(X_tr[feats], y_tr)
auc = roc_auc_score(y.iloc[te], model.predict_proba(df.iloc[te][feats])[:, 1])
print(f"\nBest by CV: {best}")
print(f"Test AUC (looked at once): {auc:.3f}")