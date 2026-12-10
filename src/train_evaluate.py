"""Train and evaluate the cheat-detection models; save metrics and figures."""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BASE = ["elo", "avg_time", "time_spread", "avg_loss", "best_rate", "blunder_rate"]
FULL = BASE + ["time_cv", "median_loss", "max_best_streak", "loss_balanced", "loss_late"]

df = pd.read_csv(ROOT / "data" / "processed" / "features_public.csv")
y, groups = df["flagged"], df["player_id"]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
              .split(df, y, groups))   # split by player: no player in both sets


def forest():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=30,
                                  random_state=SEED, n_jobs=-1)


models = {
    "Logistic regression (all features)": (make_pipeline(StandardScaler(),
                                           LogisticRegression(max_iter=1000)), FULL),
    "Random forest (baseline features)": (forest(), BASE),
    "Random forest (all features)": (forest(), FULL),
}

metrics, curves = {}, {}
for name, (model, feats) in models.items():
    model.fit(df.iloc[tr][feats], y.iloc[tr])
    prob = model.predict_proba(df.iloc[te][feats])[:, 1]
    metrics[name] = round(roc_auc_score(y.iloc[te], prob), 3)
    curves[name] = roc_curve(y.iloc[te], prob)
    print(f"{name}: ROC AUC {metrics[name]}")

plt.figure(figsize=(6, 5))
for name, (fpr, tpr, _) in curves.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC {metrics[name]})")
plt.plot([0, 1], [0, 1], "k--", label="Chance")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.legend(fontsize=8)
plt.title("ROC curves (player-level split)")
plt.tight_layout()
plt.savefig(ROOT / "reports" / "figures" / "roc_curves.png", dpi=150)
plt.close()

final = models["Random forest (all features)"][0]
imp = permutation_importance(final, df.iloc[te][FULL], y.iloc[te],
                             scoring="roc_auc", n_repeats=5, random_state=0)
imp = pd.Series(imp.importances_mean, index=FULL).sort_values()
imp.plot.barh(figsize=(6, 5), title="Permutation importance (drop in AUC)")
plt.tight_layout()
plt.savefig(ROOT / "reports" / "figures" / "feature_importance.png", dpi=150)
plt.close()

test = df.iloc[te].copy()
test["prob"] = final.predict_proba(test[FULL])[:, 1]
base = test["time_control"].str.split("+").str[0].astype(int)
test["speed"] = pd.cut(base, [0, 179, 479, 10**6], labels=["bullet", "blitz", "rapid+"])
by_speed = {}
for speed, g in test.groupby("speed", observed=True):
    if g["flagged"].nunique() == 2:
        by_speed[str(speed)] = round(roc_auc_score(g["flagged"], g["prob"]), 3)
print("AUC by speed:", by_speed)

(ROOT / "reports" / "metrics.json").write_text(
    json.dumps({"roc_auc": metrics, "roc_auc_by_speed": by_speed,
                "feature_importance": imp.round(4).to_dict()}, indent=2))