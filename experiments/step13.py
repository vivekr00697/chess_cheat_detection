import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score

df = pd.read_csv(Path(__file__).parent / "features_labeled_v2.csv")
features = ["elo", "avg_time", "time_spread", "time_cv", "avg_loss", "median_loss",
            "best_rate", "blunder_rate", "max_best_streak", "loss_balanced", "loss_late"]
X, y, groups = df[features], df["flagged"], df["player"]

# Split BY PLAYER so the same player never appears in both train and test
splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print("Test rows:", len(y_test), "| flagged share:", round(y_test.mean(), 2))
print("Baseline 'always predict flagged' accuracy:", round(y_test.mean(), 2))

models = {
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=30, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    print(f"\n=== {name} ===")
    print("ROC AUC:", round(roc_auc_score(y_test, prob), 3))
    print("PR AUC: ", round(average_precision_score(y_test, prob), 3))
    print(classification_report(y_test, pred, digits=2))