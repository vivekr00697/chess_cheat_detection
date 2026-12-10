# Detecting suspicious play on Lichess

A machine-learning pipeline that scores how engine-like a player's behavior looks in a
game, using move accuracy and move-timing features, evaluated honestly on noisy real-world
labels.

> **This is a screening-aid experiment, not an accusation tool.** With a ROC AUC of about
> 0.71, the model is far too weak to ban anyone. See [Limitations](#limitations).

## Problem

Online chess platforms must find players who secretly use engines. A false accusation is
costly, so any automated system should only prioritize accounts for human review. I wanted
to see how much signal exists in features that can be computed from a single game.

## Data

- **Games:** May 2026 evaluated Lichess games filtered to those involving accounts marked
  `tosViolation` (dataset by [0x64RT](https://github.com/0x64RT/lichess_tosViolation_dataset),
  derived from the Lichess open database, CC0). Evaluations and clock times come from the
  PGN, so no engine had to be run.
- **Labels:** each player's `tosViolation` status, checked through the Lichess API.
  1 = flagged, 0 = open and unflagged, accounts that are closed are dropped as unknown.
- **Size:** 36,296 player-game rows (22,169 flagged, 14,127 not flagged) from the first
  20,000 games of the file.
- The published `data/processed/features_public.csv` contains no usernames or game IDs.

## Method

1. **Features per player per game** (first 10 plies skipped): average and median
   centipawn loss, best-move rate, blunder rate, loss in balanced positions, loss in the
   last third of the game, time per move, time spread, and time spread relative to the
   average (`time_cv`). Time per move accounts for the clock increment.
2. **Split by player**, so no player appears in both training and test data.
3. **Models:** logistic regression (scaled features) and a random forest
   (`min_samples_leaf=30`).
4. **Checks:** a feature ablation, permutation importance, and AUC within each time-control
   group.

## Results

| Model | ROC AUC |
|---|---|
| Logistic regression (all features) | 0.656 |
| Random forest (baseline features) | 0.686 |
| **Random forest (all features)** | **0.709** |

AUC inside each game speed (random forest, all features):

| Bullet | Blitz | Rapid+ |
|---|---|---|
| 0.661 | 0.682 | 0.744 |

![ROC curves](reports/figures/roc_curves.png)
![Feature importance](reports/figures/feature_importance.png)

**Takeaways**

- Engineered features add about 0.02 AUC over the baseline features with identical model
  settings.
- Timing relative to its average (`time_cv`) and late-game accuracy carried more signal
  than plain average accuracy. Rating (`elo`) also matters, because what counts as
  accurate depends on the player's level.
- The signal is clearest in slower games, where engine help shows more.
- A feature I expected to help (the longest streak of near-perfect moves) did not.
- Full reasoning behind each choice is in [docs/decision_log.md](docs/decision_log.md).

## What I learned

Early on, logistic regression and a random forest scored the same (AUC about 0.64), which
told me the limit was the data, not the algorithm. Auditing the labels showed that closed
accounts had been counted as honest, because Lichess hides the violation field for them.
Removing them improved the forest. Averaging each player's games looked promising but
failed: honest players appear in the file mostly as one-off opponents of flagged accounts,
so the number of games per player leaked the label.

## Limitations

- **Noisy labels.** The dataset has no ban dates, so some games from flagged accounts are
  honest games from before the account started cheating.
- **Unflagged is not verified honest.** Some undetected cheaters sit in the negative class.
- **Selection bias.** The file only contains games involving a flagged account, so
  honest players are mostly opponents of cheaters, and the 62% flagged share is not the
  real-world rate. PR AUC is not reported for this reason.
- **Weak model.** AUC of about 0.71 means many honest players would be flagged.
- **One train/test split.** I did not compute confidence intervals, so differences of
  about 0.02 AUC may be within noise.
- **Timing is ambiguous.** `time_cv` can reflect premoving or time-scramble habits and
  not engine use.
- **Subset of the data.** Only the first 20,000 games of the file were used.

## Reproduce

```bash
pip install -r requirements.txt
# place lichess_db_standard_rated_2026-05_flagged_games.pgn in data/raw/
python src/build_features.py    # PGN -> features_raw.csv
python src/label_players.py     # Lichess API labels -> anonymized features_public.csv
python src/train_evaluate.py    # models, figures, reports/metrics.json
```

`label_players.py` calls the public Lichess API (rate-limited, with progress cached).

## Structure

```
src/           pipeline scripts
data/          raw PGN (not committed) and processed CSVs
reports/       metrics.json and figures
docs/          decision log
experiments/   early exploratory scripts
```

## Ethics

Labeling real accounts as cheaters in public could harm people, so the repository publishes
only anonymized data. The model is intended to prioritize cases for human review, never to
decide bans.