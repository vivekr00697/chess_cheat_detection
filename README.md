# Chess play-pattern research on Lichess

A machine-learning research prototype that compares per-game chess behavior with a
noisy, account-level Lichess label. It is **not a cheating detector, accusation tool,
or basis for account enforcement**.

> **Important:** the target label is Lichess `tosViolation`, not a verified
> chess-engine-cheating label. A positive label does not prove engine use, and an
> unflagged account is not verified honest.

## What the pipeline does

1. Reads evaluated Lichess PGN games and builds one row per player per game.
2. Looks up each player's current Lichess account status.
3. Drops accounts marked disabled/closed when their violation status is unknown.
4. Trains exploratory Logistic Regression and Random Forest models.
5. Evaluates generalization under different grouping assumptions.

## Dataset and labels

The PGN source is the May 2026 evaluated Lichess game dataset from
[0x64RT/lichess_tosViolation_dataset](https://github.com/0x64RT/lichess_tosViolation_dataset).
The feature script reads at most the first 20,000 games.

The label script checks current account status through the Lichess public API:

- `1`: account currently has `tosViolation` set.
- `0`: account is not disabled and has no `tosViolation` flag returned.
- Disabled/closed accounts: treated as unknown and excluded.

This status is checked at data-preparation time, not at the time of each game.
Consequently, some games from accounts flagged later may predate the violation.
The labels are noisy and do not establish cheating.

### Data files

- `features_raw.csv`: local intermediate file containing usernames and game IDs.
- `features_labeled.csv`: historical/local intermediate data; do not publish.
- `features_evaluation.csv`: local-only evaluation data with pseudonymous player IDs
  and game IDs, but no usernames. This file is ignored by git.
- `features_public.csv`: published feature data with a pseudonymous `player_id`,
  but no usernames or game IDs.

Do not commit raw PGNs, username-bearing files, API caches, or the local evaluation CSV.

## Features

Features are computed separately for White and Black. The first 10 plies are skipped.
The model uses:

- Rating (`elo`)
- Move-time mean, standard deviation, and coefficient of variation
- Average and median centipawn loss
- Best-move and blunder rates
- Longest streak of very low centipawn loss
- Loss in balanced positions and in the final third of the game

Move time accounts for the clock increment. Rows without enough move-time or evaluation
observations are excluded.

## Validation: three different questions

Run `python src/evaluate_independence.py` after rebuilding the data. It evaluates the
same three model variants using repeated stratified grouped folds:

1. **Player-disjoint:** no player appears in both train and test. A game can still
   overlap because the opponent's row may be assigned to the other side.
2. **Game-disjoint:** no game appears in both train and test. A player can still appear
   in different folds through different games.
3. **Player-and-game-disjoint:** groups connected components of the bipartite
   player-game graph. This prevents both player and game overlap. It may be infeasible
   to create five stratified folds if the dataset forms too few large connected
   components. If so, the script reports that limitation instead of silently using a
   weaker split.

Results are written to `reports/independence_metrics.json`. The three protocols answer
different generalization questions, so their AUC values are not interchangeable.
Fold standard deviations are descriptive variation, not formal confidence intervals.

The older `src/evaluate_grouped_cv.py` script evaluates player-disjoint validation only.
It is retained to reproduce the earlier experiment; it does not establish game-level
independence. `src/train_evaluate.py` also produces a historical single player-grouped
holdout report in `reports/metrics.json`.

## Preliminary results from the earlier player-grouped experiment

These are results from the repeated player-grouped evaluation on the published dataset,
before the new local game-aware validation is run:

| Model | Mean ROC-AUC | Fold standard deviation |
|---|---:|---:|
| Logistic Regression (all features) | 0.6458 | 0.0107 |
| Random Forest (baseline features) | 0.6787 | 0.0105 |
| Random Forest (all features) | 0.6976 | 0.0094 |

These results are preliminary. The player-grouped protocol can still place opponent rows
from the same game in different folds. Use `independence_metrics.json` to assess the
additional protocols before making claims about generalization.

## Reproduce

Use Python 3.9+ and install the dependencies:

```bash
pip install -r requirements.txt
```

Place the source PGN at:

```
data/raw/lichess_db_standard_rated_2026-05_flagged_games.pgn
```

Then run:

```bash
python -m unittest discover -s tests
python src/build_features.py
python src/label_players.py
python src/evaluate_independence.py
python src/train_evaluate.py
python src/train_final.py
streamlit run src/app.py
```

The label step calls the Lichess API and caches account lookups in a local file. Respect
Lichess API rate limits. Re-running the label step uses cached statuses; delete the cache
only if you intentionally want to refresh account labels.

## Limitations

- **Target mismatch:** `tosViolation` is an account-level Terms of Service flag, not
  confirmation of chess-engine use.
- **Temporal label leakage/noise:** current account status is applied to historical
  games without ban dates.
- **Selection bias:** the source dataset is selected around flagged accounts. Its class
  prevalence is not the prevalence of cheating on Lichess.
- **Unflagged is not verified honest:** undetected violations may remain in the negative
  class.
- **Behavioral ambiguity:** timing and accuracy patterns can reflect playing style,
  premoving, time trouble, rating, or game context.
- **Limited sample:** only the first 20,000 source games are processed.
- **No enforcement use:** model scores are exploratory ranking signals within this
  selected dataset, not calibrated real-world probabilities.

## Ethics

Do not publish usernames next to model labels or use the output to accuse individual
players. This project is for learning about feature engineering, model evaluation, and
the limitations of noisy labels.
