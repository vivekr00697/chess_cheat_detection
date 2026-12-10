# Decision log

This log records the project's data and modeling choices. Metrics from earlier
experiments are historical and should not be interpreted as evidence of reliable
real-world cheating detection.

## 1. Unit of analysis: one row per player per game

Accuracy and timing features are computed per player per game from PGN evaluations and
clock times. This avoids running Stockfish during feature extraction.

## 2. Skipped the first 10 plies

Opening theory makes many players look unusually accurate, so the first 10 plies are
excluded from move-loss features.

## 3. Time per move accounts for the increment

For a game such as 180+2, estimated thinking time is previous clock minus current clock
plus the increment. The feature extractor uses the player's previous clock reading.

## 4. Disabled accounts treated as unknown, not unflagged

Accounts that are disabled/closed are dropped when the API does not provide a usable
violation status. They are not assigned the negative label.

## 5. Player-level grouping is necessary but not sufficient

Rows from the same player must not be split between training and test data. The
player-grouped validation script enforces this. However, each game creates up to two
player rows, so an opponent's row can place the same game in the other fold. Player
grouping alone therefore does not guarantee game-level independence.

## 6. Per-player averaging was tried and rejected

A previous experiment found that averaging each player's games changed the sample
composition substantially: honest/unflagged accounts were often one-off opponents in
the selected source data. The per-game unit was retained, while player identity is used
only for grouping and leakage diagnostics.

## 7. Engineered features, with a controlled ablation

The earlier single-split experiment reported a modest AUC increase when adding
`time_cv`, `median_loss`, `max_best_streak`, `loss_balanced`, and `loss_late`.
The repeated player-grouped evaluation also showed a modest advantage for the full
Random Forest feature set. These are preliminary results and require game-aware
validation.

## 8. Game-speed confounding

Earlier exploratory results reported different AUCs across bullet, blitz, and rapid+
games. Speed-specific performance is descriptive and may reflect sample composition,
rating, or other confounders; it does not establish causal evidence of engine use.

## 9. Separate public and local evaluation data

The public CSV retains a pseudonymous `player_id` for player-grouped evaluation but
contains no usernames or game IDs. The local-only `features_evaluation.csv` contains
pseudonymous player IDs and game IDs so overlap can be audited. It is ignored by git.
Raw usernames and account-label mappings remain local.

## 10. Labels describe current account status, not game-time behavior

The Lichess API is queried during data preparation. The source does not provide the
violation start date for this project, so a historical game may predate the account
flag. Also, `tosViolation` is broader than a verified engine-use label. The model's
target is therefore explicitly described as an account-level Lichess violation flag.

## 11. Compare three validation protocols

The new `src/evaluate_independence.py` reports:

- Player-disjoint folds, which test generalization to unseen players but may split a
  game's two player rows.
- Game-disjoint folds, which keep game rows together but may include the same player
  in train and test through other games.
- Connected-component folds on the player-game bipartite graph, which keep both
  players and games disjoint. This strict protocol may be infeasible if the graph has
  too few independent components.

The script reports infeasibility instead of silently weakening the split. The three
protocols answer different questions and should be reported separately.

## 12. Intended use

The demo is an educational research prototype. Scores are not calibrated probabilities
of cheating and must not be used for accusations, moderation, or bans.
