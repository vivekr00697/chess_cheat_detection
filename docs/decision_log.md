# Decision log

Each entry records a problem, what I checked, what I decided, and the effect. Numbers
come from `reports/metrics.json` and from my development runs.

## 1. Unit of analysis: one row per player per game
Accuracy and timing features are computed per player per game, using the evaluations and
clock times already stored in the PGN. This avoids running Stockfish myself.

## 2. Skipped the first 10 plies
Opening theory makes everyone look accurate, so features start at ply 11.

## 3. Time per move accounts for the increment
In games like 180+2 the clock goes up after each move, so thinking time is
(previous clock - clock + increment). Without this, the times were wrong.

## 4. Disabled accounts treated as unknown, not honest
Problem: the first labeling marked any account without `tosViolation` as honest.
Check: a profile lookup showed many of those accounts had `disabled = True`, and Lichess
hides the violation field for closed accounts.
Decision: label them unknown and drop them (775 players).
Effect: random forest ROC AUC improved from about 0.64 to about 0.67 (development runs).

## 5. Split by player, never by row
The same player appears in many rows. A random split would put the same player in train
and test and reward memorizing players. All evaluation uses a split grouped by player.

## 6. Per-player averaging was tried and rejected
Idea: average each player's games to reduce noise.
Result: only 314 honest players had 3+ games versus 2,501 flagged ones, because the source
file only contains games involving flagged accounts. The number of games per player leaked
the label (adding it raised AUC).
Decision: keep per-game rows and report this as a dataset limitation.

## 7. Engineered features, with a controlled ablation
Added time_cv, median_loss, max_best_streak, loss_balanced and loss_late.
Same forest settings, baseline vs full feature set: ROC AUC 0.686 -> 0.709.
Permutation importance: time_cv and elo were strongest, then loss_late and loss_balanced.
max_best_streak and median_loss were close to zero (my expectation that engine users
string together perfect moves did not hold up).

## 8. Checked for a game-speed confound
Flagged share was similar across bullet, blitz and rapid+ (60-63%). AUC inside each speed
group was 0.661 / 0.682 / 0.744, so the model is not just learning game speed. The signal
is weakest in bullet, where premoves and time scrambles hide engine-like patterns.

## 9. Published only an anonymized dataset
Raw usernames next to "flagged" labels stay out of the repository. The public CSV
contains no usernames or game IDs.

## 10. Tried to push AUC higher; gains were within noise
Compared the random forest with rating- and speed-relative features and with histogram
gradient boosting, using 5-fold cross-validation grouped by player (the test set was
looked at once, for the winner only). CV AUC ranged from 0.692 to 0.697 with a fold spread
of about 0.007-0.009, so no candidate was clearly better.
Decision: keep the simpler random forest. Three unrelated changes all landing within noise
suggests the limit is label quality (no ban dates, undetected cheaters among the
negatives), not the model.