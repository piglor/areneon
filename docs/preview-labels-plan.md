# Teaching Team Preview from tried choices: the plan, fixed before any result

Synthetic data only. The design is `config/experiments/preview-labels.json`; training is `scripts/preview_labels_train.py`; the gates
are `scripts/preview_labels_gates.py`. To run it, see `docs/colab-preview-labels.md`. **It runs only after the result of the practice
experiment (`docs/preview-practice-plan.md`) is posted.**

## Question

Can a separate Team Preview network learn, from the results of tried choices, to choose for the opponent it faces, and does it then
win more?

## Data: 48,000 label games

- 6,000 new matchups, half uniform and half role-set teams. No team is in any training set or earlier evaluation, and none has
  Illusion. The teams are made in the notebook from public keys, and their hashes are pinned.
- Eight choices per matchup, one game each: the network's four most likely groups in their more likely lead order, and four random
  other groups in a random lead order. A group is a pair of leads plus a back pair, whatever the order.
- The eight games share one battle seed and one opponent choice. Both sides play with the frozen network.
- One tenth of the matchups of each half is kept back from training, always whole matchups.
- A line holds what our own player saw, the choices and the results. The opponent's sets and its choice are in no line. A failed game
  is marked and never trained on.

## The network

- It starts as a copy of the frozen Team Preview network and is trained alone. The Battle weights never change.
- **Score of a choice:** the average of the network's two scores for its two back orders. Scores are averaged, not probabilities.
- **Prediction:** score plus the network's value output is the log odds of winning. The error is the cross-entropy with the result.
- **To play,** every score is multiplied by 5, and the 360 orders get their probabilities from that as always. The playing probability
  of a group is the sum over its orders, for the original network and the trained ones alike. Nothing is averaged at play.
- **Clarification of the start:** the copied score layer is divided by 5, so that the untrained export plays exactly as the original
  does. A test checks that its probabilities are the original's.
- **Export:** a normal pair without the shared trunk. Both files are new; the Battle file has the same weights under a new id.

| Setting | Value |
| --- | --- |
| Optimiser | Adam, learning rate 0.00003, gradients cut at length 1 |
| Step | 64 matchups |
| Passes over the data | at least 20, at most 60; after the 20th, stop when 5 in a row bring no better error on the kept-back matchups. The start hardly reacts to the opponent, and such a network can stand still for many passes before it learns |
| Weights used | those of the pass with the smallest kept-back error |

| Network | What it is for |
| --- | --- |
| Full | sees both teams. **This one is judged** |
| Full, second seed | reported |
| Blind | is shown the same fixed six for every opponent: the six the first label matchup shows. In training and at play |
| Shuffled | trained with another matchup's opponent: the next matchup of the same half and the same side of the kept-back split. The negative control |
| Full on the first 1,500 and 3,000 matchups | the error after 12,000 and 24,000 games, on the same kept-back matchups |

Only the Team Preview of the Blind pair is blind. Its Battle network sees the real opponent, and a test checks that.

## The gates, in this order

The first line that applies ends the experiment, and later steps are not played.

| Step | Condition | Verdict |
| --- | --- | --- |
| Label games | more than 0.5% failed, counted after 12,000, 24,000 and 48,000 games | **Invalid.** It stops at that count: no further game is played and nothing is trained |
| Training | Full's training error is less than 0.005 below the smaller of two errors: the one before training, and the one of a single constant win chance | **Training did not move.** The method failed. This is no evidence that the signal cannot be learned |
| G1 control | Shuffled passes G1 | **Invalid: nothing in the run counts** |
| G1 prediction | one-sided 95% lower bound of the correlation at or below 0.15 | **Stop at G1** |
| G2 swap | the play probabilities move by less than 0.10 when the opponent's six are swapped | **Stop at G2** |
| G3 strength | Full against the original, 1,600 pairs of games: more than 0.5% failed is invalid; lower bound at or below 50% | **Stop at G3** |
| Full against Blind | 3,400 pairs of games, lower bound above 50% | **Pass:** seeing the opponent pays |
| | otherwise | **Pass, opponent use not shown:** a better Preview, but no proof that seeing the opponent is what wins |

- **"Training did not move" is an addition to the accepted design,** which has only the gates. It was added before any run. Both errors are
  needed: the copied network may already beat a constant win chance before it has learned anything.
- **0.005** is the fall in error that knowing win chances which differ by about 5 points around 50% would give.
- **G1** uses the 25,600 games of an earlier test, which are never trained on. It is the correlation between predicted and real results
  for the part that depends on the opponent, with the games' noise taken out. Predictions are averaged over both lead orders and both
  seats, as that test played them. Own teams are resampled within each half. For the turn-1 value the code gives 0.108, the known 0.11.
- **G2** is the total variation between the play probabilities for 256 kept-back matchups with their own six and with the next
  matchup's. The original network is measured with the same code and reported; about 0.011 is known for it.
- **A pair of games** has the same teams and seed, with the two networks' seats exchanged. A pair with a game that cannot be played
  to its end is left out whole and counts as failed.
- One declared setup and one look. No tuning on the test matchups and no extension.

## Nothing is shared

No team is in two of: the label games, the finished test, G3, and Full against Blind. The driver refuses a team twice, and each part's
design names the teams of the parts before it. Every part has battle seeds of its own.

## Power

G1 passes with 80% power at a true correlation of about 0.28. G3 detects about 2.2 points and Full against Blind about 1.5 points,
both with 80% power, if the spread of a pair's score is 0.35.

## What the result will not say

- It holds for this network, this regulation and closed team sheets.
- G2 alone proves nothing: a network can react to the opponent and still be wrong.
- A pass is the ground for proposing a change to the training loop. It changes nothing by itself.
