# Practice games at Team Preview: the plan, fixed before any result

Synthetic data only. The design is `config/experiments/preview-practice.json`; the analysis is
`scripts/preview_practice_analysis.py`. Both were written before the first game that counts. To run it, see
`docs/colab-preview-practice.md`.

## Question

Do practice games still beat the network's own Team Preview choice when the opponent's sets must be guessed?

## One decision

1. **Eight choices.** A group is a pair of leads plus a back pair, whatever the order, so there are 90. The network's four
   most likely groups are taken, then four random others. Each is played in its more likely order.
2. **Sixteen rounds.** Each round draws one opponent team, one battle seed, and lets the network pick the opponent's Team
   Preview. All eight choices are played to the end against it. That is 128 practice games.
3. **A mix.** Each choice gets a probability proportional to exp(average result / 5 points).

## Games

200 matchups from 400 evaluation teams that no earlier test used: 100 of uniform teams, 100 of role-set teams. None is in
the network's training set. Teams with Illusion are left out.

| Games | Number |
| --- | --- |
| Practice: 200 decisions x 128 | 25,600 |
| Scoring: 8 choices x 8 games, against the real opponent | 12,800 |
| Scoring: the network's own sampling x 16 games | 3,200 |
| **Total** | **41,600 games** |

- The network, its training commit and the Showdown build are frozen. Both sides play with that network, sampling. Team
  sheets are closed.
- Practice, scoring and the choice of random groups use different seeds. None comes from a team.
- The first 100 decisions, 50 of each half, run one at a time on all processors and are timed.

## Details the design settles

- **Genders are fixed once per matchup.** The engine draws a missing gender from each battle's seed. Without this, the same
  two teams would look different from game to game.
- **Guessed opponents match what our player sees:** species, forme, level and gender. Every practice and scoring game checks
  that it shows the decision's Team Preview, and the run stops if one does not.
- **Our seat is fixed per matchup,** half on each side.
- **A refused draw is replaced by the next one,** up to 64 draws for the 16 rounds. After that the decision falls back.
- **A practice game that fails makes its decision fall back:** the network could not answer a request, or the game could not be
  played to its end. The network's own choice is then played, so the matchup's gain is exactly 0.
- **A scoring game that cannot be played to its end** has no result, and playing it again would fail the same way. Its whole scoring
  round is left out for that matchup: the eight choices and the two games of the network's own sampling that belong to it. Both
  sides are then still compared on the same seeds. If no round is left, the matchup counts as a gain of 0.
- **A scoring game the network loses by not answering** counts as a loss, as in an ordinary evaluation.
- All of these are failed games and count towards the 0.5% limit below.

## What the decision may know

Only our own team, what Team Preview shows, and the belief about hidden sets.

- The decision's input type has no field for the opponent's team, the real battle's seed or its result.
- A source test checks that the practice code never receives the real opponent's team.
- In the run itself, all 200 decisions are made a second time with other hidden sets behind the same Team Preview. If any
  decision changes, the run stops. A test shows that this check does catch a decision that peeks.
- The practice games use the ordinary game function. That is fine for this experiment, where only scores leave it. A real
  mode still needs the separate types that keep hypothetical games apart from real ones.

## Analysis

The gain of a matchup is the mix's result minus the network's own sampling, both on the scoring games. The mix's result is
the probability-weighted average of the eight choices, so no single draw adds noise. The main number is the average over
the 200 matchups. Its one-sided 95% lower bound uses Student's t, with the spread taken inside each half.

| Result | Decision |
| --- | --- |
| Lower bound at least +2 points, and under 1% of the decisions fell back | **Pass** |
| Lower bound at or below 0 | **Stop.** The network's own sampling stays |
| Anything between | **Not adopted.** The interval is reported and the owner decides. The run is not extended |
| Fallbacks above 5% of the decisions, or failed games above 0.5% of all games | **Invalid.** The numbers decide nothing |

There is one look at a fixed size. No score is shown before every game is played.

**Also reported, with no decision attached:** the top choice instead of the mix; 4, 8 and 12 rounds; each half; and how many
drawn opponents were refused, by reason. Refusals matter because they tilt the belief towards teams that are easy to draw.

## Speed is judged apart

The goal is 95% of the timed decisions within 60 seconds. The report says how many of the 100 met it with 16 rounds, and
with 4, 8 and 12. The figure for fewer rounds is the moment those rounds were finished while later ones already ran, so it is
slightly too slow. If 16 rounds miss the goal, the largest of 4, 8 and 12 that meets it is the candidate, and its own lower
bound must also reach +2 points. **These times are of the rented Colab machine,** not of a machine a real game would use.

## Power

Simulated from the games of an earlier test, in which the practice games knew the true sets. The error is about 1.4 points.

| True gain | Pass | Stop | In between |
| --- | --- | --- | --- |
| 0 | under 1% | 95% | 5% |
| 2 | 5% | about 55% | about 40% |
| 4 | about 45% | about 10% | about 45% |
| 5.4 | 80% | about 1% | about 19% |
| 7 | 98% | under 1% | 2% |

A clear "no" is therefore likely when there is no gain. A true gain of 2 to 4 points will often end in between, and then we
report the interval and stop there.

## What the result will not say

- The guesses come from the prior that matches our own team generators, so the gain is still somewhat optimistic for real
  opponents.
- Each of our teams meets one opponent, so it cannot show how much of a gain comes from seeing the opponent.
- It holds for this network, this regulation and closed team sheets.
