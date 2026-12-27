# Practice games that drop weak choices early: the plan, fixed before any game

Synthetic data only. The design is `config/experiments/preview-practice-schedule.json`; the analysis is
`scripts/preview_practice_analysis.py`. To run it, see `docs/colab-preview-practice.md`. Whatever this page does not mention is as in
`docs/preview-practice-plan.md`.

## Question

Sixteen rounds of practice games for all eight choices beat the network's own Team Preview choice, but took too long. Is half the
games enough if weak choices are dropped early?

## The schedule: 64 games instead of 128

| Stage | Rounds | Choices still in | Games |
| --- | --- | --- | --- |
| 1 | 4 | all 8 | 32 |
| 2 | 4 | the best 4 | 16 |
| 3 | 8 | the best 2 | 16 |

- A stage starts when the one before it is over.
- "Best" is the average practice result so far. Of two equal choices, the one that comes first in the decision's list stays.
- The mix is made of the last two choices only, by their average over all 16 rounds: probability proportional to
  exp(average result / 5 points).
- Only practice results decide who stays. The clock, the order in which games finish and the scoring games have no part in it. The
  analysis works out from the practice results which games had to be played, and refuses lines that hold others.

## Where the schedule comes from

**It was picked after looking at the results of the first experiment,** as one of five that were tried on its stored games. Such a
number is too good on average, and it is no evidence. This test is: other teams, other seeds, one schedule, one look.

## Games

200 matchups of 400 teams that neither the first experiment nor the test before it played: 144 of uniform teams and 56 of role-set
teams. The halves are unequal because only 113 unused role-set teams were left. The network, its training commit and the Showdown build
are those of the first experiment.

| Games | Number |
| --- | --- |
| Practice: 200 decisions x 64 | 12,800 |
| Scoring: 8 choices x 8 games, against the real opponent | 12,800 |
| Scoring: the network's own sampling x 16 games | 3,200 |
| **Total** | **28,800 games** |

## Decision

Strength is judged by the rule of the first experiment, on the average over the 200 matchups:

| Result | Decision |
| --- | --- |
| Lower bound at least +2 points, and under 1% of the decisions fell back | **Pass** |
| Lower bound at or below 0 | **Stop** |
| Anything between | **Not adopted.** The interval is reported and the owner decides. The run is not extended |
| Fallbacks above 5% of the decisions, or failed games above 0.5% of all games | **Invalid** |

Speed is judged apart: at least 95 of the 100 timed decisions within 60 seconds, all 16 rounds and the waits between the stages
included. They are counted together if more than one session was needed. How many ended within 75 and 90 seconds is reported too. **The schedule is a candidate for real play on a machine like the
tested one only if both hold.** There is no smaller version to fall back to.

**A miss is expected on 12 processors.** Calculated from the first experiment's games and times, about 66 of 100 decisions end within
60 seconds there, 87 with 16 processors and 94 with 32 or more. Above that more processors do not help, because each stage waits for
its longest game. The times measured here say whether that calculation holds.

## Power

With the spread of the first experiment the error is about 1.35 points. Calculated from that:

| True gain | Pass |
| --- | --- |
| 2 | 5% |
| 4 | about 43% |
| 5 | about 72% |
| 5.9 | about 89% |

On the stored games of the first experiment the schedule gave +4.2 points for uniform teams and +7.6 for role-set teams, so about +5.1
for the halves used here, before anything is taken off for having picked it.

## What the result will not say

- It does not compare the schedule with sixteen full rounds: those are not played here.
- The last two choices take the whole mix, so play becomes easier to predict. An opponent that adapts to it is not tested.
- The limits of the first experiment hold here too: guesses from our own generators' prior, one opponent for each team, one network,
  one regulation, closed team sheets.
