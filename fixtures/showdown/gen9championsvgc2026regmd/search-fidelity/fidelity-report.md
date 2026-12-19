# Fork-oracle fidelity report (ADR-026 slice F)

Corpora: random 40 battles / 1118 own move decisions; random-choice-lock 40 battles / 1142 own move decisions; unavailable 2 battles / 78 own move decisions; search-fidelity 164 battles / 4620 own move decisions. Decisions 6958; worlds built by the committed record 2557; refused 4401.
F2 samples 3 own candidates x 2 opponent replies per turn (a fixed stride sample of the canonical list). N_ex = 20.

## Refusals of the committed record (counted, not compared)

| code:item | decisions |
| --- | ---: |
| state_unwritten:unadmitted_id | 1649 |
| state_unwritten:locked_moves | 621 |
| state_unwritten:ability_changed | 552 |
| state_unwritten:start_trigger_restore | 279 |
| state_unwritten:item_replaced | 254 |
| state_unwritten:substitute | 211 |
| reader_flagged:- | 193 |
| v1_revealed_fact:- | 138 |
| state_unwritten:illusion_transform | 120 |
| state_unwritten:trapping | 99 |
| facts_unavailable:- | 87 |
| state_unwritten:truant_slow_start | 78 |
| state_unwritten:slot_conditions | 48 |
| v2_request:- | 25 |
| opponent_team_mismatch:- | 24 |
| engine_refused:- | 12 |
| v2_request:choice_lock | 9 |
| v4_duration:condition_duration | 2 |

## Fidelity, X-class turns apart

| mode | compared (non-X) turns | equal | share | X-class turns | X equal | X share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 1269 | 1038 | 81.79% | 1288 | 1068 | 82.91% |
| F2 | 1269 | 808 | 63.67% | 1288 | 935 | 72.59% |

F2 pairs (one pair is one own candidate against one opponent reply): non-X 6351 of 7586 equal (83.72%); X 6583 of 7721.

## Differences by kind and by cause (non-X turns)

A turn can have several causes. `writer`: a state difference classified against an item of the record or an admitted id; `information`: the player cannot know it (the opponent's exact hit points and PP, bench PP); `unmodelled`: engine state the world lacks (a volatile no writer or admitted id covers); `engine`: another field of the pre-turn state; `unclassified`: the turn differs and no pre-turn state difference names it.

| mode | outcome | draw_order | request | choice | writer | information | unmodelled | engine | unclassified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 223 | 0 | 6 | 2 | 0 | 230 | 1 | 28 | 0 |
| F2 | 444 | 0 | 13 | 4 | 0 | 461 | 6 | 39 | 0 |

### Unmodelled state behind differing turns

| engine id | F1 turns | F2 turns |
| --- | ---: | ---: |
| allyswitch | 1 | 23 |

### Information-limited state behind differing turns

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| bench_pp | 13 | 54 |
| opponent_hp | 199 | 1104 |
| opponent_pp | 230 | 1235 |

### Other pre-turn state differences behind differing turns (engine)

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| opponent_ability | 7 | 20 |
| opponent_active_slots | 21 | 95 |

## Writers of the committed record

An item passes with at least 20 exercising turns in F1 and in F2 that are equal, and no difference classified against it. "Exercised": the item is present in a non-X turn and some Pokemon acted (a `|move|` or `|cant|` line). "Blamed": a difference is classified against the item or no state difference names it. "Missed": a difference is classified against the item in a turn where the item was absent or nothing acted (the writer wrote nothing where its field differs). The F1 and F2 columns count turns; an item passes with none blamed and none missed.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| active_turns | W | 1269 | 1038 | 0 | 0 | 1269 | 808 | 0 | 0 | yes |
| bench_status | W | 74 | 61 | 0 | 0 | 74 | 50 | 0 | 0 | yes |
| choice_lock | W | 151 | 123 | 0 | 0 | 151 | 94 | 0 | 0 | yes |
| condition_duration | W | 455 | 367 | 0 | 0 | 455 | 282 | 0 | 0 | yes |
| fainted_last_turn | W | 456 | 390 | 0 | 0 | 456 | 324 | 0 | 0 | yes |
| item_removed | W | 431 | 356 | 0 | 0 | 431 | 272 | 0 | 0 | yes |
| last_move | W | 1261 | 1031 | 0 | 0 | 1261 | 801 | 0 | 0 | yes |
| protect_counter | W | 108 | 86 | 0 | 0 | 108 | 70 | 0 | 0 | yes |
| total_fainted | W | 949 | 774 | 0 | 0 | 949 | 615 | 0 | 0 | yes |
| toxic_stage | W | 82 | 64 | 0 | 0 | 82 | 43 | 0 | 0 | yes |
| turn_number | W | 1269 | 1038 | 0 | 0 | 1269 | 808 | 0 | 0 | yes |

## Candidate ids (admitted one at a time into a copy of the record)

"Exercised" for `volatile:<id>`: the Pokemon that carries it acted in the turn. For `trigger:<id>`: the single admitted id covered a scenario-start restore.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trigger:whiteherb | W | 68 | 54 | 0 | 0 | 68 | 43 | 0 | 0 | yes |
| volatile:charge | E | 4 | 4 | 0 | 0 | 4 | 3 | 0 | 0 | no |
| volatile:curse | E | 9 | 7 | 0 | 0 | 11 | 5 | 0 | 0 | no |
| volatile:disable | W | 17 | 10 | 7 | 0 | 20 | 5 | 15 | 0 | no |
| volatile:dragoncheer | E | 8 | 8 | 0 | 0 | 8 | 4 | 0 | 0 | no |
| volatile:encore | W | 12 | 11 | 0 | 0 | 14 | 11 | 0 | 0 | no |
| volatile:flashfire | E | 15 | 12 | 0 | 0 | 20 | 12 | 0 | 0 | no |
| volatile:focusenergy | E | 45 | 31 | 0 | 0 | 54 | 36 | 0 | 0 | yes |
| volatile:healblock | W | 3 | 0 | 3 | 0 | 3 | 0 | 3 | 0 | no |
| volatile:imprison | E | 7 | 6 | 0 | 0 | 8 | 7 | 0 | 0 | no |
| volatile:leechseed | E | 18 | 0 | 0 | 0 | 18 | 1 | 0 | 0 | no |
| volatile:magnetrise | W | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 0 | no |
| volatile:octolock | E | 2 | 2 | 0 | 0 | 2 | 1 | 0 | 0 | no |
| volatile:smackdown | E | 8 | 8 | 0 | 0 | 8 | 4 | 0 | 0 | no |
| volatile:taunt | W | 35 | 27 | 0 | 0 | 40 | 27 | 0 | 0 | yes |
| volatile:throatchop | W | 32 | 26 | 0 | 0 | 41 | 25 | 0 | 0 | yes |
| volatile:torment | E | 91 | 71 | 0 | 0 | 102 | 68 | 0 | 0 | yes |
| volatile:yawn | W | 36 | 30 | 0 | 0 | 40 | 28 | 0 | 0 | yes |

## Admissions this report supports

- start_trigger whiteherb (class W)
- volatile focusenergy (class E)
- volatile taunt (class W)
- volatile throatchop (class W)
- volatile torment (class E)
- volatile yawn (class W)

## Limits of the classification

- A difference is attributed by the tags of the pre-turn state difference (`stateDelta`), not by a counterfactual run. Fields it does not compare (`slotConditions`, `abilityState`, `itemState`, `lastMoveUsed`, trapping flags, some per-turn fields) cannot be named: a turn that differs because of one of them AND carries an information tag (the opponent's hit points or PP differ in most differing turns) is classified `information`. For that reason an item passes only on its EQUAL exercising turns (at least N_ex of them in F1 and in F2), and the turns that differ for another cause are not evidence for it.
- "Exercised" for a writer means it is present and some Pokemon acted: the writers that are written every turn (`active_turns`, `last_move`, `turn_number`) are exercised in every turn, so their rows say little beyond "no difference is classified against them".
- F2 samples a fixed stride of the canonical candidate list, not a ranked top-k; a turn is one unit however many pairs it has.
- The committed record is evaluated with `admitted` emptied, over the worlds it builds: refused decisions (the table at the top) are not compared.

