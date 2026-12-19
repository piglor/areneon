# Fork-oracle fidelity report (ADR-026 slice F)

Corpora: random 40 battles / 1118 own move decisions; random-choice-lock 40 battles / 1142 own move decisions; unavailable 2 battles / 78 own move decisions; search-fidelity 191 battles / 5202 own move decisions. Decisions 7540; worlds built by the committed record 2901; refused 4639.
F2 samples 3 own candidates x 2 opponent replies per turn (a fixed stride sample of the canonical list). N_ex = 20.

## Refusals of the committed record (counted, not compared)

| code:item | decisions |
| --- | ---: |
| state_unwritten:unadmitted_id | 1908 |
| state_unwritten:locked_moves | 670 |
| state_unwritten:ability_changed | 567 |
| state_unwritten:start_trigger_restore | 298 |
| state_unwritten:item_replaced | 236 |
| state_unwritten:substitute | 224 |
| v1_revealed_fact:- | 144 |
| state_unwritten:illusion_transform | 137 |
| state_unwritten:trapping | 119 |
| facts_unavailable:- | 93 |
| state_unwritten:truant_slow_start | 92 |
| state_unwritten:slot_conditions | 48 |
| reader_flagged:- | 37 |
| v2_request:- | 25 |
| opponent_team_mismatch:- | 24 |
| engine_refused:- | 12 |
| v2_request:choice_lock | 5 |

## Fidelity, X-class turns apart

| mode | compared (non-X) turns | equal | share | X-class turns | X equal | X share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 1528 | 1260 | 82.46% | 1373 | 1147 | 83.53% |
| F2 | 1528 | 953 | 62.36% | 1373 | 993 | 72.32% |

F2 pairs (one pair is one own candidate against one opponent reply): non-X 7604 of 9136 equal (83.23%); X 7014 of 8221.

## Differences by kind and by cause (non-X turns)

A turn can have several causes. `writer`: a state difference classified against an item of the record or an admitted id; `information`: the player cannot know it (the opponent's exact hit points and PP, bench PP); `unmodelled`: engine state the world lacks (a volatile no writer or admitted id covers); `engine`: another field of the pre-turn state; `unclassified`: the turn differs and no pre-turn state difference names it.

| mode | outcome | draw_order | request | choice | writer | information | unmodelled | engine | unclassified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 258 | 0 | 8 | 2 | 0 | 267 | 2 | 33 | 0 |
| F2 | 544 | 0 | 27 | 4 | 0 | 575 | 9 | 51 | 0 |

### Unmodelled state behind differing turns

| engine id | F1 turns | F2 turns |
| --- | ---: | ---: |
| allyswitch | 1 | 23 |
| lockon | 1 | 12 |

### Information-limited state behind differing turns

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| bench_pp | 18 | 111 |
| opponent_drag | 0 | 1 |
| opponent_hp | 229 | 1338 |
| opponent_pp | 267 | 1531 |

### Other pre-turn state differences behind differing turns (engine)

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| opponent_ability | 7 | 20 |
| opponent_active_slots | 26 | 127 |

## Writers of the committed record

An item passes with at least 20 exercising turns in F1 and in F2 that are equal, and no difference classified against it. "Exercised": the item is present in a non-X turn and some Pokemon acted (a `|move|` or `|cant|` line). "Blamed": a difference is classified against the item or no state difference names it. "Missed": a difference is classified against the item in a turn where the item was absent or nothing acted (the writer wrote nothing where its field differs). The F1 and F2 columns count turns; an item passes with none blamed and none missed.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| active_turns | W | 1528 | 1260 | 0 | 0 | 1528 | 953 | 0 | 0 | yes |
| bench_status | W | 88 | 74 | 0 | 0 | 88 | 54 | 0 | 0 | yes |
| choice_lock | W | 181 | 149 | 0 | 0 | 181 | 113 | 0 | 0 | yes |
| condition_duration | W | 540 | 441 | 0 | 0 | 540 | 337 | 0 | 0 | yes |
| fainted_last_turn | W | 553 | 472 | 0 | 0 | 553 | 385 | 0 | 0 | yes |
| item_removed | W | 538 | 447 | 0 | 0 | 538 | 337 | 0 | 0 | yes |
| last_move | W | 1520 | 1253 | 0 | 0 | 1520 | 946 | 0 | 0 | yes |
| protect_counter | W | 124 | 102 | 0 | 0 | 124 | 77 | 0 | 0 | yes |
| total_fainted | W | 1135 | 937 | 0 | 0 | 1135 | 729 | 0 | 0 | yes |
| toxic_stage | W | 111 | 89 | 0 | 0 | 111 | 59 | 0 | 0 | yes |
| turn_number | W | 1528 | 1260 | 0 | 0 | 1528 | 953 | 0 | 0 | yes |

## Candidate ids (admitted one at a time into a copy of the record)

"Exercised" for `volatile:<id>`: the Pokemon that carries it acted in the turn. For `trigger:<id>`: the single admitted id covered a scenario-start restore.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trigger:whiteherb | W | 81 | 66 | 0 | 0 | 81 | 52 | 0 | 0 | yes |
| volatile:charge | E | 4 | 4 | 0 | 0 | 4 | 3 | 0 | 0 | no |
| volatile:curse | E | 9 | 7 | 0 | 0 | 11 | 5 | 0 | 0 | no |
| volatile:disable | W | 17 | 10 | 7 | 0 | 20 | 5 | 15 | 0 | no |
| volatile:dragoncheer | E | 8 | 8 | 0 | 0 | 8 | 4 | 0 | 0 | no |
| volatile:encore | W | 28 | 25 | 0 | 0 | 36 | 30 | 0 | 0 | yes |
| volatile:flashfire | E | 47 | 38 | 0 | 0 | 63 | 46 | 0 | 0 | yes |
| volatile:focusenergy | E | 45 | 31 | 0 | 0 | 54 | 36 | 0 | 0 | yes |
| volatile:healblock | W | 3 | 0 | 3 | 0 | 3 | 0 | 3 | 0 | no |
| volatile:imprison | E | 7 | 6 | 0 | 0 | 8 | 7 | 0 | 0 | no |
| volatile:leechseed | E | 18 | 0 | 0 | 0 | 18 | 1 | 0 | 0 | no |
| volatile:magnetrise | W | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 0 | no |
| volatile:octolock | E | 2 | 2 | 0 | 0 | 2 | 1 | 0 | 0 | no |
| volatile:smackdown | E | 8 | 8 | 0 | 0 | 8 | 4 | 0 | 0 | no |
| volatile:syrupbomb | W | 0 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | no |
| volatile:taunt | W | 41 | 32 | 0 | 0 | 46 | 31 | 0 | 0 | yes |
| volatile:throatchop | W | 31 | 25 | 0 | 0 | 40 | 26 | 0 | 0 | yes |
| volatile:torment | E | 98 | 77 | 0 | 0 | 111 | 72 | 0 | 0 | yes |
| volatile:yawn | W | 36 | 30 | 0 | 0 | 40 | 28 | 0 | 0 | yes |

## Admissions this report supports

- start_trigger whiteherb (class W)
- volatile encore (class W)
- volatile flashfire (class E)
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

