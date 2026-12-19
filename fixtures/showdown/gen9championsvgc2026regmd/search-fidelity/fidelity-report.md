# Fork-oracle fidelity report (ADR-026 slice F)

Corpora: random 40 battles / 1118 own move decisions; random-choice-lock 40 battles / 1142 own move decisions; unavailable 2 battles / 78 own move decisions; search-fidelity 171 battles / 4716 own move decisions. Decisions 7054; worlds built by the committed record 2644; refused 4410.
F2 samples 3 own candidates x 2 opponent replies per turn (a fixed stride sample of the canonical list). N_ex = 20.

## Refusals of the committed record (counted, not compared)

| code:item | decisions |
| --- | ---: |
| state_unwritten:unadmitted_id | 1661 |
| state_unwritten:locked_moves | 618 |
| state_unwritten:ability_changed | 561 |
| state_unwritten:start_trigger_restore | 283 |
| state_unwritten:item_replaced | 231 |
| state_unwritten:substitute | 212 |
| reader_flagged:- | 175 |
| v1_revealed_fact:- | 138 |
| state_unwritten:illusion_transform | 131 |
| state_unwritten:trapping | 105 |
| state_unwritten:truant_slow_start | 92 |
| facts_unavailable:- | 89 |
| state_unwritten:slot_conditions | 48 |
| v2_request:- | 25 |
| opponent_team_mismatch:- | 24 |
| engine_refused:- | 12 |
| v2_request:choice_lock | 5 |

## Fidelity, X-class turns apart

| mode | compared (non-X) turns | equal | share | X-class turns | X equal | X share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 1356 | 1110 | 81.85% | 1288 | 1072 | 83.22% |
| F2 | 1356 | 846 | 62.38% | 1288 | 931 | 72.28% |

F2 pairs (one pair is one own candidate against one opponent reply): non-X 6753 of 8108 equal (83.28%); X 6568 of 7721.

## Differences by kind and by cause (non-X turns)

A turn can have several causes. `writer`: a state difference classified against an item of the record or an admitted id; `information`: the player cannot know it (the opponent's exact hit points and PP, bench PP); `unmodelled`: engine state the world lacks (a volatile no writer or admitted id covers); `engine`: another field of the pre-turn state; `unclassified`: the turn differs and no pre-turn state difference names it.

| mode | outcome | draw_order | request | choice | writer | information | unmodelled | engine | unclassified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 238 | 0 | 6 | 2 | 0 | 245 | 1 | 31 | 0 |
| F2 | 486 | 0 | 20 | 4 | 0 | 510 | 6 | 48 | 0 |

### Unmodelled state behind differing turns

| engine id | F1 turns | F2 turns |
| --- | ---: | ---: |
| allyswitch | 1 | 23 |

### Information-limited state behind differing turns

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| bench_pp | 16 | 76 |
| opponent_hp | 211 | 1189 |
| opponent_pp | 245 | 1355 |

### Other pre-turn state differences behind differing turns (engine)

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| opponent_ability | 7 | 20 |
| opponent_active_slots | 24 | 123 |

## Writers of the committed record

An item passes with at least 20 exercising turns in F1 and in F2 that are equal, and no difference classified against it. "Exercised": the item is present in a non-X turn and some Pokemon acted (a `|move|` or `|cant|` line). "Blamed": a difference is classified against the item or no state difference names it. "Missed": a difference is classified against the item in a turn where the item was absent or nothing acted (the writer wrote nothing where its field differs). The F1 and F2 columns count turns; an item passes with none blamed and none missed.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| active_turns | W | 1356 | 1110 | 0 | 0 | 1356 | 846 | 0 | 0 | yes |
| bench_status | W | 86 | 72 | 0 | 0 | 86 | 53 | 0 | 0 | yes |
| choice_lock | W | 157 | 127 | 0 | 0 | 157 | 96 | 0 | 0 | yes |
| condition_duration | W | 486 | 394 | 0 | 0 | 486 | 299 | 0 | 0 | yes |
| fainted_last_turn | W | 488 | 416 | 0 | 0 | 488 | 341 | 0 | 0 | yes |
| item_removed | W | 475 | 391 | 0 | 0 | 475 | 291 | 0 | 0 | yes |
| last_move | W | 1348 | 1103 | 0 | 0 | 1348 | 839 | 0 | 0 | yes |
| protect_counter | W | 116 | 94 | 0 | 0 | 116 | 72 | 0 | 0 | yes |
| total_fainted | W | 1015 | 831 | 0 | 0 | 1015 | 649 | 0 | 0 | yes |
| toxic_stage | W | 105 | 83 | 0 | 0 | 105 | 55 | 0 | 0 | yes |
| turn_number | W | 1356 | 1110 | 0 | 0 | 1356 | 846 | 0 | 0 | yes |

## Candidate ids (admitted one at a time into a copy of the record)

"Exercised" for `volatile:<id>`: the Pokemon that carries it acted in the turn. For `trigger:<id>`: the single admitted id covered a scenario-start restore.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trigger:whiteherb | W | 79 | 64 | 0 | 0 | 79 | 51 | 0 | 0 | yes |
| volatile:charge | E | 4 | 4 | 0 | 0 | 4 | 3 | 0 | 0 | no |
| volatile:curse | E | 9 | 7 | 0 | 0 | 11 | 5 | 0 | 0 | no |
| volatile:disable | W | 17 | 10 | 7 | 0 | 20 | 5 | 15 | 0 | no |
| volatile:dragoncheer | E | 8 | 8 | 0 | 0 | 8 | 4 | 0 | 0 | no |
| volatile:encore | W | 12 | 11 | 0 | 0 | 16 | 13 | 0 | 0 | no |
| volatile:flashfire | E | 19 | 15 | 0 | 0 | 24 | 16 | 0 | 0 | no |
| volatile:focusenergy | E | 45 | 31 | 0 | 0 | 54 | 36 | 0 | 0 | yes |
| volatile:healblock | W | 3 | 0 | 3 | 0 | 3 | 0 | 3 | 0 | no |
| volatile:imprison | E | 7 | 6 | 0 | 0 | 8 | 7 | 0 | 0 | no |
| volatile:leechseed | E | 18 | 0 | 0 | 0 | 18 | 1 | 0 | 0 | no |
| volatile:magnetrise | W | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 0 | no |
| volatile:octolock | E | 2 | 2 | 0 | 0 | 2 | 1 | 0 | 0 | no |
| volatile:smackdown | E | 8 | 8 | 0 | 0 | 8 | 4 | 0 | 0 | no |
| volatile:taunt | W | 39 | 30 | 0 | 0 | 44 | 29 | 0 | 0 | yes |
| volatile:throatchop | W | 31 | 25 | 0 | 0 | 40 | 26 | 0 | 0 | yes |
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

