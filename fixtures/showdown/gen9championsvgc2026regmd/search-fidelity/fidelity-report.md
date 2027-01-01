# Fork-oracle fidelity report (ADR-026 slice F)

Corpora: random 40 battles / 1118 own move decisions; random-choice-lock 40 battles / 1142 own move decisions; unavailable 2 battles / 78 own move decisions; search-fidelity 191 battles / 5202 own move decisions; search-states 79 battles / 2048 own move decisions; search-states-held 237 battles / 6490 own move decisions. Decisions 16078; worlds built by the committed record 5600; refused 10478.
F2 samples 3 own candidates x 2 opponent replies per turn (a fixed stride sample of the canonical list). N_ex = 20.

## Refusals of the committed record (counted, not compared)

| code:item | decisions |
| --- | ---: |
| state_unwritten:unadmitted_id | 4672 |
| state_unwritten:start_trigger_restore | 2961 |
| state_unwritten:locked_moves | 1329 |
| state_unwritten:trapping | 301 |
| v1_revealed_fact:- | 251 |
| state_unwritten:illusion_transform | 242 |
| facts_unavailable:- | 217 |
| state_unwritten:slot_conditions | 112 |
| state_unwritten:substitute | 110 |
| reader_flagged:- | 101 |
| state_unwritten:truant_slow_start | 92 |
| state_unwritten:ability_changed | 42 |
| v2_request:choice_lock | 23 |
| engine_refused:- | 12 |
| state_unwritten:condition_duration | 6 |
| v2_request:- | 4 |
| state_unwritten:item_replaced | 3 |

## Fidelity, X-class turns apart

| mode | compared (non-X) turns | equal | share | X-class turns | X equal | X share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 3023 | 2456 | 81.24% | 2577 | 2137 | 82.92% |
| F2 | 3023 | 1878 | 62.12% | 2577 | 1853 | 71.9% |

F2 pairs (one pair is one own candidate against one opponent reply): non-X 14868 of 18106 equal (82.11%); X 13118 of 15445.

## Differences by kind and by cause (non-X turns)

A turn can have several causes. `writer`: a state difference classified against an item of the record or an admitted id; `information`: the player cannot know it (the opponent's exact hit points and PP, bench PP); `unmodelled`: engine state the world lacks (a volatile no writer or admitted id covers); `engine`: another field of the pre-turn state; `unclassified`: the turn differs and no pre-turn state difference names it.

| mode | outcome | draw_order | request | choice | writer | information | unmodelled | engine | unclassified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F1 | 537 | 6 | 22 | 2 | 0 | 566 | 17 | 65 | 0 |
| F2 | 1075 | 2 | 61 | 7 | 0 | 1145 | 29 | 96 | 0 |

### Unmodelled state behind differing turns

| engine id | F1 turns | F2 turns |
| --- | ---: | ---: |
| allyswitch | 2 | 29 |
| destinybond | 4 | 25 |
| unburden | 5 | 23 |
| lockon | 2 | 18 |
| metronome | 2 | 9 |
| glaiverush | 0 | 8 |
| minimize | 2 | 6 |

### Information-limited state behind differing turns

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| bench_pp | 63 | 349 |
| opponent_drag | 2 | 5 |
| opponent_hp | 475 | 2761 |
| opponent_pp | 564 | 3231 |

### Other pre-turn state differences behind differing turns (engine)

| state | F1 turns | F2 turns |
| --- | ---: | ---: |
| opponent_active_slots | 65 | 297 |

## Writers of the committed record

An item passes with at least 20 exercising turns in F1 and in F2 that are equal, and no difference classified against it. "Exercised": the item is present in a non-X turn and some Pokemon acted (a `|move|` or `|cant|` line). "Blamed": a difference is classified against the item or no state difference names it. "Missed": a difference is classified against the item in a turn where the item was absent or nothing acted (the writer wrote nothing where its field differs). The F1 and F2 columns count turns; an item passes with none blamed and none missed.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ability_changed | W | 275 | 233 | 0 | 0 | 275 | 184 | 0 | 0 | yes |
| active_turns | W | 3023 | 2456 | 0 | 0 | 3023 | 1878 | 0 | 0 | yes |
| bench_status | W | 275 | 213 | 0 | 0 | 275 | 138 | 0 | 0 | yes |
| choice_lock | W | 264 | 214 | 0 | 0 | 264 | 164 | 0 | 0 | yes |
| condition_duration | W | 1312 | 1050 | 0 | 0 | 1312 | 825 | 0 | 0 | yes |
| fainted_last_turn | W | 1163 | 979 | 0 | 0 | 1163 | 766 | 0 | 0 | yes |
| item_removed | W | 1125 | 913 | 0 | 0 | 1125 | 687 | 0 | 0 | yes |
| item_replaced | W | 102 | 80 | 0 | 0 | 102 | 68 | 0 | 0 | yes |
| last_move | W | 3015 | 2449 | 0 | 0 | 3015 | 1871 | 0 | 0 | yes |
| protect_counter | W | 215 | 189 | 0 | 0 | 215 | 139 | 0 | 0 | yes |
| substitute | W | 82 | 67 | 0 | 0 | 82 | 59 | 0 | 0 | yes |
| total_fainted | W | 2349 | 1899 | 0 | 0 | 2349 | 1477 | 0 | 0 | yes |
| toxic_stage | W | 194 | 152 | 0 | 0 | 194 | 113 | 0 | 0 | yes |
| turn_number | W | 3023 | 2456 | 0 | 0 | 3023 | 1878 | 0 | 0 | yes |
| volatile_duration | W | 82 | 67 | 0 | 0 | 82 | 59 | 0 | 0 | yes |

## Candidate ids (admitted one at a time into a copy of the record)

"Exercised" for `volatile:<id>`: the Pokemon that carries it acted in the turn. For `trigger:<id>`: the single admitted id covered a scenario-start restore.

| item | class | F1 exercised | F1 equal | F1 blamed | F1 missed | F2 exercised | F2 equal | F2 blamed | F2 missed | passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| trigger:adrenalineorb | W | 39 | 34 | 0 | 0 | 39 | 23 | 0 | 0 | yes |
| trigger:electricseed | W | 48 | 39 | 0 | 0 | 48 | 39 | 0 | 0 | yes |
| trigger:grassyseed | W | 67 | 47 | 0 | 0 | 67 | 32 | 0 | 0 | yes |
| trigger:metronome | W | 399 | 322 | 0 | 0 | 399 | 222 | 0 | 0 | yes |
| trigger:mirrorherb | W | 12 | 9 | 0 | 0 | 12 | 7 | 0 | 0 | no |
| trigger:psychicseed | W | 49 | 35 | 0 | 0 | 49 | 37 | 0 | 0 | yes |
| trigger:trace | W | 81 | 73 | 0 | 0 | 81 | 53 | 0 | 0 | yes |
| trigger:whiteherb | W | 94 | 78 | 0 | 0 | 94 | 59 | 0 | 0 | yes |
| volatile:aquaring | E | 26 | 20 | 0 | 0 | 26 | 17 | 0 | 0 | no |
| volatile:charge | E | 93 | 76 | 0 | 0 | 97 | 66 | 0 | 0 | yes |
| volatile:curse | E | 14 | 12 | 0 | 0 | 15 | 9 | 0 | 0 | no |
| volatile:disable | W | 48 | 39 | 0 | 0 | 63 | 31 | 0 | 0 | yes |
| volatile:dragoncheer | E | 37 | 33 | 0 | 0 | 39 | 28 | 0 | 0 | yes |
| volatile:encore | W | 43 | 38 | 0 | 0 | 56 | 44 | 0 | 0 | yes |
| volatile:flashfire | E | 59 | 49 | 0 | 0 | 77 | 56 | 0 | 0 | yes |
| volatile:focusenergy | E | 80 | 60 | 0 | 0 | 97 | 60 | 0 | 0 | yes |
| volatile:healblock | W | 16 | 0 | 16 | 0 | 18 | 1 | 17 | 0 | no |
| volatile:imprison | E | 17 | 11 | 0 | 0 | 18 | 15 | 0 | 0 | no |
| volatile:leechseed | W | 132 | 93 | 0 | 0 | 143 | 67 | 0 | 0 | yes |
| volatile:magnetrise | W | 2 | 2 | 0 | 0 | 2 | 2 | 0 | 0 | no |
| volatile:mustrecharge | W | 254 | 219 | 0 | 0 | 275 | 188 | 0 | 0 | yes |
| volatile:octolock | E | 4 | 3 | 0 | 0 | 4 | 2 | 0 | 0 | no |
| volatile:smackdown | E | 12 | 12 | 0 | 0 | 14 | 10 | 0 | 0 | no |
| volatile:syrupbomb | W | 0 | 0 | 0 | 0 | 2 | 1 | 0 | 0 | no |
| volatile:taunt | W | 78 | 67 | 0 | 0 | 101 | 71 | 0 | 0 | yes |
| volatile:throatchop | W | 56 | 41 | 0 | 0 | 77 | 49 | 0 | 0 | yes |
| volatile:torment | E | 146 | 117 | 0 | 0 | 166 | 109 | 0 | 0 | yes |
| volatile:typechange | W | 175 | 138 | 0 | 0 | 224 | 134 | 0 | 0 | yes |
| volatile:yawn | W | 44 | 36 | 0 | 0 | 48 | 36 | 0 | 0 | yes |

## Admissions this report supports

- start_trigger adrenalineorb (class W)
- start_trigger electricseed (class W)
- start_trigger grassyseed (class W)
- start_trigger metronome (class W)
- start_trigger psychicseed (class W)
- start_trigger trace (class W)
- start_trigger whiteherb (class W)
- volatile charge (class E)
- volatile disable (class W)
- volatile dragoncheer (class E)
- volatile encore (class W)
- volatile flashfire (class E)
- volatile focusenergy (class E)
- volatile leechseed (class W)
- volatile mustrecharge (class W)
- volatile taunt (class W)
- volatile throatchop (class W)
- volatile torment (class E)
- volatile typechange (class W)
- volatile yawn (class W)

## Limits of the classification

- A difference is attributed by the tags of the pre-turn state difference (`stateDelta`), not by a counterfactual run. Fields it does not compare (`slotConditions`, `itemState`, an ability's own state unless an effect gave the ability, the last move's result unless an item counts repeats, `lastMoveUsed`, trapping flags, some per-turn fields) cannot be named: a turn that differs because of one of them AND carries an information tag (the opponent's hit points or PP differ in most differing turns) is classified `information`. For that reason an item passes only on its EQUAL exercising turns (at least N_ex of them in F1 and in F2), and the turns that differ for another cause are not evidence for it.
- "Exercised" for a writer means it is present and some Pokemon acted: the writers that are written every turn (`active_turns`, `last_move`, `turn_number`) are exercised in every turn, so their rows say little beyond "no difference is classified against them".
- F2 samples a fixed stride of the canonical candidate list, not a ranked top-k; a turn is one unit however many pairs it has.
- The committed record is evaluated with `admitted` emptied, over the worlds it builds: refused decisions (the table at the top) are not compared.

