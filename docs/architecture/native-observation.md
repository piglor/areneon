# Native observation crates (`crates/areneon-observe-core`, `crates/areneon-observe`, ADR-033)

Step A0 (#1590): the foundation. There is no reader, encoder, assumed-set or row port yet (A1 to A6); what exists is
what must exist before any port code, the bit-equality harness and the release identity. Rust never decides mechanics
or legality.

## `areneon-observe-core`

`#![no_std]`, no `unsafe`, and no engine, std-shell, network or GPU dependency (`tests/no_engine.rs` reads
`cargo metadata`). The panic-free lint set is on in both crates (`unwrap_used`, `expect_used`, `panic`,
`indexing_slicing`, `unreachable`, `todo`, `unimplemented`, `string_slice` denied; the root `clippy.toml` lets tests use
them): every failure is a typed `CoreError`, because a panic in the PTX build is a message-less trap.

- `capacity`: the capacities of ADR-033 section 1. A margin row that overflows is `Overflow(field)`, an observation
  fallback for the game, never a truncation. The two engine-bound rows come from the condition export at table load.
- `View`: the seven compared views (reducer, public, world-facts, history-facts, encoder, assumed-sets, rows).
- `Stub`: the Rust slot of the harness before any port; every view is `NotPorted`.

## `areneon-observe` (std)

- `jcs`: the RFC 8785 writer (ECMAScript `Number::toString`, UTF-16 key order). `serde_json` is built with
  `float_roundtrip`: without it `9007199254740993.0` parses to the wrong double. It reproduces
  `fixtures/contracts/jcs-vectors.json` and `fixtures/native-observation/jcs-vectors.json` (the ADR section 7 extras:
  control escapes, U+007F and U+2028/2029 raw, a supplementary-plane key against U+E000, lone surrogates refused);
  `canonical-json.ts` and Python reproduce the same two files.
- `harness`: a `Driver` answers a `Job` (`view`, `corpus`, `file`, `seat`) with JSON Lines, `{"index", "value"}` or
  `{"index", "refusal": {"class", "message", "line"}}`. `compare` holds two answers equal only on equal indices, equal
  JCS bytes of each value and equal refusal class, message and line; a reader stops at its first refusal, so a record
  after one is a difference. `PlantedDriver` plants each kind of difference (the negative controls); a driver that fails
  is a failed job, never a pass; `NotPorted` counts neither for nor against a run.
- `corpus`: the committed corpora (random, unavailable, illusion, transform, baton-pass, fling, revival,
  search-fidelity, `reduced/*.json`, `a2-pairs.json`) and the jobs they make. In A0 the `reduced` corpus compares the
  golden file with itself (the Python driver returns the committed state); it gets a real comparison when the Rust
  reducer exists (A2). An empty or missing corpus is an error.
- `references`: the reference drivers, each run as a subprocess reading one job line on stdin:
  Python `scripts/native_observation_ref.py` (the reducer view, the golden reduced states, the encoder as per-tensor
  SHA-256 digests and `encoder_version`) and TypeScript `packages/showdown-bridge/scripts/native-observation-ref.ts`
  (the public view, world facts, history facts, assumed sets, rows `/1` and `/2`). The harness encoder option set is
  the small optionless configuration of the encoder tests; the main lineage's option sets arrive with A3.
- `identity` and the `bit-equality` binary: see below.

With no port yet the harness runs each reference against itself (`make native-observation-harness`, needs uv, node and
the built Showdown; its tests are `#[ignore]`d so `make rust` shows them as ignored, not passed) and plants a
difference in every comparison. `bit-equality self-run --rust` compares a reference with the stub and exits 1 while
nothing is ported: a run with no equal comparison never passes. The capacity export is #1592; the seams are `Driver` (a
Rust port is one more driver) and `corpus::jobs`.

## CI sweeps (#1591)

`.github/workflows/native-sweep.yml` runs `scripts/native_observation_sweep.py` (ADR-033 section 3), with no path list:

- **light**, required on every pull request that changes more than `docs/**` and `*.md` (`sweep-scope` in `ci.yml`,
  `scripts/native_sweep_scope.py`, the base branch's copy): 16 fresh battles and every committed corpus, every view.
  Budget 15 minutes from the start of the job; the script fails a sweep over budget, it never skips or shortens one.
- **heavy**, nightly on main (the workflow's own schedule) and required of a release pull request, that is any pull
  request touching the `commit` set, `config/native-observation/bit-equality.json` or a regression recipe: 2,000 fresh
  battles, budget 3 hours. A release merges only when `ci` is green, and `ci` needs the heavy sweep of that head.
- **Fresh battles** (`packages/team-dataset/src/native-observation-fresh.ts`): `runBattle` on the pinned Showdown, the
  `random-legal` / `uniform-all` / `pending-first` mixes in turn, the dev teams of the committed fixtures, every seed
  derived from the head commit. A battle is one recipe (seed, teams, mix, actor seeds, turn limit) that replays it.
- **Comparisons** run `bit-equality self-run --all --fresh DIR` once per view, in parallel. A view with a Rust twin
  (`PORTED` in the script: reducer, public, world facts, history facts) is compared with it; the others run their
  reference against itself, and a view moves over by adding its name there when its component lands. The references run
  as `--serve` processes (one per reference per view; a job is one line in, its records and `{"done":true}` out), because
  starting the Python reference imports torch.
- **Regression corpus.** A failing fresh battle turns the run red and uploads its recipe as the artifact
  `native-sweep-regressions-<mode>` at `fixtures/native-observation/regressions/<seed hex>.json`. The fixing pull
  request commits it; every light sweep then replays it, and `bit-equality.json` lists it (corpus `regressions`), so the
  fix is a release.
- **Negative control** in every sweep job: a planted failing seed must exit 1 and leave its artifact. A stale
  `bit-equality.json` fails the job and the job uploads the regenerated file as `bit-equality-regenerated-<mode>`.
- Not yet: the encoder's option sets of the main lineage and the feature sets beyond `probe-damage/1` and `/2` (A3, A6),
  and the Ninjask-built channels of the heavy sweep (N1, #1532), which need a native campaign that writes channels;
  each joins the sweep with its component.

## Encoder (step A3a: the option-less encoder; #1595)

`areneon-observe-core::encoder` is a bit-equal port of `Encoder.encode` / `EncoderSession` of
`ml/areneon_ml/model/encoder.py` for the default configuration (no encoder option set), on the native reducer state
(`Reducer::view`). The core is `no_std` and fixed capacity (`MAX_CANDIDATES` 1024; at most 16 Pokemon, 4 actives and 16
moves in the last request); `choice.rs` ports `parse_choice`, `sha256.rs` is a one-block SHA-256 for the id bucket (its
round constants are derived by const fns). The std driver `encoder_driver.rs` loads the engine-data table (which pins
`encoder_version` and `attribute_digest`), runs a `Session` with the reference's restart rule (a log that does not extend
the lines already fed, another player or another team starts a fresh reducer; any refusal empties the session) and writes
records.

The gate (`scripts/native_encoder_gate.py`, `fixtures/native-observation/encoder-view/`, test
`crates/areneon-observe/tests/encoder_tensors.rs`): a record carries the SHA-256 of each tensor's exact bytes (little
endian; `int64` and `float32`, so float32 equality is bit equality). Jobs: every decision request of every channel
corpus (both seats), the A1 and A2 forms of `a2-pairs.json`, the golden choice corpus and the hand-written cases under
`cases/` (coverage.py branch coverage of `encoder.py` and `candidates.py` found the branches the corpora miss; each has
a case, and `HAND_WRITTEN_CASES` is their exact count). Job keys are compared in both directions. Where the languages
could differ both sides refuse with an identical record: the capacities above (`CapacityOverflow`), a non-finite value, a
query carrying `candidate_features` or `opponent_sheet` (refused as the option-less reference does), and any other
exception of the reference (`Unsupported`, the crash message). `tests/scripts/test_native_encoder_gate.py` holds the
fixtures fresh.

Remaining after A3a: the encoder options' own columns (`candidate_matchup`, `candidate_target` and `recent_history` are step
A3c below; the rest follow), the feature sets, and the per-decision latency measurement (A7). Step A3b below holds the option machinery.

### Encoder options, `encoder_version` and the whole-query digest (step A3b)

`encoder::options` ports `read_options("encoder", ...)` of `model/options.py` as typed `Options` (the std driver
`encoder_options.rs` reads them from JSON with the reference's messages: `OptionError`, or `Unsupported` where the message
prints a `repr` of a JSON value other than null, a boolean, a 64-bit integer or a string). `Config` carries the options
and `Layout::of(&Config)` states the width of each of the seven column tables (`mon_cat`, `mon_num`, `field_cat`,
`field_num`, `cand_cat`, `cand_num`, `cand_tok`) from the config, never from a constant of the buffers: the encoder, the
driver's buffers and the digests' shapes all read the `Layout`. An option adds its columns to the table it writes there
when its slice lands.

Until then every option set is refused when the encoder is built, never when a query is read: `Config::with_options`,
`Layout::of`, `Encoder::new` and `encoder_version` give `BadConfig` with the same message the Python gate states
(`scripts/native_encoder_options.py`). ADR-032 section 7's predicate refuses `opponent_sheet` and the
`probe-damage-belief/1` feature set for `native-wave` runs; the plan of record also refuses `probe-damage/3`; every other
option (`candidate_matchup`, `candidate_target`, `recent_history`, `history_facts`, `exact_volatiles`, `candidate_features`
with `probe-damage/1`, `/2` or `probe-outcome/1`) is "not ported yet" (step A3c ports the first three, step A3d `history_facts`). The first option by name decides. The option-less
`encoder_version` is the committed one; the gate fixture `option-sets.json` holds the reference's `encoder_version` and
widths for every set it can build, which each later slice checks its own sets against.

`value_only` (`Input::value_only`, ADR-026 erratum E2 decision 7) encodes the state alone: a query that carries candidates,
`candidate_features` or `opponent_sheet` is refused with the reference's message, checked after the capacities and before the
field. The whole-query digest of ADR-033 section 5.4 (`query_digest.rs`, `ml/areneon_ml/model/query_digest.py`) is SHA-256
over the unpadded tensors in name order, each as the length-prefixed name and dtype, the shape (`u32` count, `u64` sizes), the
byte count and the raw little-endian bytes; `-0.0` and NaN are bit patterns, a NaN is a typed refusal. It sits beside the
per-tensor SHA-256 of the gate, which stays (`expected.json` is unchanged).

Gate rows added (`fixtures/native-observation/encoder-view/`, written by `scripts/native_encoder_gate.py`):
`expected-query.json` (a whole-query digest for every record of every job, and the records of every job with queries of its
own read as `value_only`; a channel job has no candidates, so its value-only records must equal the ordinary ones, which both
sides assert), `option-sets.json` (40 option sets: the refused ones with their `BadConfig` record, unparsable ones with their
`OptionError` or `Unsupported` record, and the option-less one with its `encoder_version` and widths) and `digest-vectors.json`
(16 tensors-as-hex vectors: both zeros, a subnormal, both infinities, 1 and one unit in the last place, name order, shapes, and
four NaN patterns that must be refused). Negative controls: a planted NaN and a planted one-ULP difference (Rust and Python unit
tests and the vectors), and a planted flipped digest in the reference's file, which the Rust test must report.

### Encoder options `candidate_matchup`, `candidate_target` and `recent_history` (step A3c)

`Options::refusal` no longer refuses the three; every other option stays refused as in A3b, and the first refused option
by name decides the message (a ported option never refuses). `Layout::of` gives each option's columns, from the `Config`
alone: `recent_history` adds one category to a Pokemon token (its last move), 16 numbers (`RECENT_MON_NUM`: ten amounts
and ages, then one flag per side and position letter) and `2 + 3 * condition_buckets` numbers to the field token;
`candidate_matchup` adds `MATCHUP_COLUMNS` (7) categories to a candidate slot; `candidate_target` adds a token. A width
that is not in this list is not an option's.

- `recent_history`: every value is the reference's binary64 operation on the same operands in the same order, rounded once
  to `float32`. The units are the reducer's (`Recent`: damage taken in the Pokemon's own units, dealt in the usual
  target's: points of 100 for an own Pokemon's foe, exact hit points for an opponent's). The turns since each condition
  began are summed per bucket as binary64 in the reference's name order (`sorted(began)`) and rounded once; the columns of
  a bucket are written from the sorted names without a scratch row. A `last_target` that names no position is the
  reference's `EncodingError`.
- `candidate_target`: the token of the Pokemon a move's target location names (a foe in active slot `L - 1`, an own
  position of the request's order for `L < 0`), `-1` for none, a fainted Pokemon or an index the roster lacks.
- `candidate_matchup`: per place (the two opposing slots and the ally) the move's chart cell for each of the two types the
  place shows, then the same-type flag. The type chart, the species' and moves' types and the Status category are not
  constants of the crate: the std driver builds a `Chart` from the hashed engine-data export (the table the reference's
  `GameData.from_table` reads), aligned with the sorted species and move lists, and `encoder_version` hashes the chart's
  code count with the table. `Encoder::new` refuses (`BadConfig`) an option set that needs the chart when it is missing or
  not aligned. A species that shows more than two types is the reference's `GameDataError`.

`encoder_version` is now computed natively for every set the encoder takes (config options, layout and the options'
constants, in the same JSON as the reference) and equals the reference's string: `option-sets.json` holds it for each, with
the widths, and the Rust test checks both.

Gate rows added: `fixtures/native-observation/encoder-view/options/<set>.json`, one per set of `PORTED_SETS` (`matchup`,
`target`, `recent`, `matchup-target`, `matchup-recent`, `target-recent`, `matchup-target-recent`): the set's options,
`encoder_version` and widths, and for every job of the gate (every channel corpus decision of both seats, the A1 and A2
forms, the golden choice corpus, the hand-written cases and `option-cases/`) the SHA-256 of the JCS record of each query,
which holds the per-tensor SHA-256 and the whole-query digest together, plus the same records read as `value_only` for the
jobs with candidates (a channel job has no candidates, so the Rust test holds its value-only records equal to the plain
ones). `option-cases/` holds hand-written cases (four of A3c, two of A3d below) read only under an option set (so the option-less `expected.json`
stays byte for byte what A3a wrote): every unit rule of `recent_history`, every position a `last_target` names, a reset on
a switch and on a faint, condition turns that share a bucket and the swap of side conditions (Court Change), every target
location, and the matchup of a full board, a foe with one type, an empty foe slot, a fainted foe and ally, a copied
species and a request without the ally. `tests/scripts/test_native_encoder_option_cases.py` holds each to the rule it was
written for. A planted flipped digest in a set's records and in its value-only records is found by the Rust test.

### Encoder option `history_facts` (step A3d)

`Options::refusal` no longer refuses `history_facts` (alone, with the ported options, as the lineage's `candidate_matchup` +
`recent_history` + `history_facts`, and as `value_only`); `exact_volatiles`, `candidate_features` and `opponent_sheet` stay
refused. `Layout::of` adds, from the `Config` and the history data alone: 3 categories (`history_state`, `history_roster`,
`history_last_item`) and `20 + max_moves` numbers to a Pokemon token, and 2 categories (`history_available`, `history_last_move`)
and `2 + 2 * 3 * slot_conditions` numbers to the field token. `Config::history_slots` is the history data's slot condition count
(a layout without it is a `BadConfig`).

The facts are read as values from the A2 reader (`HistoryReader::facts`, `Facts`, `OccupantFact`, `RosterFact`), never by
re-parsing its JSON. The stall counter's maximum and the slot condition ids are the reviewed history data's; `Encoder::new`
checks the count, a positive maximum and unique ASCII ids (so a byte sort is the reference's sorted-id order). A reader that
refused a line gives every Pokemon `UNKNOWN` in all three categories with zero numbers and the field `[UNKNOWN, NONE]`.
`encoder_version` gains the option and the `history_facts` constants (format, count scale, stall maximum, slot ids and letters).

Gate rows added: `options/history.json`, `matchup-recent-history.json`, `matchup-target-recent-history.json` (10 ported sets in
all) and two cases in `option-cases/` (`history-facts-of-every-kind.json`, `history-unknowns-and-a-refused-tracker.json`: every
category of every column, mid-turn marks, pending slot effects, an unsettled last item, an unknown attacker, a revealed Illusion and
a tracker that refused a line). `expected.json` is byte for byte unchanged.

Branches no log can reach (the reducer refuses an unknown move in a request, never writes a `last_target` that names no
position and never gives a species three types) are covered by the core's unit tests, which build the state directly.

### Encoder option `candidate_features`, feature set `probe-outcome/1` (step A6; #1599)

The native encoder reads the `candidate_features` of a query and places its rows in the same columns as the
reference (`Encoder._encode_state`): the damage rows of a candidate's move parts, the threats, the speed rows (own
columns of `mon_cat` and the mega speed of a slot), the own and foe priority rows and the `outcomes` blocks
(`cand_cat`, `cand_num`, `thr_*`, `foe_*`). The rows are built by the TS probe service; the encoder only places them,
and what it needs is the reference's: a Status move part needs no row, a spread move one per living foe, a
switch-in a speed row. Every missing or duplicated row is the reference's refusal with its message and in its order.

* `areneon-observe-core/src/encoder/features.rs` holds the typed rows and the pure column functions (no panic path,
  fixed capacities of the contract: 128 rows, 512 threats, 128 speeds, 128 own and 128 foe priorities, 1024
  outcomes), `probe.rs` the part of the encoder that reads them.
* `areneon-observe/src/feature_rows.rs` reads the JSON in the closed shape of the contract. Any other shape (an
  unknown field such as a `belief_threats` array, a float where an integer is, a number out of its range, an array past
  its bound) is the CRASH refusal on both sides: the Python subset states the same guard
  (`scripts/native_encoder_subset.py`, `feature_shape_ok`), so a refusal is not a difference.
* A value-only query is refused under the option (the encoder fills columns from rows), as the reference does.
  `probe-damage/1` and `/2` follow in step A5b (below); `/3`, the belief set, `exact_volatiles` and `opponent_sheet` stay refused.
* The gate (`scripts/native_encoder_features.py`, `fixtures/native-observation/encoder-view/features/`,
  `crates/areneon-observe/tests/encoder_features.rs`) holds Rust equal to the reference, per-tensor SHA-256 and
  whole-query digest, on every channel (no candidates, empty rows), on the pairs and choice corpora with rows
  synthesized from each query's channel and candidates (varied and in range, a share unsupported with each closed
  reason) and on hand-written cases for every refusal, for three option sets. The synthetic rows are not the
  probe's answers: the gate holds the reading, not the probe.

## Damage rows, `probe-damage/1` and `/2` as query rounds (step A5a; #1598)

`crates/areneon-observe/src/rows_driver.rs` builds the `probe-damage/1` and `/2` rows from a request, the reader state and a memo of probe answers keyed by query hash. A build is a pure pass: a query the memo lacks is collected, the pass goes on where it can, and a non-empty set discards the pass. The driver answers the set as one batch (`Probe::answer`), fills the memo and runs the pass again until a pass asks nothing new. A refusal of the probe is an answer too, and per the #1246 rule it makes only its row `unsupported` (reason `query_kind`). The assumed-set round machine of A4 supplies the foes' sets. The pure parts (joint choice parser, target kinds, damage shares) live in the `no_std` core under `features/`.

The gate (`crates/areneon-observe/tests/damage_rows.rs`) is oracle-answered and commits no fixture. In the CI `rust` job `packages/showdown-bridge/scripts/native-rows-ref.ts` runs the TypeScript builders over every committed battle and both seats into `$RUNNER_TEMP/rows-ref`, recording the rows, the engine's candidates and every probe answer by query hash. The committed open-sheet games are among them. Such a game's channel is judged by the open sheet regime and everything else is the closed format's, as in play and training: the rows assume the typical set of an opposing Pokemon in open games too, and the sheets change neither a row nor a query (`packages/showdown-bridge/test/native-rows-ref.test.ts`, which also holds a closed game's rows equal for another real opponent and shows that a set source that reads the real team is caught). With `--field-state` the script writes the rows of `probe-damage/4` and `probe-damage-sheet/1` to a directory of their own (`ARENEON_FIELD_STATE_REF`), which a test of its own replays the same way. The Rust test replays them: the records must be byte-equal, the queries asked must equal the answer table in both directions, and none is asked twice. A changed answer must change the rows, and a missing answer is an error, never a row. Without `ARENEON_ROWS_REF` the test skips; `ARENEON_REQUIRE_ROWS_REF=1` (set in CI) makes that a failure.

Not in this step: the encoder option `candidate_features` refused `probe-damage/1` and `/2` until the encoder consumed these rows (step A5b, below), and the production `Probe` (the `ninjask::declared` fast path with the probe service on abstention) is still the loop's.

A game chooses the sets it builds (`Sets::One`, `Two`, `Both`, `Four` or `Sheet`); `/1` alone asks none of `/2`'s queries. `SeatRows` reads one seat's channel forward once: `next_request` takes the channel so far, goes on after the last line it read and builds the next move request, and `Kept` holds the answers between requests. `records` is a loop over it. A refused request ends the seat's rows, as it ends the reference's stream and as the policy seat forfeits on it: every later call is an error.

The opposing sets come from a source (`FoeSets`): for each living opposing active its paste, whether it has Mega Evolved, its shown hit points and the moves to ask about. `AssumedSets` is the reference's source, the assumed set. A source is given the player's own view only. What a source reads is part of the feature set, so a run with another source needs another feature set id.

**`probe-damage/4` and `probe-damage-sheet/1`** are `/1`'s rows with each Pokemon as it is on the field now (`rows_driver/corrected.rs`, `shown_state.rs`; the rules are in `features.md`). The reader's state does not say everything they need, so `SeatRows` keeps two more things of the lines it reads forward: the opponent's abilities as shown (`FoeAbilities`) and the opponent's `|showteam|` line. Both come from the player's own channel, and only the sheet set is handed the sheet. `SheetSets` is its source of the opposing sets: the sheet where the request has one, else the assumed sets, so a closed-sheet game has `/4`'s rows. The forms that exist only in battle are the `battle_formes` of `form-table.json`. `Kept` counts the rows made and those without a number by cause. A run config cannot name either set yet.

The four approximations of the driver are documented in the header of `rows_driver.rs` and refused rather than guessed. A5b's review notes are in: `assumed_hp` is checked i64 arithmetic (an absurd denominator is the assumed-set refusal, never an overflow), `group()` casts the action index with `u64::try_from`, the clippy allow at the top of the file is narrowed to the lints it needs, and the gate prints how many records it holds, how many are the reference's refusals, how many probe answers are refusals and how many files end in a request the engine could not enumerate (held to the records before it); it asserts that the first two are not zero, so a corpus that stopped exercising a refusal path fails instead of passing quietly.

## Encoder option `candidate_features`, feature sets `probe-damage/1` and `/2` (step A5b; #1598)

The encoder takes the other two feature sets of the reference. `probe-damage/1` has the damage `rows` alone; `/2` adds the four arrays (`threats`, `speeds`, `own_priorities`, `foe_priorities`); `probe-outcome/1` (A6) adds `outcomes`. `FeatureSetId::reads_arrays` and `reads_outcomes` are the reference's `reads_arrays` and `reads_outcomes`, and every width follows from them:

| set | `mon_cat` | `cand_cat` per slot | `cand_num` per slot | `thr_*`, `foe_*` tensors |
| --- | --- | --- | --- | --- |
| `probe-damage/1` | base | + one row kind per foe location | five damage numbers per foe location | none |
| `probe-damage/2` | + a speed relation per foe location | + the row kinds, the own priority kind, a Mega speed relation per foe location | + the own priority | threats and foe priorities |
| `probe-outcome/1` | as `/2` | as `/2` + outcome columns | as `/2` + outcome numbers | as `/2` |

(`SLOTS` foe locations, 2 in a doubles layout, as the reference's.) What differs besides the layout:

* `history_unknown` is `probe-outcome/1`'s alone. A row with it under `/1` or `/2` is the reference's `RowError`, a crash, at the point where the row is read (`category`, `probe_category`, `speed_category` take the set's flag). Every other reason index is the same across the sets (`history_unknown` is last).
* A `/1` query carrying any of the four arrays, or a `/1` or `/2` query carrying `outcomes`, is refused with the reference's messages (`the query carries arrays this feature set does not read`, `the query carries outcomes this feature set does not read`), after the set check and before the rows are indexed. A `/2` query lacks the array `outcomes` nowhere: `Arrays::of` asks for it only under `probe-outcome/1`.
* `encoder_version` hashes the set's own words: the kinds without `history_unknown` for `/1` and `/2`, the arrays' kinds for `/2`, the outcomes' words for `probe-outcome/1` alone.
* The encoder reads the rows as the builders of A5a write them: the records of `rows_driver` hold each set's object in the contract's closed shape, and the row gate (`tests/damage_rows.rs`) passes every record of every battle and both seats through `feature_rows::parse`, which is the encoder's reader (the number of objects read is printed).

The gate is A6's, extended (`scripts/native_encoder_features.py`): `damage-1`, `damage-2` and `matchup-target-recent-history-damage-2` (the lineage's options with `/2`) next to the three outcome sets. The rows of each query are the outcome set's, written once in `features/rows.json`, and `for_set` (Python) and `for_set` of the Rust test turn them into the `/1` or `/2` object (no outcomes, no arrays for `/1`, `history_unknown` replaced by `random_effect`). Sixteen hand cases of `features/cases-damage/` run under the damage sets (the arrays a set does not read, an array it lacks, a reason it lacks in a row, a threat, a speed, an own and a foe priority, a duplicate row, no rows at all, an object of another set); the 32 cases of `features/cases/` run under the outcome sets. Both sides compare the per-tensor SHA-256 and the whole-query digest of every record, plain and as `value_only`, and `option-sets.json` states that the two damage sets are taken (the refusals of the other sets are unchanged; the refusal-order case now names `probe-damage/3`).

**Out of scope, as before:** the production probe (`ninjask::declared` with the TS probe service behind it) and the request phases that carry no move (Team Preview, a forced switch and a wait have no rows in the reference either). `areneon-loop` still refuses `candidate_features` (`EncodeError::Features`): the loop gets rows when the production probe exists.

## Assumed sets (step A4, the round machine; #1597)

`areneon-observe-core::assumed` ports `buildAssumedSet` and `assumedForG` (`damage-aware-assumed-set.ts`,
`damage-aware-view.ts`; both unchanged) as a state machine. It reads one opposing active from the public view
(`PublicReader::opponent_active`, `MonFacts`) and the vocabulary, the exported names and the reviewed record (`Data`), and
asks typed questions: `Ask::Legality` (the pre-validation set, written by `write_pre`) and `Ask::Declared` (the
declared-status probe query, `write_declared`). It never decides legality or whether a status is blocked; the std shell
answers through the `LegalityCache` (one batch per cycle, the machines of every active together) and a declared oracle (the
mechanics probe; the gate replays the reference's recorded verdicts). A public status with no revealed ability and a
blocked verdict rules the set's ability out and asks again; the ruled-out list holds `RULED_OUT` (8) names, a ninth is
`Fail::Overflow(Abilities)`, and every other capacity refuses the same way. A reference refusal (`AssumedSetError`) is a
result, not an error. `Machine::resume` can be parked for any number of cycles: the answer never depends on when it comes.

The one place the languages differ: an item the exported names (`fixtures/showdown/<format>/assumed-set-names.json`,
`export-assumed-set-names.ts`, byte-checked by a test) lack. The reference's dex would give the id back; the native
side refuses `assumed: an item outside the exported names`, and the gate's reference writes the same refusal. Gate:
`fixtures/native-observation/assumed-sets/` (`native-assumed-gate.ts`; digests of every record over raw writer bytes for
every channel corpus, both seats, and 22 hand-written cases that reach blocked declared rounds, a Mega with a stone,
known and lost items, a forme outside the roster, unplaceable moves and two actives in the same cycles), the
Rust test `tests/assumed_sets.rs` (both-direction key checks, an exact case count, cold, warm and per-channel caches
equal, no more and no fewer legality answers than recorded). Reference branches the real engine and reader cannot reach, so only the core unit tests cover them: every ability of an entry blocked (`NoAbility` after rounds), an empty ability or move pool (`NoAbility`, `NoMove`), a hit-point denominator other than 100 (the reader flags it and keeps 100, `ShownDenominator`) and a legal set whose paste does not round-trip (`NotCanonical`). Not here: the production declared oracle (the probe through
the service) and the encoder rows that read the sets (L4b).

## Encoder option `opponent_sheet`

The encoder takes the `opponent_sheet` option (`{"feature_set": "opponent-sheet/1", "feature_set_hash": ...}`) and writes its
columns, bit-equal to `model/sheet.py` and `Encoder._sheet_columns`. The block is a value its builder made from the
player's own channel (the engine-sent sheet in the open regime, the belief's marginals in the closed one); the encoder
only places it: one slot per previewed opponent (an added Illusion entry has none), each slot on the token of its
roster entry. Own tokens and an entry with no slot read nothing (`NONE`, zeros).

* A Pokémon token gets 24 categories (the block's refusal code, the five sources, then the entry ids of item, ability,
  nature and moves, padded with `NONE` to `k` 4, 3, 3 and 8) and 26 numbers (the brought share and the top share of
  each entry field, then the entries' shares, padded with zeros, and the `other` shares of item, ability and nature),
  after the columns of `history_facts` and before the speed columns of the sets with the four arrays. A nature has no
  vocabulary in the engine data: its id is the SHA-256 bucket (4096) of the id; an item entry with a null id is `NONE`.
* The refusals are the reference's, in its order: a block missing, of another feature set, with not one slot per
  previewed opponent, a slot of another species than its entry, a field with more entries than its `k` or an id the
  engine data lacks. A value-only query is refused under the option, as the reference does.
* `areneon-observe-core/src/encoder/sheet.rs` holds the typed block and the column function (no panic path);
  `areneon-observe/src/sheet_block.rs` reads the JSON in the closed shape of the contract, and any other shape (an
  unknown field, a float where an integer is, a number out of its range, a word outside its enum, an array past its
  bound) is the CRASH refusal on both sides (`scripts/native_encoder_subset.py`, `sheet_shape_ok`).
* `encoder_version` gains the option and the sheet constants (words, `k` values, bucket count).
* The gate (`scripts/native_encoder_sheet.py`, `fixtures/native-observation/encoder-view/sheet/`,
  `crates/areneon-observe/tests/encoder_sheet.rs`) holds Rust equal to the reference, per-tensor SHA-256 and
  whole-query digest, on the pairs and choice corpora with a synthetic block per query (every source, between none and
  `k` entries per field, a null item id, a refusal code on about one block in eleven) for three option sets (the
  sheet alone, with the lineage's options, and with `probe-damage/2` so the speed columns after the sheet's are
  checked in place), and on hand-written cases for every refusal of the encoder and of the block reader.

The native loop does not build blocks yet: the row encoder of the loop still refuses a configuration with
`opponent_sheet`, and the run-level predicate (`native_wave_refusals`) still refuses the option.

## Release identity (ADR-033 section 7)

`config/native-observation/bit-equality.json` lists every corpus file with its SHA-256, the feature sets, the harness
encoder option set with its `encoder_version`, the Showdown pin and Ninjask commit (gitlinks), the git tree hashes of
both crates and the SHA-256 of `Cargo.lock`, `rust-toolchain.toml` and the root `Cargo.toml`. `corpus_sha256` is the
SHA-256 of its JCS bytes; the file sits outside the crates, so the identity has no self-reference.

- `bit-equality check` (in `make rust`, `--offline`) fails when the file is stale against the crate trees, the hashed
  files or the corpora, and names why. `--offline` skips `encoder_versions` (it needs the Python reference): only the
  full `check` in `make native-observation-harness` compares them.
- After a crate, lock, toolchain or corpus change: commit that change, then
  `cargo run -p areneon-observe --bin bit-equality -- generate` (it refuses a dirty commit set, because a tree hash
  names committed content), then commit the file. That is a release PR; the heavy sweep (#1591) is required of it. By
  the ADR section 7 rule every crate-touching PR, lock or toolchain change, Dependabot `cargo` PR and PR that rewrites
  a golden or corpus fixture is a release PR and must regenerate `bit-equality.json`.
- `bit-equality commit` prints `commit` and `corpus_sha256`. `commit` is
  `git log -1 --first-parent --format=%H -- <commit set>` (the two crates, `Cargo.lock`, `rust-toolchain.toml`, the
  root `Cargo.toml`). `derive_commit` refuses a dirty tree over the commit set and `config/native-observation/`, and a
  shallow clone.

## Gates

`make rust` (fmt, clippy `-D warnings` with the panic lints, `cargo llvm-cov`: 90% of lines in total and per file,
`scripts/check_rust_coverage.py`; `cargo check` of the core for `thumbv7em-none-eabi`, which has no std; the staleness
check), `make rust-deny`, Dependabot `cargo`.
