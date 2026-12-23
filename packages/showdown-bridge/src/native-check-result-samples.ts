// The NativeCheckResult share of the sample corpus (ADR-008 section 2, ADR-031 erratum E31.2). Reader-invalid ones pass the schema and
// break one rule between fields; both readers refuse them with the same words (packages/differential/test/native-check-result.test.ts,
// tests/contracts/test_native_check_result.py).
import { SAMPLE_FORMAT } from "./sample-inputs.ts";

type Cases = Record<string, unknown>;
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- a sample is edited freely below
type Draft = Record<string, any>;

const hash = (digit: string): string => digit.repeat(64);
const commit = (digit: string): string => digit.repeat(40);

/** A small run: 8 closed and 8 open battles and one the referee cannot play. */
const result = (): Draft => ({
  schema_version: 1,
  data_class: "synthetic",
  check: 2,
  engine: { backend_commit: commit("1"), backend_format: 1, showdown_commit: commit("2"), admission_hash: hash("a") },
  checkpoint: { generation: 30, preview: hash("3"), battle: hash("4"), policy_id: `policy:${hash("5")}`, run_config_hash: hash("6"), encoder_version: `enc1:${hash("7")}`, sheet_hash: hash("8") },
  corpus: {
    campaign_commit: commit("9"),
    campaign_seed: hash("b"),
    first_index: 400_000,
    declared_last_index: 400_016,
    last_index: 400_016,
    extra_steps: 0,
    max_turns: 100,
    closed_format_id: SAMPLE_FORMAT,
    open_format_id: `${SAMPLE_FORMAT}bo3`,
    team_dataset_hash: hash("c"),
    pool_hash: hash("d"),
    rule_hash: hash("e"),
    interaction_classes_hash: hash("f"),
    shown_species_hash: hash("0"),
  },
  closed: { battles: 8, steps: 90 },
  open: { battles: 8, steps: 80 },
  sheet_blocks: { read: 160, refused: 1 },
  modes: ["forced", "natural"],
  classes: [
    { id: "faint_replacement", steps: 40 },
    { id: "redirection", steps: 0 },
  ],
  unplayable: [{ index: 400_003, word: "pair-actor-forfeit" }],
  differing_battles: 0,
  differing_entities: [],
  differences: [],
});

const change = (fn: (copy: Draft) => void): Draft => {
  const copy = result();
  fn(copy);
  return copy;
};

const difference = (index: number): Draft => ({ index, step: 4, mode: "forced", kind: "channel", seat: "p1" });
const differing = (...indices: number[]): ((r: Draft) => void) => (r) => {
  r.differences = indices.map(difference);
  r.differing_battles = indices.length;
  r.differing_entities = [
    { id: "ability:intimidate", battles: 1, first_index: indices.at(-1) },
    { id: "species:incineroar", battles: indices.length, first_index: indices[0] },
  ];
};

export function nativeCheckResultSamples(): { valid: Cases; invalid: Cases; readerInvalid: Cases } {
  return {
    valid: {
      "native-check-result/no-difference": result(),
      "native-check-result/differences": change((r) => {
        differing(400_001, 400_009)(r);
        r.differences[1] = { index: 400_009, step: 0, mode: "natural", kind: "count", seat: null };
      }),
      "native-check-result/another-encoder-format": change((r) => (r.checkpoint.encoder_version = `enc2:${hash("7")}`)),
      "native-check-result/steps-added": change((r) => {
        r.corpus.declared_last_index = 400_010;
        r.corpus.extra_steps = 60;
      }),
      "native-check-result/closed-only": change((r) => {
        delete r.checkpoint.sheet_hash;
        delete r.corpus.open_format_id;
        r.closed = { battles: 16, steps: 170 };
        r.open = { battles: 0, steps: 0 };
        r.sheet_blocks = { read: 0, refused: 0 };
      }),
    },
    invalid: {
      "native-check-result/entity-without-its-count": change((r) => {
        differing(400_001)(r);
        delete r.differing_entities[0].battles;
      }),
      "native-check-result/missing-ledger": change((r) => delete r.engine.admission_hash),
      "native-check-result/extra-verdict": change((r) => (r.passed = true)),
      "native-check-result/one-mode": change((r) => (r.modes = ["natural"])),
      "native-check-result/sanitized-teams": change((r) => (r.data_class = "sanitized")),
      "native-check-result/first-check": change((r) => (r.check = 1)),
      "native-check-result/free-text-kind": change((r) => {
        differing(400_001)(r);
        r.differences[0].kind = "line 3 differs";
      }),
      "native-check-result/unknown-unplayable-word": change((r) => (r.unplayable[0].word = "timeout")),
      "native-check-result/fractional-steps": change((r) => (r.closed.steps = 90.5)),
    },
    readerInvalid: {
      "native-check-result/range-descends": change((r) => (r.corpus.declared_last_index = 400_017)),
      "native-check-result/range-not-filled": change((r) => (r.closed.battles = 7)),
      "native-check-result/extra-steps-in-the-declared-range": change((r) => (r.corpus.extra_steps = 1)),
      "native-check-result/battles-without-steps": change((r) => (r.closed.steps = 7)),
      "native-check-result/open-battles-without-a-format": change((r) => delete r.corpus.open_format_id),
      "native-check-result/blocks-without-a-sheet": change((r) => delete r.checkpoint.sheet_hash),
      "native-check-result/more-blocks-refused-than-read": change((r) => (r.sheet_blocks.refused = 161)),
      "native-check-result/classes-unsorted": change((r) => r.classes.reverse()),
      "native-check-result/class-above-all-steps": change((r) => (r.classes[0].steps = 171)),
      "native-check-result/differences-unsorted": change(differing(400_009, 400_001)),
      "native-check-result/two-differences-of-one-battle": change(differing(400_009, 400_009)),
      "native-check-result/difference-outside-the-range": change(differing(400_017)),
      "native-check-result/difference-of-an-unplayable-battle": change(differing(400_003)),
      "native-check-result/differences-not-listed": change((r) => {
        r.differing_battles = 1;
        r.differing_entities = [{ id: "species:incineroar", battles: 1, first_index: 400_001 }];
      }),
      "native-check-result/differing-without-entities": change((r) => {
        differing(400_001)(r);
        r.differing_entities = [];
      }),
      "native-check-result/entities-without-a-difference": change((r) => (r.differing_entities = [{ id: "species:incineroar", battles: 1, first_index: 400_001 }])),
      "native-check-result/entity-of-a-battle-that-does-not-differ": change((r) => {
        differing(400_001, 400_009)(r);
        r.differing_entities[0].first_index = 400_005;
      }),
      "native-check-result/entity-in-more-battles-than-differ": change((r) => {
        differing(400_001)(r);
        r.differing_entities[1].battles = 2;
      }),
      "native-check-result/entity-in-more-battles-than-are-left": change((r) => {
        differing(400_001, 400_009)(r);
        r.differing_entities[0].battles = 2;
      }),
      "native-check-result/first-difference-without-an-entity": change((r) => {
        differing(400_001, 400_009)(r);
        r.differing_entities.pop();
      }),
      "native-check-result/entities-unsorted": change((r) => {
        differing(400_001)(r);
        r.differing_entities.reverse();
      }),
    },
  };
}
