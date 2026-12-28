// The result of the check with the run's own model, from made-up lines: what is counted, what a difference names, and what is refused.
import { readNativeCheckResultText, nativeCheckResultText } from "@areneon/differential";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { loadInteractionClasses } from "../src/differential-battle.ts";
import type { CampaignBattle, CampaignDifference, CampaignLine, CampaignSource, UnplayableBattle } from "../src/native-campaign.ts";
import type { PairIdentity } from "../src/native-campaign-pair.ts";
import { loadNativeCheckRule } from "../src/native-check-rule.ts";
import { OWN_MODEL_MIXES, type OwnModelCheckInput, ownModelCheckResult } from "../src/native-check-two.ts";

const hash = (digit: string): string => digit.repeat(64);
const FIRST = 400_000;
const classes = loadInteractionClasses();
const [shown, other] = classes.classes.map((c) => c.id as string) as [string, string];
const PAIR = { lineage_id: "l", run_config_hash: hash("6"), generation: 30, member: null, checkpoints: { preview: hash("3"), battle: hash("4") }, encoder_version: `enc5:${hash("7")}`, features_hash: null, play: null, policy_id: `policy:${hash("5")}`, mode: "sample", sheet_hash: hash("8") } as unknown as PairIdentity;
const source: CampaignSource = { fork_commit: "1".repeat(40), pool_hash: hash("d"), format_id: ACTIVE_FORMAT, max_turns: 100, shown_species: hash("0"), actor_mix: { mixes: [...OWN_MODEL_MIXES], pair: PAIR, open_format: ACTIVE_OPEN_FORMAT } };

/** Battle `index` of three steps: the odd ones are open-sheet games. */
const battle = (index: number, difference: Omit<CampaignDifference, "where"> | null = null): CampaignBattle => ({
  source,
  index,
  battle_id: `fresh/pair/${index}`,
  format_id: index % 2 === 0 ? ACTIVE_FORMAT : ACTIVE_OPEN_FORMAT,
  seed: `s${index}`,
  team_hashes: { p1: hash("a"), p2: hash("b") },
  steps: 3,
  base: ["species:a"],
  exercised: [["move:a"], ["move:b"], ["move:c"]],
  classes: [[shown], [], [shown]],
  difference: difference === null ? null : { ...difference, where: "$" },
  blocks: { requests: 6, refused: 1 },
  ms: { record: 1, natural: 1, forced: 1 },
});
const lost = (index: number): UnplayableBattle => ({ source, index, unplayable: { phase: "record", engine_error: "pair-actor-forfeit" } });
const input = (lines: readonly CampaignLine[], over: Partial<OwnModelCheckInput> = {}): OwnModelCheckInput => ({
  rule: loadNativeCheckRule(),
  source,
  lines,
  first: FIRST,
  declared_last: FIRST + lines.length - 1,
  last: FIRST + lines.length - 1,
  classes,
  backend_format: 1,
  showdown_commit: "2".repeat(40),
  admission_hash: hash("e"),
  campaign_commit: "9".repeat(40),
  team_dataset_hash: hash("c"),
  verify: () => undefined,
  verifyUnplayable: () => undefined,
  ...over,
});

describe("the check with the run's own model", () => {
  it("counts every battle, closed and open apart, and the steps of every class", () => {
    const lines = [battle(FIRST + 2), lost(FIRST + 3), battle(FIRST), battle(FIRST + 1)];
    const result = ownModelCheckResult(input(lines));
    expect(result.closed).toEqual({ battles: 2, steps: 6 });
    expect(result.open).toEqual({ battles: 1, steps: 3 });
    expect(result.sheet_blocks).toEqual({ read: 18, refused: 3 });
    expect(result.unplayable).toEqual([{ index: FIRST + 3, word: "pair-actor-forfeit" }]);
    expect(result.classes).toHaveLength(classes.classes.length);
    expect(Object.fromEntries(result.classes.map((c) => [c.id, c.steps]))).toMatchObject({ [shown]: 6, [other]: 0 });
    expect(result.checkpoint).toMatchObject({ generation: 30, sheet_hash: hash("8") });
    expect(result.corpus).toMatchObject({ first_index: FIRST, last_index: FIRST + 3, extra_steps: 0 });
    expect([result.differing_battles, result.differences, result.differing_entities]).toEqual([0, [], []]);
    expect(readNativeCheckResultText(nativeCheckResultText(result))).toEqual(result);
  });

  it("counts the steps of the battles that were added after the declared ones", () => {
    const lines = [0, 1, 2, 3].map((k) => battle(FIRST + k));
    const { corpus } = ownModelCheckResult(input(lines, { declared_last: FIRST + 1 }));
    expect(corpus).toMatchObject({ declared_last_index: FIRST + 1, last_index: FIRST + 3, extra_steps: 6 });
  });

  it("names what was active in each differing step, and counts no step after it", () => {
    const lines = [battle(FIRST), battle(FIRST + 1, { mode: "natural", kind: "channel", step: 0, seat: "p1" }), battle(FIRST + 2, { mode: "forced", kind: "count", step: 1, seat: null })];
    const result = ownModelCheckResult(input(lines));
    expect([result.closed.steps, result.open.steps]).toEqual([5, 1]);
    expect(result.differing_battles).toBe(2);
    expect(result.differences).toEqual([
      { index: FIRST + 1, step: 0, mode: "natural", kind: "channel", seat: "p1" },
      { index: FIRST + 2, step: 1, mode: "forced", kind: "count", seat: null },
    ]);
    // move:c came after both differences.
    expect(result.differing_entities).toEqual([
      { id: "move:a", battles: 2, first_index: FIRST + 1 },
      { id: "move:b", battles: 1, first_index: FIRST + 2 },
      { id: "species:a", battles: 2, first_index: FIRST + 1 },
    ]);
  });

  it("takes a model without the sheet, whose battles are all closed", () => {
    const { sheet_hash: _gone, ...plain } = PAIR;
    const closed: CampaignSource = { ...source, actor_mix: { mixes: ["pair"], pair: plain as PairIdentity } };
    const { blocks: _none, format_id: _closed, ...line } = battle(FIRST);
    const result = ownModelCheckResult(input([{ ...line, source: closed }], { source: closed }));
    expect(result.open).toEqual({ battles: 0, steps: 0 });
    expect(result.corpus.open_format_id).toBeUndefined();
    expect(result.checkpoint.sheet_hash).toBeUndefined();
    expect(result.sheet_blocks).toEqual({ read: 0, refused: 0 });
  });

  it("refuses a gap, a battle twice, another corpus, an unknown class, and what a verifier refuses", () => {
    const [a, b, c] = [battle(FIRST), battle(FIRST + 1), battle(FIRST + 2)];
    expect(() => ownModelCheckResult(input([a, c], { last: FIRST + 2 }))).toThrow("without a gap");
    expect(() => ownModelCheckResult(input([a, a, b]))).toThrow("without a gap");
    expect(() => ownModelCheckResult(input([a], { source: { ...source, actor_mix: { mixes: ["random-legal", "pair"], pair: PAIR } } }))).toThrow("that model alone played");
    const { actor_mix: _nobody, ...scripted } = source;
    expect(() => ownModelCheckResult(input([a], { source: scripted }))).toThrow("that model alone played");
    expect(() => ownModelCheckResult(input([{ ...a, classes: [["not-a-class"], [], []] }]))).toThrow("the classes file does not have");
    const refuse = (word: string) => () => {
      throw new Error(word);
    };
    expect(() => ownModelCheckResult(input([a], { verify: refuse("another draw") }))).toThrow("another draw");
    expect(() => ownModelCheckResult(input([a, lost(FIRST + 1)], { verifyUnplayable: refuse("not recorded again") }))).toThrow("not recorded again");
  });
});
