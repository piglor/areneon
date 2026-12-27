// Shadow evidence left game by game, wherever a game was replayed, joins into the report that one place gives for the whole sample.
import { type BackendAdmission, admissionHash, withCorpus } from "@areneon/differential";
import type { BattleStepOutput } from "@areneon/differential/battle";
import { beforeAll, describe, expect, it } from "vitest";
import { afterShadow, classifyDifferences, type ForcedOutcome, type GameEvidence, gameEvidence, joinEvidence, newStanding, readShadowEvidence, REFERENCE_LIMIT, runShadow, ShadowEvidenceError, shadowEvidenceText, type ShadowReport } from "../src/index.ts";
import { BACKEND, classes, echo, entitiesOf, ledgerOf, reportOf, traceNamed } from "./shadow-support.ts";

const KINDS = { "game-0": "equal", "game-1": "limit", "game-2": "differs", "game-3": "equal", "game-4": "differs", "game-5": "limit" } as const;
const ids = Object.keys(KINDS) as (keyof typeof KINDS)[];
let ledger: BackendAdmission;
beforeAll(() => {
  ledger = ledgerOf([{ count: 60, entities: entitiesOf(traceNamed("x")) }]);
});
const input = () => ({ generation: 3, attempt: 2, plan_hash: "8".repeat(64), games: ids.map((id) => ({ id, entities: entitiesOf(traceNamed(id)) })), ledger, routing_format: 2 as const });
const shadow = async (games: ReturnType<typeof input>["games"]): Promise<ShadowReport> =>
  (await runShadow({
    ...input(),
    games,
    classes,
    backend_commit: BACKEND.backend_commit,
    replay: (id) => Promise.resolve(KINDS[id as keyof typeof KINDS] === "limit" ? REFERENCE_LIMIT : traceNamed(id)),
    recorded: (id) => echo(traceNamed(id)).map((step, at): BattleStepOutput => (KINDS[id as keyof typeof KINDS] === "differs" && at === 0 ? { ...step, draws: [] } : step)),
  })) as ShadowReport;
const forcedOf = (id: string): ForcedOutcome | null => (KINDS[id as keyof typeof KINDS] === "differs" ? "equal" : null);
/** Each game compared alone, stored and read again. */
const evidence = async (): Promise<Map<string, GameEvidence>> => {
  const alone = await Promise.all(input().games.map(async (game) => gameEvidence(await shadow([game]), forcedOf(game.id))));
  return new Map(readShadowEvidence(shadowEvidenceText(alone)).map((one) => [one.game, one]));
};

describe("shadow evidence", () => {
  it("joins into the report over the whole sample, with the same exposure, decision and revised ledger", async () => {
    const whole = await shadow(input().games);
    const joined = joinEvidence(input(), ids, await evidence()) as ShadowReport;
    expect(joined).toEqual(whole);
    expect(joined.differences).toHaveLength(2);
    expect(joined.reference_limit).toEqual(["game-1", "game-5"]);
    expect(admissionHash(withCorpus(ledger, joined.tally))).toBe(admissionHash(withCorpus(ledger, whole.tally)));
    const decided = async (report: ShadowReport) =>
      afterShadow(newStanding(ledger), { generation: 3, attempt: 1, at: 1, report: { ...report, attempt: 1 }, entities: [], classes: await classifyDifferences(report, (id) => Promise.resolve(forcedOf(id) as ForcedOutcome)) });
    expect(await decided(joined)).toEqual(await decided(whole));
  });

  it("joins a part of the sample as a check of that part, and has nothing to say without native games", async () => {
    const all = await evidence();
    expect(joinEvidence(input(), ["game-0", "game-3"], all)).toMatchObject({ sample: ["game-0", "game-3"], battles: 2, differences: [], reference_limit: [] });
    expect(joinEvidence({ ...input(), games: [] }, [], all)).toBeNull();
    all.delete("game-3");
    expect(() => joinEvidence(input(), ids, all)).toThrow("a game of the shadow sample has no evidence");
    const { exposure } = joinEvidence({ ...input(), routing_format: 1 }, ["game-0"], all) as ShadowReport;
    expect(exposure).toBeUndefined();
  });

  it("is made from a report over one game, with the forced replay of a game that differs and of no other", async () => {
    expect(() => gameEvidence({ ...({} as ShadowReport), sample: ids, tally: { count_mismatches: 0 } as never }, null)).toThrow("a report over that one game");
    const equal = await reportOf(ledger, 3, 1, "equal");
    expect(() => gameEvidence({ ...equal, sample: [] }, null)).toThrow("a report over that one game");
    expect(() => gameEvidence({ ...equal, tally: { ...equal.tally, count_mismatches: 1 } }, null)).toThrow("a report over that one game");
    expect(() => gameEvidence(equal, "equal")).toThrow("replayed with forced draws");
    expect(() => gameEvidence({ ...equal, differences: [{ battle_id: "g3", kind: "draws", step: 0, seat: null, where: "x" }] }, null)).toThrow("replayed with forced draws");
  });

  it("is refused when a line is not of its closed format", async () => {
    const [header, line] = shadowEvidenceText([...(await evidence()).values()].filter(({ game }) => game === "game-2")).split("\n") as [string, string];
    const [, limited] = shadowEvidenceText([...(await evidence()).values()].filter(({ limited: l }) => l)).split("\n") as [string, string];
    const good = JSON.parse(line) as Record<string, unknown> & { differences: object[]; difference: object; entities: unknown[][] };
    const read = (...lines: unknown[]) => () => readShadowEvidence(lines.map((one) => (typeof one === "string" ? one : JSON.stringify(one))).join("\n"));
    expect(read(header, good)()).toHaveLength(1);
    expect(read(header)()).toEqual([]);
    for (const lines of [[], [line], [{ format: "shadow-evidence/2" }], [{ format: "shadow-evidence/1", more: 1 }]]) expect(read(...lines)).toThrow("starts with its format");
    expect(read(header, "{")).toThrow("not JSON");
    expect(read(header, good, good)).toThrow("twice");
    const [tallied] = good.differences as [object];
    const [entity] = good.entities as [unknown[]];
    const bad: unknown[] = [
      [],
      { ...good, note: "x" },
      { ...good, game: 1 },
      { ...good, limited: "no" },
      { ...good, limited: true },
      { ...good, steps: -1 },
      { ...good, keys: "x" },
      { ...good, keys: ["x"] },
      { ...good, entities: {} },
      { ...good, entities: [entity.slice(1)] },
      { ...good, entities: [[...entity.slice(0, 5), "0"]] },
      { ...good, differences: null },
      { ...good, differences: [] },
      { ...good, differences: [{ ...tallied, position: 0.5 }] },
      { ...good, differences: [{ ...tallied, entities: [1] }] },
      { ...good, difference: null },
      { ...good, difference: { ...good.difference, seat: "p3" } },
      { ...good, difference: { ...good.difference, battle_id: "x" } },
      { ...good, forced: null },
      { ...good, forced: "later" },
      { ...(JSON.parse(limited) as object), differences: [] },
    ];
    for (const one of bad) expect(read(header, one), JSON.stringify(one).slice(0, 200)).toThrow(ShadowEvidenceError);
  });
});
