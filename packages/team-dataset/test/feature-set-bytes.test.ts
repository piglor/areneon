// A change of the mechanics queries leaves the older feature sets and the scripted opponent as they were: what `probe-damage/1`, `/2`, `/3`,
// `probe-damage-belief/1`, `probe-outcome/1` and `damage-aware` ask, are answered and build or choose in committed battles is, byte for byte,
// what was recorded before the change. For the active regulation, and for Regulation M-C on the frozen engine its runs were played on.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT, sampleFormat } from "@areneon/showdown-bridge";
import type { ParsedMechanicsQuery } from "../../showdown-bridge/src/mechanics-query.ts";
import { type BytesRecord, gameRecord, opponentIdentity, PLAYED, regulationOf, setHash, type SetRecord, setRecord, VERSIONS } from "../scripts/feature-set-bytes.ts";

const json = (path: string): unknown => JSON.parse(readFileSync(new URL(`../../../${path}`, import.meta.url), "utf8"));
const withSteps = (asked: ParsedMechanicsQuery): ParsedMechanicsQuery => (asked.query.kind === "damage" ? ({ ...asked, query: { ...asked.query, hit_steps: true } } as typeof asked) : asked);

describe.each([ACTIVE_FORMAT, sampleFormat()])("the bytes of what asks no hit steps, %s", { timeout: 300_000 }, (format) => {
  const committed = json(`fixtures/mechanics/${format}/feature-set-bytes.json`) as BytesRecord;
  const of = regulationOf(format);
  const recordOf = (file: string, seat: string, set: string): SetRecord => committed.records.find((r) => r.file === file && r.seat === seat && r.feature_set === set) as SetRecord;

  it("records every battle, seat and set, each set with screen-ending moves into a side behind a screen", () => {
    expect(committed.engine_commit).toBe(of.engine.commit);
    expect(committed.records.map((r) => [r.file, r.seat, r.feature_set])).toEqual(of.files.flatMap((file) => ["p1", "p2"].flatMap((seat) => of.built.map((set) => [file, seat, set]))));
    for (const set of of.built) expect(committed.records.some((r) => r.feature_set === set && r.breakers_into_screens > 0)).toBe(true);
  });

  it("the feature set hashes and the scripted opponent's identities are the recorded ones", () => {
    expect(Object.fromEntries(of.sets.map((set) => [set, setHash(of, set)]))).toEqual(committed.feature_set_hashes);
    expect(Object.fromEntries(VERSIONS.map((version) => [version, opponentIdentity(of, version)]))).toEqual(committed.opponent_identities);
  });

  it.each(of.files.flatMap((file) => (["p1", "p2"] as const).map((seat) => ({ file, seat }))))("the sets build the recorded features: $file $seat", ({ file, seat }) => {
    for (const set of of.built) expect(setRecord(of, file, seat, set)).toEqual(recordOf(file, seat, set));
  });

  it.each(of.files)("the scripted opponent plays the recorded games: %s", async (file) => {
    for (const version of PLAYED) expect(await gameRecord(of, file, version)).toEqual(committed.opponent_games.find((game) => game.file === file && game.version === version));
  });

  it("are other bytes when the damage queries of probe-damage/1 or of the scripted opponent ask the hit steps", async () => {
    const [file] = of.files as [string];
    const changed = setRecord(of, file, "p1", "probe-damage/1", withSteps);
    const recorded = recordOf(file, "p1", "probe-damage/1");
    expect(changed.queries).toBe(recorded.queries);
    expect(changed.queries_sha256).not.toBe(recorded.queries_sha256);
    const games = await Promise.all(of.files.map((one) => gameRecord(of, one, "v3", withSteps)));
    for (const game of games) expect(game.queries_sha256).not.toBe(committed.opponent_games.find((one) => one.file === game.file && one.version === "v3")?.queries_sha256);
    // The answers move too where a screen ends.
    const sets = of.files.flatMap((one) => (["p1", "p2"] as const).map((seat) => [setRecord(of, one, seat, "probe-damage/1", withSteps), recordOf(one, seat, "probe-damage/1")] as const));
    expect(sets.filter(([now, before]) => now.breakers_into_screens > 0 && now.answers_sha256 !== before.answers_sha256).length).toBeGreaterThan(0);
  });
});

describe("Regulation M-C's committed self-report", () => {
  it("names the hash probe-damage/2 has now", () => {
    const report = json(`fixtures/showdown/${sampleFormat()}/differential/self-report.json`) as { inputs: { feature_set_hashes: Record<string, string>; showdown_commit: string } };
    const of = regulationOf(sampleFormat());
    expect(of.engine.commit).toBe(report.inputs.showdown_commit);
    expect(setHash(of, "probe-damage/2")).toBe(report.inputs.feature_set_hashes["probe-damage/2"]);
  });
});
