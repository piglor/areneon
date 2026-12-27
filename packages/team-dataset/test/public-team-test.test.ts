// A frozen pair on public teams: generated fixture teams stand in for published ones, two in-process rules for the networks.
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { activeFormatSample, actorRule, engineDataPath, importPaste, type PokemonSet, type PolicyClient, PrivateTestRefusal } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it, vi } from "vitest";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { playPublicTest, publicTestFailure, type PublicTestMatch, type PublicTestRequest } from "../src/public-team-test.ts";
import { pointsOf, readPublicTeams } from "../src/public-teams.ts";
import { buildPublicTeams, readIntake, writePublicTeams } from "../src/public-teams-build.ts";
import { engine, FORMAT } from "./support.ts";

vi.setConfig({ testTimeout: 120_000 });
const TODAY = "2026-12-27";
const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const root = mkdtempSync(join(tmpdir(), "public-test-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const pastes = readFileSync(join(DATASETS_DIR(FORMAT), "fixtures-v1/teams-dev.jsonl"), "utf8").trim().split("\n").map((l) => (JSON.parse(l) as { paste: string }).paste);
const teams = pastes.map((paste) => importPaste(engine, paste)).filter((team) => team.every((set) => pointsOf(set) >= 60)).slice(0, 8);
const raw = (team: PokemonSet[], points = true) =>
  team.map((set) => ({ species: set.species, item: set.item === "" ? null : set.item, ability: set.ability, nature: set.nature, gender: set.gender === "" ? null : set.gender, moves: [...set.moves], stat_points: points ? { ...set.evs } : null }));
const [first, second] = teams as [PokemonSet[], PokemonSet[]];
/** The first team with its last Pokemon changed and no Stat Points on the rest: they are completed from the first team. */
const completed = second.concat(teams[2] as PokemonSet[]).filter((set) => !first.some((one) => one.species === set.species || one.item === set.item)).slice(0, 2).map((last) => [...raw(first.slice(0, 5), false), ...raw([last])]);
const built = buildPublicTeams({
  engine,
  intake: readIntake(
    {
      format: "public-teams-intake/1", data_class: "private", format_id: FORMAT, split: { shared_species: 5, holdout_ppm: 300_000, seed: "sample/split" }, completion: { seed: "sample/spreads", min_points: 60, usage_table_hash: null },
      sources: [{ source_id: "sample", url: "https://example.invalid/teams", retrieved_on: TODAY, delete_after: "2027-12-26", content_sha256: "a".repeat(64), terms: null, grant_ref: "a decision" }],
      teams: [...teams.map((team) => raw(team)), ...completed].map((sets, i) => ({ source_id: "sample", item_id: `t${i}`, result: null, sets })),
    },
    TODAY,
  ),
});
writePublicTeams(root, built);
const snapshot = readPublicTeams({ engine, format_id: FORMAT, root, snapshot_hash: built.snapshot_hash, today: TODAY });

const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { generation: object };
const config = (change: object = {}, dir = mkdtempSync(join(root, "run-"))): string => {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, "run-config.json"), JSON.stringify({ ...tiny, generation: { ...tiny.generation, max_turns: 100, excluded_abilities: [], ...change } }));
  return dir;
};
/** "rule" plays; "quits" gives no legal answer to its first question and loses at once, so a whole plan costs no battles. */
type Rule = "rule" | "quits";
const policyId = (rule: Rule, mode: "sample" | "argmax"): string => `policy:${(rule === "rule" ? "a" : "b").repeat(63)}${mode === "sample" ? 0 : 1}`;
const frozen = (rule: Rule, dir: string) => ({ run_dir: dir, checkpoints: { preview: (rule === "rule" ? "1" : "2").repeat(64), battle: "3".repeat(64) }, encoder_version: rule, policy_ids: { sample: policyId(rule, "sample"), argmax: policyId(rule, "argmax") } });
/** Every question of a play, in order. */
let asked: string[] = [];
const client = (rule: string): PolicyClient & { start: () => Promise<void>; close: () => Promise<void> } => ({
  start: () => Promise.resolve(),
  close: () => Promise.resolve(),
  ask(_battle, query) {
    asked.push(JSON.stringify(query));
    const open = query.candidates.filter((c) => !c.pending).map((c) => c.choice);
    const pending = query.candidates.filter((c) => c.pending).map((c) => c.choice);
    const choice = rule === "rule" ? actorRule({ choices: open, pending }) : "quits";
    return Promise.resolve({ schema_version: 1 as const, identity: query.identity, choice, source_policy_id: query.policy_id, elapsed_ms: 0, deadline_outcome: "in_budget" as const });
  },
});
const request = (change: Partial<PublicTestRequest> = {}, dir = config()): PublicTestRequest => ({
  config: join(dir, "run-config.json"), engine_data: engineDataPath(FORMAT), worker_python: "not-started", snapshots_root: root, snapshot_hash: built.snapshot_hash, side: "all", max_pairs: null, generation: 1,
  manifest_sha256: "4".repeat(64), pair: frozen("rule", dir), opponent: null, ...change,
});
const play = (asked: PublicTestRequest) => playPublicTest(asked, {}, { engine, today: TODAY, clientFor: ({ encoderVersion }) => client(encoderVersion) });
const only = (matches: PublicTestMatch[], id: string): PublicTestMatch[] => matches.filter((match) => match.match_id === id);

describe("the test on public teams", () => {
  it("plays published and completed teams apart, both networks on the same teams, and mirrors when they change places", async () => {
    const dir = config();
    const quits = request({ pair: frozen("quits", dir), opponent: frozen("rule", dir) });
    asked = [];
    const one = await play(quits);
    const questions = [...asked];
    // Real battles, up to 15 turns, on the first pair of each part.
    const short = config({ max_turns: 15 });
    const other = await play(request({ opponent: frozen("quits", short), max_pairs: 1 }, short));
    expect(one.teams).toEqual({ published: 8, completed: 2, excluded_ability: 0 });
    expect(new Set(one.matches.map((match) => `${match.match_id} ${match.spreads}`)).size).toBe(12);
    const groups = new Set(snapshot.teams.map((team) => team.group));
    for (const match of one.matches) {
      expect(match.pairs).toHaveLength(match.spreads === "published" ? 4 : 1);
      expect(match.wins + match.ties + match.losses).toBe(2 * match.pairs.length);
      expect(2 * match.wins + match.ties).toBe(match.pairs.reduce((sum, [, , halves]) => sum + halves, 0));
      for (const [a, b] of match.pairs) expect(groups.has(a) && groups.has(b)).toBe(true);
    }
    for (const mode of ["sample", "argmax"] as const) {
      const [mine, theirs] = [only(one.matches, `pair-${mode}`), only(other.matches, `pair-${mode}`)];
      expect(theirs.map((match) => match.pairs)).toEqual(mine.map((match) => match.pairs.slice(0, 1).map(([a, b, halves]) => [a, b, 4 - halves])));
      expect(mine.map((match) => match.forfeits)).toEqual([8, 2]);
      expect(mine[0]?.opponent_policy_id).toBe(policyId("rule", mode));
    }
    expect(only(other.matches, "random-legal-argmax").map((match) => match.forfeits)).toEqual([0, 0]);
    // The same request plays the same games: every question is the same.
    asked = [];
    expect(await play(quits)).toEqual(one);
    expect(questions.length).toBeGreaterThan(0);
    expect(asked).toEqual(questions);
    const said = JSON.stringify([one, other]);
    for (const { row, sets } of snapshot.teams) for (const word of [row.item_id, ...sets.flatMap((set) => [set.species, set.ability, ...set.moves])]) expect(said).not.toContain(`"${word}"`);
    for (const set of teams.flat()) expect(said).not.toContain(set.species);
  });

  it("plays the held-out teams alone when asked, no more pairs than asked, and leaves out excluded abilities", async () => {
    const held = snapshot.teams.filter((team) => team.row.holdout);
    const result = await play(request({ pair: frozen("quits", config()), side: "holdout", max_pairs: 1 }));
    expect(held.length).toBeGreaterThan(1);
    expect(result.teams.published + result.teams.completed).toBe(held.length);
    const groups = new Set(held.map((team) => team.group));
    for (const match of result.matches) {
      expect(match.pairs).toHaveLength(1);
      for (const [a, b] of match.pairs) expect(groups.has(a) && groups.has(b)).toBe(true);
    }
    const ability = (snapshot.teams[0]?.sets[0] as PokemonSet).ability;
    const without = snapshot.teams.filter((team) => !team.sets.some((set) => set.ability === ability)).length;
    expect((await play(request({ pair: frozen("quits", root), max_pairs: 1 }, config({ excluded_abilities: [ability] })))).teams.excluded_ability).toBe(snapshot.teams.length - without);
  });

  it("refuses too few teams and shows only fixed words", async () => {
    const abilities = [...new Set(snapshot.teams.flatMap((team) => team.sets.map((set) => set.ability)))].sort();
    await expect(play(request({}, config({ excluded_abilities: abilities })))).rejects.toThrow(PrivateTestRefusal);
    const expired = await playPublicTest(request(), {}, { engine, today: "2028-01-01" }).catch(publicTestFailure);
    expect(expired).toMatch(/^public-teams: /);
    // As the script asks: today by the clock and the engine that is installed.
    vi.stubEnv("SHOWDOWN_DIR", "");
    try {
      expect(await playPublicTest(request({ snapshot_hash: "0".repeat(64) }), {}).catch(publicTestFailure)).toMatch(/^public-teams: a file of the snapshot/);
    } finally {
      vi.unstubAllEnvs();
    }
    expect(publicTestFailure(new Error("Pikachu"))).toBe("public-test: failed");
    const done = spawnSync(process.execPath, [join(ROOT, "packages/team-dataset/scripts/public-team-test.ts")], { input: "{}", encoding: "utf8" });
    expect([done.status, done.stdout, done.stderr]).toEqual([1, "", "public-test: failed\n"]);
  });
});
