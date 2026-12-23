import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import type { BattleTrace } from "@areneon/differential/battle";
import type { PokemonSet } from "@areneon/showdown-bridge";
import { traceOf } from "../src/differential-battle.ts";
import { type Combination, combinationName, combinations, megaNeeds, MIN_REACHED, readReached, targetedCoverage, type TargetedPool, targetedPool, targetedSpec } from "../src/differential-targeted.ts";
import { deriveTargetedList, loadTargetedList, numberOnly, TARGETED_LIST_FILE, targetedListHash, targetedListText } from "../src/differential-targeted-list.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { engine } from "./support.ts";

const ROOT = join(import.meta.dirname, "../../..");
const list = loadTargetedList(engine);
const NONE = { mover: false, ally: false, reactor: false };

describe("the list of what a hit can change", () => {
  it("is the one the pinned engine gives, and a list of another engine is refused", () => {
    expect(readFileSync(TARGETED_LIST_FILE, "utf8")).toBe(targetedListText(deriveTargetedList(engine)));
    expect(targetedListHash(list)).toMatch(/^[0-9a-f]{64}$/);
    expect(() => loadTargetedList({ ...engine, commit: "0".repeat(40) })).toThrow("another engine");
    expect(() => deriveTargetedList({ ...engine, commit: "0".repeat(40) })).toThrow("another engine commit");
  });

  it("holds what the known faults needed, and gives a reason for everything it leaves out", () => {
    expect(list.second_hit_abilities).toEqual(["parentalbond"]);
    expect(list.ability_changers).toEqual(expect.arrayContaining(["mummy", "wanderingspirit"]));
    expect(list.field_changers).toEqual(["sandspit", "seedsower"]);
    expect(list.own_code).toEqual(expect.arrayContaining(["terrainpulse", "weatherball"]));
    expect(list.once_per_move_abilities).toEqual(expect.arrayContaining(["infiltrator", "stalwart"]));
    expect(list.barriers).toEqual(expect.arrayContaining(["reflect", "substitute"]));
    // Multiscale only halves a number, but it reads the HP a hit has changed.
    expect(list.reactors.abilities).toContain("multiscale");
    const kept = new Set([...list.reactors.abilities, ...list.reactors.items]);
    expect(list.left_out.filter((x) => kept.has(x.id) || x.reason === "")).toEqual([]);
  });

  it("calls a handler number-only when nothing in it acts, assigns to the battle or reads what a hit changes", () => {
    const self = { chainModify: (n: number) => n, heal: (n: number) => n };
    expect(numberOnly(function (this: typeof self) { return self.chainModify(2); } as never)).toBe(true);
    expect(numberOnly(function () { return self.heal(2); } as never)).toBe(false);
    expect(numberOnly(function (target: { hp: number }) { return target.hp > 3 ? 1 : 2; } as never)).toBe(false);
    expect(numberOnly(function (move: { power: number }) { move.power = 3; } as never)).toBe(false);
    expect(numberOnly(function (a: unknown, b: unknown) { let n = 1; if (a === b) n = 2; return n; } as never)).toBe(true);
  });
});

describe("the targeted battles", () => {
  let pool: TargetedPool;
  beforeAll(() => {
    pool = targetedPool(engine, list, armPoolDetail(engine).pool);
  });

  it("list every combination once, and tell the ones the pool can form from the ones it cannot", () => {
    const names = combinations(list).map(combinationName);
    expect(new Set(names).size).toBe(names.length);
    expect(pool.possible.length).toBeGreaterThan(0);
    expect([...pool.possible.map((p) => combinationName(p.combination)), ...pool.impossible].sort()).toEqual([...names].sort());
    expect(names).toEqual(expect.arrayContaining(["terrainpulse+parentalbond > ability:seedsower", "weatherball+parentalbond+skillswap > ability:sandspit", "dualwingbeat+infiltrator > ability:mummy > reflect", "earthquake > item:rockyhelmet"]));
  });

  it("are a function of the seed and the index, on valid teams of whole pool sets, with the sides changing places", () => {
    const n = pool.possible.length;
    const own = new Set(pool.members.flat().map((m) => JSON.stringify(m.set)));
    const [a, again, later, other] = [targetedSpec(engine, "s", pool, 5, 20), targetedSpec(engine, "s", pool, 5, 20), targetedSpec(engine, "s", pool, 5 + n, 20), targetedSpec(engine, "t", pool, 5, 20)];
    expect([again.spec.seed, again.spec.teams]).toEqual([a.spec.seed, a.spec.teams]);
    expect(other.spec.seed).not.toBe(a.spec.seed);
    expect(later.combination).toBe(a.combination);
    expect([a.seat, later.seat]).toEqual(["p1", "p2"]);
    for (const team of Object.values(a.spec.teams)) {
      expect((team as PokemonSet[]).every((s) => own.has(JSON.stringify(s)))).toBe(true);
      expect(engine.sim.TeamValidator.get(a.spec.format_id).validateTeam(structuredClone(team) as PokemonSet[])).toBeNull();
    }
  });

  it("mostly reach what they are made for", { timeout: 300_000 }, async () => {
    const step = Math.max(1, Math.floor(pool.possible.length / 24));
    const indices = Array.from({ length: 24 }, (_, k) => k * step);
    const battles = [];
    for (const index of indices) {
      const { spec, combination, seat } = targetedSpec(engine, "reach", pool, index, 20);
      battles.push({ index, targeted: readReached(await traceOf(engine, spec), combination, seat, megaNeeds(pool, spec, combination, seat)) });
    }
    expect(battles.filter((b) => b.targeted.reached).length).toBeGreaterThan(indices.length / 2);
  });

  it("give up on a combination whose sets never make a valid team", () => {
    const one = pool.possible[0] as TargetedPool["possible"][number];
    const same = [one.parts.mover[0] as (typeof one.parts.mover)[number]];
    expect(() => targetedSpec(engine, "s", { ...pool, possible: [{ ...one, parts: { ...one.parts, mover: same, ally: same } }] }, 0, 20)).toThrow("no valid team");
  });

  it("are counted per combination, and one reached too rarely is named", () => {
    const n = pool.possible.length;
    const hit = { reached: true, fired: true };
    const battles = [...Array.from({ length: MIN_REACHED }, (_, k) => ({ index: k * n, targeted: hit })), { index: 1, targeted: { reached: true, fired: false } }, { index: 1 + n }];
    const found = targetedCoverage(pool, battles);
    expect(found.rows.slice(0, 2).map((r) => r.slice(1))).toEqual([[MIN_REACHED, MIN_REACHED, MIN_REACHED], [2, 1, 0]]);
    expect([found.combinations, found.covered, found.short.length]).toEqual([n, 1, n - 1]);
    expect(found.short[0]).toEqual({ name: found.rows[1]?.[0], reached: 1 });
  });
});

describe("whether a battle reached its combination", () => {
  const trace = (...lines: string[]): BattleTrace => ({ steps: [{ channels: { p1: ["|switch|p1a: A|A, L50|100/100", "|switch|p1b: B|B, L50|100/100", "|switch|p2a: C|C, L50|100/100", "|switch|p2b: D|D, L50|100/100", ...lines], p2: [] } }] }) as never;
  const multi: Combination = { mover: { move: "dualwingbeat", ability: "infiltrator" }, hits: "one", reactor: { ability: "mummy" }, barrier: "reflect" };
  const up = "|-sidestart|p2: x|move: Reflect";
  const use = ["|move|p1a: A|Dual Wingbeat|p2a: C", "|-damage|p2a: C|80/100", "|-activate|p2a: C|ability: Mummy|p1a: A|[ability] Infiltrator", "|-damage|p2a: C|60/100"];
  it("needs two strikes of the named move on the holder, with the barrier up", () => {
    expect(readReached(trace(up, ...use), multi, "p1", NONE)).toEqual({ reached: true, fired: true });
    expect(readReached(trace(...use), multi, "p1", NONE).reached).toBe(false);
    expect(readReached(trace(up, "|-sideend|p2: x|Reflect", ...use), multi, "p1", NONE).reached).toBe(false);
    expect(readReached(trace(up, ...use.slice(0, 3)), multi, "p1", NONE).reached).toBe(false);
    expect(readReached(trace(up, ...use.slice(0, 3), "|-damage|p2a: C|60/100|[from] item: Life Orb"), multi, "p1", NONE).reached).toBe(false);
    expect(readReached(trace(up, use[0]?.replace("Dual Wingbeat", "Tackle") as string, ...use.slice(1)), multi, "p1", NONE).reached).toBe(false);
    expect(readReached(trace(up, ...use), multi, "p2", NONE).reached).toBe(false);
  });
  it("needs the Mega Evolutions its abilities come from", () => {
    const mega = "|-mega|p1a: A|A|Astone";
    expect(readReached(trace(up, ...use), multi, "p1", { ...NONE, mover: true }).reached).toBe(false);
    expect(readReached(trace(mega, up, ...use), multi, "p1", { ...NONE, mover: true }).reached).toBe(true);
    expect(readReached(trace(mega, up, ...use), multi, "p1", { ...NONE, reactor: true }).reached).toBe(false);
  });
  it("counts a strike the substitute takes, and the one that breaks it", () => {
    const sub: Combination = { mover: { move: "dualwingbeat" }, hits: "one", barrier: "substitute" };
    expect(readReached(trace("|-start|p2a: C|Substitute", "|move|p1a: A|Dual Wingbeat|p2a: C", "|-activate|p2a: C|move: Substitute|[damage]", "|-end|p2a: C|Substitute"), sub, "p1", NONE)).toEqual({ reached: true, fired: false });
  });
  it("needs the ability to have been swapped first, and for a spread move a second one struck", () => {
    const swap: Combination = { mover: { move: "weatherball", ability: "parentalbond", swap: "skillswap" }, hits: "one", reactor: { ability: "sandspit" } };
    const ball = ["|move|p1a: A|Weather Ball|p2a: C", "|-damage|p2a: C|80/100", "|-damage|p2a: C|60/100"];
    expect(readReached(trace(...ball), swap, "p1", NONE).reached).toBe(false);
    expect(readReached(trace("|move|p1a: A|Skill Swap|p1b: B", ...ball), swap, "p1", NONE)).toEqual({ reached: true, fired: false });
    const spread: Combination = { mover: { move: "earthquake" }, hits: "many", reactor: { item: "rockyhelmet" } };
    const quake = ["|move|p1a: A|Earthquake|p2a: C|[spread] p2a,p2b", "|-damage|p2a: C|80/100"];
    expect(readReached(trace(...quake), spread, "p1", NONE).reached).toBe(false);
    expect(readReached(trace(...quake, "|-damage|p2b: D|80/100"), spread, "p1", NONE).reached).toBe(true);
  });
});

// The players of these battles know both teams and what the battle is for. They exist to compare two engines, so no code that trains,
// evaluates or serves a policy may reach them.
const NAMES = /\b(targetedSpec|targetedPool|targetedActor)\b|["'][^"']*\/differential-targeted(\.ts)?["']/;
const ALLOWED = new Set(["packages/team-dataset/src/differential-targeted.ts", "packages/team-dataset/src/native-campaign-cli.ts", "packages/team-dataset/src/native-campaign.ts"]);
const SKIP = new Set(["node_modules", "dist", "vendor", "fixtures", "test", "tests", "coverage", "private-data", "docs", "__pycache__", "target"]);

const scan = (file: string, text: string): string[] => (NAMES.test(text) && !ALLOWED.has(file) ? [file] : []);

function sources(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    if (SKIP.has(name) || name.startsWith(".")) continue;
    const path = join(dir, name);
    if (statSync(path).isDirectory()) sources(path, out);
    else if (/\.(ts|cjs|js|mjs|py|rs)$/.test(name)) out.push(path);
  }
  return out;
}

describe("the actor that knows both teams", () => {
  it("is named by the campaign's own files only", () => {
    const files = ["packages", "ml", "scripts", "services", "crates"].flatMap((d) => (statSync(join(ROOT, d), { throwIfNoEntry: false })?.isDirectory() === true ? sources(join(ROOT, d)) : []));
    expect(files.length).toBeGreaterThan(100);
    expect(files.flatMap((f) => scan(relative(ROOT, f), readFileSync(f, "utf8")))).toEqual([]);
  });
  it("the campaign's record names its types only, and a use anywhere else is found", () => {
    expect(readFileSync(join(ROOT, "packages/team-dataset/src/native-campaign.ts"), "utf8")).toContain('import type { Reached } from "./differential-targeted.ts"');
    expect(scan("packages/showdown-bridge/src/generation-session.ts", "targetedSpec(e, s, p, 1, 2);")).toHaveLength(1);
    expect(scan("packages/team-dataset/src/loop-pool.ts", 'import { x } from "./differential-targeted.ts";')).toHaveLength(1);
    expect(scan("packages/team-dataset/src/loop-pool.ts", 'import { x } from "./differential-battle.ts";')).toEqual([]);
  });
});
