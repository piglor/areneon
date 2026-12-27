import { mkdtempSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";
import { beforeAll, describe, expect, it } from "vitest";
import type { BattleTrace } from "@areneon/differential/battle";
import type { PokemonSet } from "@areneon/showdown-bridge";
import { traceOf } from "../src/differential-battle.ts";
import { assertTargetedEnough, type Combination, combinationName, combinations, loadTargetedReasons, type MegaNeeds, MIN_REACHED, moveOf, nextTry, reachedOf, readReached, type Tried, targetedCoverage, type TargetedPool, targetedPool, targetedSpec, triesOf } from "../src/differential-targeted.ts";
import { deriveTargetedList, loadTargetedList, sameAtEveryHit, TARGETED_LIST_FILE, targetedListHash, targetedListText } from "../src/differential-targeted-list.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { engine } from "./support.ts";

const ROOT = join(import.meta.dirname, "../../..");
const list = loadTargetedList(engine);
const NONE: MegaNeeds = { mover: false, ally: false, reactor: false, beside: false };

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

  it("keeps what answers a new terrain or weather, or a berry eaten between two hits", () => {
    expect(list.field_reactors.abilities).toEqual(expect.arrayContaining(["forecast", "grasspelt", "mimicry"]));
    expect(list.field_reactors.items).toEqual(["electricseed", "grassyseed", "mistyseed", "psychicseed"]);
    expect(list.eat_abilities).toContain("cheekpouch");
    expect(list.reactors.abilities).toEqual(expect.arrayContaining([...list.field_reactors.abilities, ...list.eat_abilities]));
    expect(list.begin_end_abilities).toEqual(expect.arrayContaining(["drizzle", "intimidate"]));
  });

  it("leaves out the moves that can show nothing: no second hit from the ability, or its user gone behind its own barrier", () => {
    const moves = new Map(list.left_out.filter((x) => x.kind === "move").map((x) => [x.id, x.reason]));
    expect(moves.get("shedtail")).toContain("takes its user off the field");
    // What the ability's handler stopped at: a move that charges, or one that strikes two.
    for (const id of ["solarbeam", "solarblade"]) expect(moves.get(id)).toMatch(/: parentalbond \(flags\.charge\)$/);
    for (const id of ["blizzard", "dragonenergy", "eruption", "mistyexplosion", "waterspout"]) expect(moves.get(id)).toMatch(/: parentalbond \(spreadHit\)$/);
    expect(list.own_code.filter((m) => !list.own_code_twice.includes(m) && !moves.has(m))).toEqual([]);
    expect(list.own_code_twice).toEqual(expect.arrayContaining(["terrainpulse", "weatherball"]));
    expect(list.barriers).not.toContain("shedtail");
  });

  it("asks an ability's handlers about a copy of the move: what they write never reaches the engine's own", () => {
    const dex = (engine.sim as unknown as { Dex: { mod(n: string): Parameters<typeof moveOf>[0] & { moves: { get(id: string): Parameters<typeof moveOf>[1] } } } }).Dex.mod("champions");
    const arrows = dex.moves.get("thousandarrows");
    const before = JSON.stringify(arrows.ignoreImmunity);
    expect(moveOf(dex, arrows, "scrappy").ignoreImmunity).toMatchObject({ Ground: true, Fighting: true, Normal: true });
    expect(JSON.stringify(arrows.ignoreImmunity)).toBe(before);
  });

  it("says no handler only of an entity that has none, and names the ones of the others", () => {
    const dex = (engine.sim as unknown as { Dex: { mod(n: string): Record<"abilities" | "items", { get(id: string): Record<string, unknown> }> } }).Dex.mod("champions");
    for (const { id, kind, reason } of list.left_out.filter((x) => x.kind !== "move")) {
      const entity = dex[kind === "ability" ? "abilities" : "items"].get(id);
      const own = Object.keys(entity).filter((k) => k.startsWith("on") && typeof entity[k] === "function");
      expect(reason === "no handler at all", id).toBe(own.length === 0);
      if (reason.startsWith("no handler that")) for (const k of own) expect(reason, id).toContain(k);
    }
    expect(list.left_out.find((x) => x.id === "venusaurite")?.reason).toBe("gives the same answer at every hit (onTakeItem)");
    expect(list.left_out.find((x) => x.id === "damp")?.reason).toBe("gives the same answer at every hit (onAnyDamage)");
  });

  it("refuses a handler of an event nobody has sorted yet", () => {
    const sim = engine.sim as unknown as { Dex: { mod(n: string): { abilities: { get(id: string): Record<string, unknown> } } } };
    const real = sim.Dex.mod("champions");
    const changed = Object.create(real) as typeof real;
    Object.defineProperty(changed, "abilities", { value: { get: (id: string) => (id === "levitate" ? { ...real.abilities.get(id), onSomethingNew: () => undefined } : real.abilities.get(id)) } });
    const Dex = Object.create(sim.Dex) as typeof sim.Dex;
    Object.defineProperty(Dex, "mod", { value: () => changed });
    expect(() => deriveTargetedList({ ...engine, sim: { ...engine.sim, Dex } as never })).toThrow("levitate has a handler of an event that is not sorted yet: onSomethingNew");
  });

  it("calls a handler the same at every hit when nothing in it acts, assigns to the battle or reads what a hit changes", () => {
    const self = { chainModify: (n: number) => n, heal: (n: number) => n };
    expect(sameAtEveryHit(function (this: typeof self) { return self.chainModify(2); } as never)).toBe(true);
    expect(sameAtEveryHit(function () { return self.heal(2); } as never)).toBe(false);
    expect(sameAtEveryHit(function (target: { hp: number }) { return target.hp > 3 ? 1 : 2; } as never)).toBe(false);
    expect(sameAtEveryHit(function (move: { power: number }) { move.power = 3; } as never)).toBe(false);
    expect(sameAtEveryHit(function (a: unknown, b: unknown) { let n = 1; if (a === b) n = 2; return n; } as never)).toBe(true);
  });
});

type Drawn = Extract<TargetedPool["possible"][number], { parts: unknown }>;

describe("the targeted battles", () => {
  let pool: TargetedPool;
  /** The combinations made of the pool's own sets. */
  let drawn: Drawn[];
  // One pool serves every test below, so the set-up cannot be split. It takes twice as long with coverage on, and longer on a busy runner.
  beforeAll(() => {
    pool = targetedPool(engine, list, armPoolDetail(engine).pool);
    drawn = pool.possible.filter((p): p is Drawn => "parts" in p);
  }, 600_000);

  it("list every combination once, and tell the ones the pool can form from the ones it cannot", () => {
    const names = combinations(list).map(combinationName);
    expect(new Set(names).size).toBe(names.length);
    expect(pool.possible.length).toBeGreaterThan(0);
    expect([...pool.possible.map((p) => combinationName(p.combination)), ...pool.impossible, ...pool.not_shown].sort()).toEqual([...names, ...Object.keys(list.equal_handlers.apart)].sort());
    expect(names).toEqual(expect.arrayContaining(["terrainpulse+parentalbond > ability:seedsower", "weatherball+parentalbond+skillswap > ability:sandspit", "dualwingbeat+infiltrator > ability:mummy > reflect", "earthquake > item:rockyhelmet", "dualwingbeat > ability:seedsower > held item:grassyseed", "parentalbond > ability:seedsower > beside ability:mimicry", "tripleaxel+drizzle > ability:wanderingspirit"]));
  });

  it("know from the engine's handlers which users can strike which targets, and draw only those", () => {
    const dex = (engine.sim as unknown as { Dex: { moves: { get(id: string): { type: string } } } }).Dex;
    const passes = new Set(["aerilate", "dragonize", "galvanize", "liquidvoice", "mindseye", "moldbreaker", "normalize", "pixilate", "refrigerate", "scrappy", "teravolt", "turboblaze"]);
    const immune = drawn.filter((p) => p.immune !== undefined);
    expect(immune.length).toBeGreaterThan(0);
    expect(triesOf(pool).filter((n) => n === MIN_REACHED)).toHaveLength(immune.length);
    const typed = (p: Drawn): boolean => p.parts.reactor.some((m) => pool.dex.getImmunity(dex.moves.get(p.combination.mover.move as string).type, { types: m.types }));
    const absorbs = (ability: string, type: string): boolean => ({ Water: ["dryskin", "stormdrain", "waterabsorb"], Electric: ["lightningrod", "motordrive", "voltabsorb"], Fire: ["flashfire"], Ground: ["eartheater"], Grass: ["sapsipper"] })[type]?.includes(ability) === true;
    const warded = (p: Drawn): boolean => p.parts.reactor.every((m) => absorbs(m.ability, dex.moves.get(p.combination.mover.move as string).type));
    // Immune: by type, or by the holder's ability.
    expect(immune.some((p) => !typed(p))).toBe(true);
    expect(immune.some((p) => typed(p) && warded(p))).toBe(true);
    // A pair that type or ability would keep apart is drawn only with a user whose own ability passes that.
    const passing = drawn.filter((p) => p.immune === undefined && p.combination.mover.move !== undefined && (!typed(p) || warded(p)));
    expect(passing.length).toBeGreaterThan(0);
    for (const { combination, parts } of passing) for (const m of parts.mover) expect(passes.has(combination.mover.ability ?? m.ability), `${combinationName(combination)}: ${m.ability}`).toBe(true);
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
      battles.push({ index, targeted: reachedOf(engine, pool, spec, await traceOf(engine, spec), combination, seat) });
    }
    expect(battles.filter((b) => b.targeted.reached).length).toBeGreaterThan(indices.length / 2);
  });

  it("give up on a combination whose sets never make a valid team", () => {
    const one = drawn[0] as Drawn;
    const same = [one.parts.mover[0] as (typeof one.parts.mover)[number]];
    expect(() => targetedSpec(engine, "s", { ...pool, possible: [{ ...one, parts: { ...one.parts, mover: same, ally: same } }] }, 0, 20)).toThrow("no valid team");
  });

  it("are played until a combination is reached often enough, or its battles run out", () => {
    const [n, every, yes, no] = [10, Array.from({ length: 10 }, () => Infinity), { reached: true, fired: false }, { reached: false, fired: false }];
    const played = (...of: (typeof yes | undefined)[]): Tried[] => of.map((targeted, k) => ({ index: 3 + k * n, ...(targeted === undefined ? {} : { targeted }) }));
    expect(nextTry(every, 3, [], 1000)).toBe(3);
    expect(nextTry(every, 3, played(yes, no, yes, yes, undefined, yes), 1000)).toBe(63);
    expect(nextTry(every, 3, played(yes, no, yes, yes, undefined, yes, yes), 1000)).toBeUndefined();
    expect(nextTry(every, 3, played(no, no), 23)).toBeUndefined();
    // Where every target is immune no draw helps, so it gets no more battles than the others need.
    expect(nextTry(every.map(() => MIN_REACHED), 3, played(no, no, no, no), 1000)).toBe(43);
    expect(nextTry(every.map(() => MIN_REACHED), 3, played(no, no, no, no, no), 1000)).toBeUndefined();
  });

  it("are counted per combination, and one reached too rarely is named", () => {
    const n = pool.possible.length;
    const hit = { reached: true, fired: true };
    const two: TargetedPool = { ...pool, possible: pool.possible.slice(0, 2) };
    const [first, second] = two.possible.map((p) => combinationName(p.combination)) as [string, string];
    const often = Array.from({ length: MIN_REACHED }, (_, k) => ({ index: 2 * k, targeted: hit }));
    const rarely: Tried[] = [{ index: 1, targeted: { reached: true, fired: false } }, ...[3, 5, 7, 9].map((index) => ({ index }))];
    const found = targetedCoverage(two, [...rarely, ...often], 10);
    expect(found.rows).toEqual([[first, 5, 5, 5], [second, 5, 1, 0]]);
    expect([found.combinations, found.covered, found.short]).toEqual([2, 1, [{ name: second, reached: 1 }]]);
    expect(n).toBeGreaterThan(2);
    // A ledger refuses too few battles whatever they reached. A combination reached too rarely is listed with its count and does not stop it.
    expect(() => assertTargetedEnough(found, 9)).toThrow("at least 10 are needed");
    expect(() => assertTargetedEnough(found, 10)).not.toThrow();
    expect(targetedCoverage(two, [...rarely, ...often], 10, { [second]: "seen: it faints" }).short).toEqual([{ name: second, reached: 1, reason: "seen: it faints" }]);
    const immune = { ...two, possible: two.possible.map((p) => ({ ...p, immune: "every set that can be hit is immune to Ground" })) };
    expect(targetedCoverage(immune, [...rarely, ...often], 10).short).toEqual([{ name: second, reached: 1, reason: "every set that can be hit is immune to Ground" }]);
    // The battles of a shard file that is not there, one left out, one played twice and one too many.
    expect(() => targetedCoverage(two, often, 10)).toThrow("1 of 2 combinations are not played to their end (first: battle 1)");
    expect(() => targetedCoverage(two, [...rarely.slice(1), ...often], 10)).toThrow("battle 3 is not the next one");
    expect(() => targetedCoverage(two, [...rarely, ...often, { index: 4 }], 10)).toThrow("battle 4 is not the next one");
    expect(() => targetedCoverage(two, [...rarely, ...often, { index: 10, targeted: hit }], 12)).toThrow("battle 10 is not the next one");
    // Nothing between two hits can show a barrier alone, so its row says so and not that it never happened.
    const barrier = pool.possible.filter((p) => p.combination.reactor === undefined).slice(0, 1);
    expect(targetedCoverage({ ...pool, possible: barrier }, [{ index: 0 }], 1).rows[0]?.[3]).toBeNull();
  });

  it("take reviewed reasons only for combinations of the list, each with a text", () => {
    expect(loadTargetedReasons(list).sha256).toMatch(/^[0-9a-f]{64}$/);
    const file = join(mkdtempSync(join(tmpdir(), "reasons-")), "r.json");
    const read = (reasons: Record<string, string>) => {
      writeFileSync(file, JSON.stringify({ schema_version: 1, reasons }));
      return loadTargetedReasons(list, file).reasons;
    };
    expect(read({ "earthquake > item:rockyhelmet": "x" })).toEqual({ "earthquake > item:rockyhelmet": "x" });
    expect(() => read({ "earthquake > item:nothing": "x" })).toThrow("does not have");
    expect(() => read({ "earthquake > item:rockyhelmet": " " })).toThrow("give no reason");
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
  it("counts the reactor's own line and no Pokemon's name", () => {
    const [move, ...rest] = use as [string, string, string, string];
    const between = (line: string): boolean => readReached(trace(up, move, rest[0], line, rest[2]), multi, "p1", NONE).fired;
    expect(between("|-start|p2a: C|typechange|Grass|[from] ability: Mummy")).toBe(true);
    expect(between("|-ability|p2a: C|Mummy")).toBe(true);
    expect(between("|-heal|p2a: Mummy|70/100|[from] item: Leftovers")).toBe(false);
    expect(between("|-status|p1a: A|par|[from] ability: Static|[of] p2a: Mummy")).toBe(false);
    expect(between("|-activate|p2a: C|ability: Mummy Two")).toBe(false);
  });
  it("shows what answers a new terrain: the holder's item, or its ally when the two hits fall on both", () => {
    const at = (more: Partial<Combination>): Combination => ({ mover: { move: "dragondarts" }, hits: "one", reactor: { ability: "seedsower" }, ...more });
    const darts = (line: string, second: string): BattleTrace => trace("|move|p1a: A|Dragon Darts|p2a: C", "|-damage|p2a: C|80/100", "|-fieldstart|move: Grassy Terrain|[from] ability: Seed Sower|[of] p2a: C", line, `|-damage|${second}|80/100`);
    const [seed, mimicry] = ["|-enditem|p2a: C|Grassy Seed", "|-start|p2b: D|typechange|Grass|[from] ability: Mimicry"];
    expect(readReached(darts(seed, "p2a: C"), at({ held: "grassyseed" }), "p1", NONE)).toEqual({ reached: true, fired: true });
    expect(readReached(darts(mimicry, "p2b: D"), at({ beside: { ability: "mimicry" } }), "p1", NONE)).toEqual({ reached: true, fired: true });
    expect(readReached(darts(mimicry, "p2b: D"), at({ beside: { ability: "mimicry" } }), "p1", { ...NONE, beside: true }).reached).toBe(false);
    expect(readReached(darts(seed, "p2b: D"), at({ held: "grassyseed" }), "p1", NONE).reached).toBe(false);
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
const NAMES = /\b(targetedSpec|targetedPool|targetedActor|sourceActor|sourceSet|equalActor|equalLeads|fallenActor|fallenPlan)\b|["'][^"']*\/differential-(targeted|changed-source|equal-pairs|fallen)(\.ts)?["']/;
const ALLOWED = new Set(["packages/team-dataset/src/differential-changed-source.ts", "packages/team-dataset/src/differential-equal-pairs.ts", "packages/team-dataset/src/differential-fallen.ts", "packages/team-dataset/src/differential-targeted-list.ts", "packages/team-dataset/src/differential-targeted.ts", "packages/team-dataset/src/native-campaign-cli.ts", "packages/team-dataset/src/native-campaign.ts"]);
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
    expect(scan("packages/team-dataset/src/loop-pool.ts", 'import { x } from "./differential-fallen.ts";')).toHaveLength(1);
    expect(scan("packages/team-dataset/src/loop-pool.ts", 'import { x } from "./differential-battle.ts";')).toEqual([]);
  });
});
