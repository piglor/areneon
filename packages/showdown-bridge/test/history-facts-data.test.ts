import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";
import { DEFAULT_SHOWDOWN_DIR } from "../src/engine.ts";
import {
  compareCode,
  directEndItems,
  eatenBerries,
  eatTags,
  exportHistoryFactsData,
  externalActionSources,
  gemTags,
  fieldActivations,
  fieldStartRemovals,
  goldenHistoryFactsData,
  hitLoopMoves,
  HISTORY_FACTS_DIR,
  HistoryFactsDataError,
  historyFactsDataHash,
  historyFactsFile,
  itemUseSources,
  lastItemClearers,
  nullCantReasons,
  protectBreakers,
  protocolStarts,
  volatileOverwrites,
  readHistoryFactsData,
  slotConditions,
  stallCounter,
  stealEatTags,
} from "../src/history-facts-data.ts";
import { type FactsTable } from "../src/world-facts-data.ts";

// ADR-022 erratum E-22.5.2, slice H1: the engine data the history facts take, read from the pinned source (no rule in
// code), and the exported file the Python reducer loads.

const engine = loadEngine();
const table = JSON.parse(readFileSync(join(GOLDEN_DIR, "engine-data.json"), "utf8")) as FactsTable;
const path = join(HISTORY_FACTS_DIR, historyFactsFile(GOLDEN_FORMAT));
const data = goldenHistoryFactsData();

describe("the history facts' data of the pinned engine", () => {
  it("reads the rules the facts need from the engine's own source", () => {
    expect(data.stall_counter).toEqual({ start: 3, factor: 3, max: 729 });
    // the M-D format has no Dancer, so the one source of an action outside the player's own choice is gone
    expect(data.action_sources).toEqual(["move: Round"]);
    expect(data.external_action_sources).toEqual([]);
    expect(data.item_use_sources).toEqual(["move: Fling"]);
    expect(data.eat_tags).toEqual(["eat", "weaken"]);
    expect(data.steal_eat_tags).toEqual(["stealeat"]);
    expect(data.gem_tags).toEqual(["gem"]);
    expect(data.direct_end_items).toEqual(["airballoon"]);
    expect(data.last_item_restorers).toEqual(["ability: Harvest", "move: Recycle"]);
    expect(data.last_item_takers).toEqual(["ability: Pickup"]);
    expect(data.null_cant_reasons).toEqual(["recharge"]);
    expect(data.protect_breaker_moves).toEqual(expect.arrayContaining(["feint"]));
    expect(data.eaten_berries).toEqual(expect.arrayContaining(["oranberry", "sitrusberry"]));
    expect(data.slot_conditions).toEqual([
      { id: "futuremove", moves: ["futuresight"], residual_turns: 3 },
      { id: "wish", moves: ["wish"], residual_turns: 2 },
    ]);
    expect(data.stall_moves).toEqual(expect.arrayContaining(["protect", "detect", "endure"]));
    expect(data.volatile_not_copied).toEqual(expect.arrayContaining(["torment"]));
    expect(data.shed_tail_copies).toEqual(["substitute"]);
  });

  it("the exported file the Python reducer loads equals a fresh export byte for byte", () => {
    const fresh = exportHistoryFactsData(engine.commit, GOLDEN_FORMAT, data);
    expect(`${JSON.stringify(fresh, null, 2)}\n`).toBe(readFileSync(path, "utf8"));
    const { history_facts_data_hash: hash, ...body } = fresh;
    expect(historyFactsDataHash(body)).toBe(hash);
  });
});

describe("a source that no longer has the shape the reader expects is a typed failure", () => {
  const tmp = mkdtempSync(join(tmpdir(), "history-facts-data-"));
  afterAll(() => rmSync(tmp, { recursive: true, force: true }));

  /** A copy of the engine's data files the reader reads, with one text replaced. */
  function doctored(name: string, file: string, from: RegExp | string, to: string, more: [string, RegExp | string, string][] = []): string {
    const dir = join(tmp, name);
    mkdirSync(join(dir, "data"), { recursive: true });
    mkdirSync(join(dir, "sim"), { recursive: true });
    for (const f of ["data/conditions.ts", "data/moves.ts", "data/items.ts", "data/abilities.ts", "sim/pokemon.ts", "sim/battle-actions.ts"]) cpSync(join(DEFAULT_SHOWDOWN_DIR, f), join(dir, f));
    for (const [f, a, b] of [[file, from, to] as [string, RegExp | string, string], ...more]) {
      const text = readFileSync(join(dir, f), "utf8");
      const changed = text.replace(a, b);
      expect(changed).not.toBe(text);
      writeFileSync(join(dir, f), changed);
    }
    return dir;
  }

  it("the stall condition's constants", () => {
    expect(() => stallCounter(doctored("stall", "data/conditions.ts", "counterMax: 729", "counterMaximum: 729"))).toThrow(/stall counterMax/);
    expect(stallCounter(DEFAULT_SHOWDOWN_DIR)).toEqual(data.stall_counter);
  });

  it("the Wish and Future Sight conditions", () => {
    expect(() => slotConditions(doctored("wish", "data/moves.ts", /getOverflowedTurnCount\(\) <= this\.effectState\.startingTurn/, "getOverflowedTurnCount() < this.effectState.startingTurn"), table)).toThrow(HistoryFactsDataError);
    expect(() => slotConditions(doctored("future", "data/conditions.ts", /getOverflowedTurnCount\(\) < this\.effectState\.endingTurn\) return/, "getOverflowedTurnCount() > this.effectState.endingTurn) return"), table)).toThrow(HistoryFactsDataError);
    expect(() => slotConditions(doctored("ending", "data/conditions.ts", "endingTurn = (this.turn - 1) + 2", "endingTurn = this.turn + 2"), table)).toThrow(/futuremove ending turn/);
    expect(slotConditions(DEFAULT_SHOWDOWN_DIR, { ...table, moves: [] })).toEqual([]);
  });

  it("the eat tag of the engine's own eat step", () => {
    expect(eatTags(doctored("eat", "sim/pokemon.ts", "'[eat]'", "'[munch]'"))).toEqual(["munch", "weaken"]);
    expect(() => eatTags(doctored("noeat", "sim/pokemon.ts", /eatItem\(force[\s\S]*?\n\t\}\n/, "eatItem(force?: boolean) {}\n"))).toThrow(/eatItem end-item tag/);
    // an item table without items names no direct end and no eaten berry
    const bare = readHistoryFactsData({ terrains: table.terrains, moves: table.moves, abilities: table.abilities }, GOLDEN_FORMAT);
    expect(bare.direct_end_items).toEqual([]);
    expect(bare.eaten_berries).toEqual([]);
  });

  it("an extractor that finds nothing in a source that has it at this pin fails closed", () => {
    const empty = /no .* found in the engine source/;
    const dancer = /externalMove: true/g;
    expect(() => externalActionSources(doctored("external", "sim/battle-actions.ts", dancer, "externalMove: false"), table)).toThrow(empty);
    expect(() => itemUseSources(doctored("itemuse", "data/moves.ts", /pokemon\.lastItem = item\.id;/g, "pokemon.lastItem = '';"), table)).toThrow(empty);
    expect(() => nullCantReasons(doctored("nullcant", "data/conditions.ts", /this\.add\('cant', pokemon, 'recharge'\)/g, "this.add('cant', pokemon, reason)"))).toThrow(HistoryFactsDataError);
    expect(() => directEndItems(doctored("direct", "data/items.ts", /target\.item = ''/g, "target.item = null"), table)).toThrow(empty);
    expect(() => eatenBerries(doctored("berries", "data/items.ts", /isBerry: true/g, "isBerry: false"), table)).toThrow(empty);
    expect(() => lastItemClearers(doctored("clearers", "data/moves.ts", /\.lastItem = '';/g, ".lastItem = null;", [["data/abilities.ts", /\.lastItem = '';/g, ".lastItem = null;"]]), table)).toThrow(empty);
    expect(() => protectBreakers(doctored("breakers", "data/moves.ts", /breaksProtect: true/g, "breaksProtect: false"), table)).toThrow(empty);
    expect(() => stealEatTags(doctored("steal", "data/moves.ts", /'\[move\] (Bug Bite|Pluck)'/g, "'[moved] $1'"))).toThrow(empty);
    expect(() => gemTags(doctored("gem", "sim/pokemon.ts", /`\[move\] \$\{this\.battle\.activeMove!\.name\}`/g, "`[moved] x`"))).toThrow(empty);
    // a table without the source's abilities has no external source of its own, and that is not a changed shape
    expect(externalActionSources(DEFAULT_SHOWDOWN_DIR, { ...table, abilities: table.abilities.filter((a) => a.id === "static") })).toEqual([]);
    // the one live extraction of each stays untouched
    expect(gemTags(DEFAULT_SHOWDOWN_DIR)).toEqual(["gem"]);
  });
});

describe("the hit-loop and field-activation data", () => {
  it("reads the smartTarget, multiaccuracy and -fieldactivate moves of the format from the engine's source", () => {
    expect(hitLoopMoves(DEFAULT_SHOWDOWN_DIR, table)).toEqual({ smart: ["dragondarts"], multiaccuracy: [{ move: "populationbomb", hits: 10 }, { move: "tripleaxel", hits: 3 }] });
    expect(fieldActivations(DEFAULT_SHOWDOWN_DIR, table)).toEqual([{ id: "fairylock", duration: 2 }]);
  });

  it("reads the volatiles a field condition's start removes (Gravity) from the engine's source, and refuses a source without one", () => {
    expect(fieldStartRemovals(DEFAULT_SHOWDOWN_DIR, table)).toEqual([{ id: "gravity", volatiles: ["bounce", "fly", "magnetrise", "skydrop", "telekinesis", "twoturnmove"] }]);
    // a format without Gravity has none of its own, and the source still has one
    expect(fieldStartRemovals(DEFAULT_SHOWDOWN_DIR, { ...table, moves: table.moves.filter((m) => m.id !== "gravity") })).toEqual([]);
    const dir = mkdtempSync(join(tmpdir(), "field-removals-"));
    try {
      mkdirSync(join(dir, "data"), { recursive: true });
      const moves = readFileSync(join(DEFAULT_SHOWDOWN_DIR, "data", "moves.ts"), "utf8").replaceAll("pokemon.removeVolatile(", "pokemon.dropVolatile(").replaceAll("delete pokemon.volatiles[", "delete pokemon.vols[");
      writeFileSync(join(dir, "data", "moves.ts"), moves);
      expect(() => fieldStartRemovals(dir, table)).toThrow(/no field condition that removes volatiles/);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("refuses a format that has an item shortening a multiaccuracy move (Loaded Dice)", () => {
    const withDice = { ...table, items: [...(table.items ?? []), { id: "loadeddice" }] };
    expect(() => hitLoopMoves(DEFAULT_SHOWDOWN_DIR, withDice)).toThrow(/loadeddice.*multiaccuracy/);
    expect(() => hitLoopMoves(DEFAULT_SHOWDOWN_DIR, table)).not.toThrow();
  });
});

describe("the data readers refuse a source that has lost what they read, and the export leaves out what a format lacks", () => {
  const dirs: string[] = [];
  afterAll(() => dirs.forEach((d) => rmSync(d, { recursive: true, force: true })));
  /** A copy of the engine's move, item and ability data with `edit` applied to one of them. */
  const without = (file: string, edit: (text: string) => string): string => {
    const dir = mkdtempSync(join(tmpdir(), "history-source-"));
    dirs.push(dir);
    mkdirSync(join(dir, "data"), { recursive: true });
    for (const f of ["moves.ts", "items.ts", "abilities.ts"]) {
      const text = readFileSync(join(DEFAULT_SHOWDOWN_DIR, "data", f), "utf8");
      writeFileSync(join(dir, "data", f), f === file ? edit(text) : text);
    }
    return dir;
  };
  const inBlock = (text: string, id: string, from: string, to: string): string => {
    const at = text.indexOf(`\n\t${id}: {`);
    expect(at).toBeGreaterThan(-1);
    const end = at + 3000;
    const changed = text.slice(at, end).replace(from, to);
    expect(changed).not.toBe(text.slice(at, end));
    return text.slice(0, at) + changed + text.slice(end);
  };

  it("a multiaccuracy move with no fixed hit count, and a source without such moves", () => {
    expect(() => hitLoopMoves(without("moves.ts", (t) => inBlock(t, "populationbomb", "multihit: 10,", "multihit: [1, 10],")), table)).toThrow(/populationbomb has no fixed hit count/);
    expect(() => hitLoopMoves(without("moves.ts", (t) => t.replaceAll("multiaccuracy: true,", "multiaccuracy: false,")), table)).toThrow(/no smartTarget or multiaccuracy move/);
  });

  it("a field condition with no fixed duration, and a source without a -fieldactivate condition", () => {
    expect(() => fieldActivations(without("moves.ts", (t) => inBlock(t, "fairylock", "duration: 2,", "duration: two,")), table)).toThrow(/fairylock has no fixed duration/);
    expect(() => fieldActivations(without("moves.ts", (t) => t.replaceAll("this.add('-fieldactivate'", "this.add('-fieldother'")), table)).toThrow(/no -fieldactivate field condition/);
  });

  it("the protocol starts: a source that lost the type messages or Supreme Overlord's count", () => {
    expect(protocolStarts(DEFAULT_SHOWDOWN_DIR)).toEqual(["fallen", "typeadd", "typechange"]);
    expect(() => protocolStarts(without("moves.ts", (t) => t.replaceAll("'typechange'", "'typechg'")))).toThrow(/no '-start' of typechange/);
    expect(() => protocolStarts(without("abilities.ts", (t) => t.replaceAll("`fallen${fallen}`", "`fell${fallen}`")))).toThrow(/fallenN/);
  });

  it("the order of the hashed lists is the code-unit order, whatever the locale", () => {
    expect([compareCode("a", "b"), compareCode("b", "a"), compareCode("a", "a")]).toEqual([-1, 1, 0]);
    expect(compareCode("Z", "a")).toBe(-1);
    expect(compareCode("10", "9")).toBe(-1);
  });

  it("the move table is sorted by the ids, and a source without a copying move is refused", () => {
    const moves = volatileOverwrites(DEFAULT_SHOWDOWN_DIR, table);
    expect(moves.map((m) => m.move)).toEqual(moves.map((m) => m.move).sort());
    expect(() => volatileOverwrites(without("moves.ts", (t) => t.replaceAll("source.removeVolatile(volatile)", "source.drop(volatile)")), table)).toThrow(/no move that removes and copies volatiles/);
  });

  it("the export keeps the optional lists a format has, and leaves them out when it has none", () => {
    const data = goldenHistoryFactsData();
    const full = exportHistoryFactsData("c", GOLDEN_FORMAT, data);
    for (const key of ["smart_target_moves", "multiaccuracy_moves", "protocol_starts", "volatile_overwrites", "field_activations"] as const) expect(full[key]).toBeDefined();
    const { external_action_sources: _a, smart_target_moves: _b, multiaccuracy_moves: _c, protocol_starts: _d, volatile_overwrites: _e, field_activations: _f, ...required } = data;
    const bare = exportHistoryFactsData("c", GOLDEN_FORMAT, required);
    for (const key of ["smart_target_moves", "multiaccuracy_moves", "protocol_starts", "volatile_overwrites", "field_activations"] as const) expect(bare[key]).toBeUndefined();
    expect(bare.external_action_sources).toEqual([]);
    const empty = exportHistoryFactsData("c", GOLDEN_FORMAT, { ...data, smart_target_moves: [], multiaccuracy_moves: [], protocol_starts: [], volatile_overwrites: [], field_activations: [] });
    for (const key of ["smart_target_moves", "multiaccuracy_moves", "protocol_starts", "volatile_overwrites", "field_activations"] as const) expect(empty[key]).toBeUndefined();
  });
});
