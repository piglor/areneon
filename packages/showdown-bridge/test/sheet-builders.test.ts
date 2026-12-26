// The engine-sheet/1 and revealed-only/1 builders (ADR-027 slice 3, #1151): values against the true teams, the
// open-regime and closed-regime invariance with negative controls, A1/A2 equality, the type rule and a source scan.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { interpretChannel, type PublicState, setFactsSide } from "@areneon/public-state";
import { beforeAll, describe, expect, it } from "vitest";
import type { SheetBuilder } from "../src/belief-features.ts";
import { createRevealedOnlyBuilder } from "../src/sheet-sources.ts";
import { SAMPLES_DIR } from "../src/samples.ts";
import {
  type BattleRecord,
  type Engine,
  loadEngine,
  type OmniscientLog,
  type PlayerChannel,
  playerChannel,
  randomLegalActor,
  opponentSheetProblem,
  readOpponentSheet,
  readTrainingExample,
  revealedOnlySheet,
  REVEALED_ONLY_HASH,
  ENGINE_SHEET_HASH,
  engineSheetHashOf,
  SheetBuildError,
  sheetFromChannel,
  sheetSourceFits,
  sheetWithBrought,
  type StampedTeam,
} from "../src/index.ts";
import { loadOpenSheetCorpus, OPEN_SHEET_FORMAT } from "../src/open-sheet-corpus.ts";
import { loadRandomCorpus, playRandomBattle, type RandomBattleFile } from "../src/random-corpus.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "../src/golden.ts";

type Json = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
const toId = (text: string): string => text.toLowerCase().replace(/[^a-z0-9]+/g, "");
declare const channel: PlayerChannel;
declare const team: StampedTeam;
declare const log: OmniscientLog;
declare const record: BattleRecord;
const OPEN = { team_sheets: "open" as const };
const CLOSED = {};

let engine: Engine;
beforeAll(() => {
  engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
});

/** Every prefix of a channel that ends in a `|request|` line. */
function requestPrefixes(file: RandomBattleFile, player: "p1" | "p2", regime: "open" | "closed"): PlayerChannel[] {
  const log = file.channels[player];
  const out: PlayerChannel[] = [];
  log.lines.forEach((line, i) => {
    if (line.startsWith("|request|") && !line.startsWith("|request|null")) out.push(playerChannel({ ...log, lines: log.lines.slice(0, i + 1) }, regime));
  });
  return out;
}

const open = loadOpenSheetCorpus();
const closed = loadRandomCorpus().slice(0, 6);
/** The reader's state at the end of a channel prefix. */
/** The opponent's half of a prefix with what is known of its sets, as the builders of the closed regime are given it. */
const foeAt = (player: "p1" | "p2", lines: readonly string[]) => setFactsSide(player, lines, stateAt(player, lines).opponent);
function stateAt(player: "p1" | "p2", lines: readonly string[]): PublicState {
  const frames = interpretChannel(player, [...lines]).frames;
  return (frames[frames.length - 1] as { state: PublicState }).state;
}
const other = (p: "p1" | "p2"): "p1" | "p2" => (p === "p1" ? "p2" : "p1");

describe("sheetFromChannel (engine-sheet/1)", () => {
  it("equals the opponent's true team field for field at every request, brought unknown", () => {
    let checked = 0;
    for (const battle of open) {
      for (const player of ["p1", "p2"] as const) {
        const truth = battle.teams[other(player)];
        for (const channel of requestPrefixes(battle, player, "open")) {
          const block = readOpponentSheet(sheetFromChannel(channel, OPEN));
          expect(block.source).toEqual({ kind: "engine-sheet", hash: ENGINE_SHEET_HASH });
          expect(block.slots).toHaveLength(truth.length);
          block.slots.forEach((slot, i) => {
            const set = truth[i] as (typeof truth)[number];
            expect(slot.brought_source).toBe("unknown");
            expect(slot.brought_ppm).toBe(0);
            // A Mega forme's set names the forme the validator rewrites: the sheet is of the engine's own version of it.
            if (/-Mega/.test(set.species)) return;
            expect(slot.item.entries).toEqual([{ id: set.item ? toId(set.item) : null, ppm: 1000000 }]);
            expect(slot.ability.entries).toEqual([{ id: toId(set.ability), ppm: 1000000 }]);
            expect(slot.nature.entries).toEqual([{ id: toId(set.nature ?? ""), ppm: 1000000 }]);
            expect(slot.moves.entries.map((e) => e.id)).toEqual(set.moves.map(toId).sort());
            expect(slot.moves.slots_known).toBe(set.moves.length);
            checked++;
          });
        }
      }
    }
    expect(checked).toBeGreaterThan(100);
  });

  it("refuses a closed-format record, a channel with no sheet and a channel that ends in no request", () => {
    const battle = open[0] as RandomBattleFile;
    const [first] = requestPrefixes(battle, "p1", "open") as [PlayerChannel];
    expect(() => sheetFromChannel(first, CLOSED)).toThrow(SheetBuildError);
    expect(() => sheetFromChannel(first, { team_sheets: "closed" })).toThrow("open-sheet format only");
    const log = battle.channels.p1;
    const stripped = playerChannel({ ...log, lines: log.lines.slice(0, log.lines.findIndex((l) => l.startsWith("|request|")) + 1).filter((l) => !l.startsWith("|showteam|")) }, "closed");
    expect(() => sheetFromChannel(stripped, OPEN)).toThrow("holds no opponent team sheet");
    const noRequest = playerChannel({ ...log, lines: log.lines.slice(0, log.lines.findIndex((l) => l.startsWith("|request|"))) }, "open");
    expect(() => sheetFromChannel(noRequest, OPEN)).toThrow("does not end in a request");
  });

  it("fails closed on a sheet it cannot give a slot for (no nature, a repeated move, five moves, a short sheet, a stray line)", () => {
    const battle = open[0] as RandomBattleFile;
    const [first] = requestPrefixes(battle, "p1", "open") as [PlayerChannel];
    const at = first.lines.findIndex((l) => l.startsWith("|showteam|p2|"));
    const withSheet = (change: (mons: string[][]) => string[][]): PlayerChannel => {
      const [head, ...rest] = (first.lines[at] as string).split("|showteam|p2|") as [string, ...string[]];
      const mons = change(rest.join("").split("]").map((m) => m.split("|")));
      const lines = [...first.lines];
      lines[at] = `${head}|showteam|p2|${mons.map((m) => m.join("|")).join("]")}`;
      return { ...first, lines } as PlayerChannel;
    };
    // fields: NAME|SPECIES|ITEM|ABILITY|MOVES|NATURE|...
    expect(() => sheetFromChannel(withSheet((m) => m.map((x) => ((x[5] = ""), x))), OPEN)).toThrow("no nature");
    expect(() => sheetFromChannel(withSheet((m) => m.map((x) => ((x[4] = `${(x[4] as string).split(",")[0]},${x[4]}`), x))), OPEN)).toThrow("one to four distinct moves");
    expect(() => sheetFromChannel(withSheet((m) => m.map((x) => ((x[4] = `${x[4]},zz1,zz2,zz3,zz4`), x))), OPEN)).toThrow("one to four distinct moves");
    expect(() => sheetFromChannel(withSheet((m) => m.slice(1)), OPEN)).toThrow("flagged");
    const flagged = [...first.lines];
    flagged.splice(at, 0, "|-damage|p9a: Nobody|1/2");
    expect(() => sheetFromChannel({ ...first, lines: flagged } as PlayerChannel, OPEN)).toThrow("flagged");
  });

  it("a sheet that arrives before the |poke| lines is a SheetBuildError, never a TypeError", () => {
    const battle = open[0] as RandomBattleFile;
    const [first] = requestPrefixes(battle, "p1", "open") as [PlayerChannel];
    const dropped = first.lines.filter((l) => !l.startsWith("|poke|p2|"));
    expect(() => sheetFromChannel({ ...first, lines: dropped } as PlayerChannel, OPEN)).toThrow(SheetBuildError);
  });

  type RawDex = { items: { get(id: string): { megaStone?: unknown } } };
  const isStone = (item: string | undefined): boolean => {
    const sim = engine.sim as unknown as { Dex: { formats: { get(id: string): { mod: string } }; mod(name: string): RawDex } };
    const dex = sim.Dex.mod(sim.Dex.formats.get(OPEN_SHEET_FORMAT).mod);
    return item !== undefined && item !== "" && dex.items.get(toId(item)).megaStone !== undefined;
  };
  it("gives a Mega holder's sheet entry as the engine prints it (its stone and moves; the sheet names the base forme)", () => {
    let holders = 0;
    for (const battle of open) {
      for (const player of ["p1", "p2"] as const) {
        const [first] = requestPrefixes(battle, player, "open") as [PlayerChannel];
        const block = sheetFromChannel(first, OPEN);
        const truth = battle.teams[other(player)];
        truth.forEach((set, i) => {
          // A holder is a set whose item the engine's own data marks as a Mega Stone (`megaStone`).
          if (!isStone(set.item)) return;
          holders++;
          const slot = block.slots[i];
          expect(slot?.item.entries[0]?.id).toBe(toId(set.item ?? ""));
          expect(slot?.moves.entries.map((e) => e.id)).toEqual(set.moves.map(toId).sort());
        });
      }
    }
    expect(holders).toBeGreaterThan(10);
  });

  it("is invariant to the opponent's Stat Points and reads the sheet (negative control: the nature)", async () => {
    const spec = open[0] as RandomBattleFile;
    const rest = (): { teams: RandomBattleFile["teams"] } => ({ teams: structuredClone(spec.teams) });
    const swapped = rest();
    for (const set of swapped.teams.p2) {
      const evs = { ...(set.evs ?? {}) } as Record<string, number>;
      [evs.atk, evs.def] = [evs.def ?? 0, evs.atk ?? 0];
      set.evs = evs as never;
    }
    const natured = rest();
    for (const set of natured.teams.p2) set.nature = set.nature === "Timid" ? "Jolly" : "Timid";
    const first = async (teams: RandomBattleFile["teams"]): Promise<string> => {
      const record = await playRandomBattle(engine, { ...spec, teams }, randomLegalActor, OPEN_SHEET_FORMAT);
      const lines = record.channels.p1;
      const upto = lines.findIndex((l) => l.startsWith("|request|")) + 1;
      return JSON.stringify(sheetFromChannel(playerChannel({ schema_version: 1, data_class: "synthetic", player: "p1", lines: lines.slice(0, upto) }, "open"), OPEN));
    };
    const base = await first(spec.teams);
    expect(await first(swapped.teams)).toBe(base);
    expect(await first(natured.teams)).not.toBe(base);
  });
});

describe("revealedOnlySheet (revealed-only/1)", () => {
  it("is a valid block whose known fields are the opponent's true ones and everything else unknown", () => {
    let revealed = 0;
    let megaSeen = 0;
    for (const battle of closed) {
      for (const player of ["p1", "p2"] as const) {
        const truth = battle.teams[other(player)];
        for (const channel of requestPrefixes(battle, player, "closed")) {
          const state = stateAt(channel.player, channel.lines);
          const block = readOpponentSheet(revealedOnlySheet(setFactsSide(channel.player, channel.lines, state.opponent)));
          expect(block.source).toEqual({ kind: "revealed-only", hash: REVEALED_ONLY_HASH });
          expect(block.slots).toHaveLength(state.opponent.roster.length);
          for (const [slotIndex, slot] of block.slots.entries()) {
            expect(slot.brought_source).toBe("unknown");
            expect(slot.nature.source).toBe("unknown");
            const set = truth.find((t) => toId(t.species) === slot.species || toId(t.name ?? "") === slot.species);
            if (set === undefined || /-Mega/.test(set.species)) continue;
            if (slot.item.source === "revealed") {
              expect(slot.item.entries[0]?.id).toBe(toId(set.item ?? ""));
              revealed++;
            }
            // A Mega-Evolved Pokemon shows its Mega forme's ability, which is not its set's: the block does not state it as revealed.
            if (state.opponent.roster[slotIndex]?.mega === true) {
              expect(slot.ability.source).toBe("unknown");
              megaSeen++;
            } else if (slot.ability.source === "revealed") expect(slot.ability.entries[0]?.id).toBe(toId(set.ability));
            if (slot.moves.source === "revealed") expect(slot.moves.entries.map((e) => e.id)).toEqual(set.moves.map(toId).sort());
          }
        }
      }
    }
    expect(revealed).toBeGreaterThan(0);
    expect(megaSeen).toBeGreaterThan(0);
  });

  it("is invariant to the opponent's unrevealed fields and a peeking builder differs (negative control)", async () => {
    const spec = closed[0] as RandomBattleFile;
    const changed = structuredClone(spec.teams);
    for (const set of changed.p2) {
      set.nature = set.nature === "Timid" ? "Jolly" : "Timid";
      const evs = { ...(set.evs ?? {}) } as Record<string, number>;
      [evs.atk, evs.def] = [evs.def ?? 0, evs.atk ?? 0];
      set.evs = evs as never;
    }
    const record = await playRandomBattle(engine, { ...spec, teams: changed }, randomLegalActor, GOLDEN_FORMAT);
    const mine = { ...spec.channels.p1 };
    const theirs = { ...spec.channels.p1, lines: record.channels.p1 };
    const blockAt = (lines: readonly string[], n: number): string => {
      return JSON.stringify(revealedOnlySheet(foeAt("p1", lines.slice(0, n))));
    };
    let compared = 0;
    mine.lines.forEach((line, i) => {
      if (!line.startsWith("|request|") || theirs.lines.slice(0, i + 1).some((l, j) => l !== mine.lines[j])) return;
      expect(blockAt(theirs.lines, i + 1)).toBe(blockAt(mine.lines, i + 1));
      compared++;
    });
    expect(compared).toBeGreaterThan(0);
    // A builder handed a real opponent field that the channel does not show gives another block.
    const real = foeAt("p1", mine.lines.slice(0, mine.lines.findIndex((l) => l.startsWith("|request|")) + 1));
    const peeked = structuredClone(real);
    (peeked.roster[0] as { ability: string | null }).ability = toId((spec.teams.p2[0] as { ability: string }).ability);
    expect(JSON.stringify(revealedOnlySheet(peeked))).not.toBe(JSON.stringify(revealedOnlySheet(real)));
  });

  it("gives equal blocks for the A1 and A2 forms of every committed decision", () => {
    const pairs = JSON.parse(readFileSync(`${GOLDEN_DIR}/a2-pairs.json`, "utf8")) as {
      streams: { a1: string[][]; a2: string[][] };
      decisions: { seat: "p1" | "p2"; a1: { stream: number; length: number }; a2: { stream: number; length: number } }[];
    };
    const block = (lines: string[], seat: "p1" | "p2"): string => {
      return JSON.stringify(revealedOnlySheet(foeAt(seat, lines)));
    };
    expect(pairs.decisions.length).toBeGreaterThan(10);
    for (const d of pairs.decisions) {
      const a1 = (pairs.streams.a1[d.a1.stream] as string[]).slice(0, d.a1.length);
      const a2 = (pairs.streams.a2[d.a2.stream] as string[]).slice(0, d.a2.length);
      expect(block(a2, d.seat)).toBe(block(a1, d.seat));
    }
  });

  it("builds from what the reader shows: a partial move list stays unknown, four revealed moves are revealed", () => {
    const base = { name: null, base_species: "x", species: null, volatiles: [] as string[], item_known: false, item: null, item_received: false, mega: false, mega_stone: null, ability: null, ability_received: false, moves_revealed: [] as string[] };
    const sheet = revealedOnlySheet({ roster: [{ ...base, moves_revealed: ["a", "b", "c"] }, { ...base, moves_revealed: ["d", "c", "b", "a"], item_known: true, item: "ix", ability: "ab" }, { ...base, volatiles: ["transform"], moves_revealed: ["a", "b"] }, { ...base, mega: true, mega_stone: "stone" }] as never });
    expect(sheet.slots[0]?.moves.source).toBe("unknown");
    expect(sheet.slots[1]?.moves.entries.map((e) => e.id)).toEqual(["a", "b", "c", "d"]);
    expect(sheet.slots[1]?.item.entries[0]?.id).toBe("ix");
    expect(sheet.slots[2]?.moves.source).toBe("unknown");
    expect(sheet.slots[3]?.item.entries[0]?.id).toBe("stone");
    // more than four moves are no set's: unknown
    expect(revealedOnlySheet({ roster: [{ ...base, moves_revealed: ["a", "b", "c", "d", "e"] }] as never }).slots[0]?.moves.source).toBe("unknown");
    // a Mega-Evolved Pokemon's ability is the Mega forme's: unknown unless the set's own ability was shown before the evolution
    const evolved = { ...base, mega: true, mega_stone: "stone", ability: "megaab" };
    expect(revealedOnlySheet({ roster: [evolved] as never }).slots[0]?.ability.source).toBe("unknown");
    const before = revealedOnlySheet({ roster: [evolved] as never }, [], new Map([[0, "static"]])).slots[0]?.ability;
    expect(before?.source).toBe("revealed");
    expect(before?.entries[0]?.id).toBe("static");
    // an ability that is not Mega-Evolved's own stays revealed as before
    expect(revealedOnlySheet({ roster: [{ ...base, ability: "ab" }] as never }).slots[0]?.ability.entries[0]?.id).toBe("ab");
    // an empty roster is a block with no slot (the schema, not this builder, says six)
    expect(revealedOnlySheet({ roster: [] }).slots).toEqual([]);
  });
});

describe("revealedOnlySheet states only what is the set's", () => {
  const HEADER = ["|gametype|doubles", "|player|p1|A|", "|player|p2|B|", "|clearpoke", "|poke|p2|Snorlax, L50, M|"];
  const SNORLAX = "|switch|p2a: Snorlax|Snorlax, L50, M|100/100";
  const used = (move: string) => `|move|p2a: Snorlax|${move}|p1a: Persian`;
  const after = (...lines: string[]) => revealedOnlySheet(foeAt("p1", [...HEADER, SNORLAX, ...lines])).slots[0];

  it("Struggle is never one of four moves", () => {
    const three = ["Body Slam", "Crunch", "Rest"].map(used);
    expect(after(...three, used("Struggle"))?.moves.source).toBe("unknown");
    expect(after(...three, used("Struggle"), used("Protect"))?.moves.entries.map((e) => e.id)).toEqual(["bodyslam", "crunch", "protect", "rest"]);
  });

  it("copied moves stay out after the copy has fainted", () => {
    expect(after("|-transform|p2a: Snorlax|p1a: Persian", ...["Body Slam", "Crunch", "Rest", "Protect"].map(used), "|faint|p2a: Snorlax")?.moves.source).toBe("unknown");
  });

  it("an item stays the set's once it is used up, and a received one is not", () => {
    expect(after("|-enditem|p2a: Snorlax|Sitrus Berry|[eat]")?.item.entries).toEqual([{ id: "sitrusberry", ppm: 1_000_000 }]);
    expect(after("|-item|p2a: Snorlax|Leftovers|[from] move: Trick")?.item.source).toBe("unknown");
  });

  it("an ability that was handed over is none of the set's, and the one it replaced is", () => {
    expect(after("|-activate|p1a: Persian|ability: Mummy|p2a: Snorlax|[ability] Thick Fat")?.ability.entries[0]?.id).toBe("thickfat");
    expect(after("|-ability|p2a: Snorlax|Limber|[from] ability: Trace|[of] p1a: Persian")?.ability.source).toBe("unknown");
  });

  it("refuses a half that does not say what the sets hold", () => {
    expect(() => revealedOnlySheet(stateAt("p1", [...HEADER, SNORLAX]).opponent)).toThrow(TypeError);
  });
});

describe("revealedOnlySheet fails closed", () => {
  const mon = { name: null, base_species: "x", species: null, volatiles: [], item_known: false, item: null, item_received: false, mega: false, mega_stone: null, ability: null, ability_received: false, moves_revealed: [] };
  it("refuses a flagged line and a phantom roster entry with a fixed code", () => {
    const flag = { index: 3, line: "|x|", reason: "r" };
    expect(() => revealedOnlySheet({ roster: [mon] as never }, [flag])).toThrow("reader_flagged");
    expect(() => revealedOnlySheet({ roster: [mon, { ...mon, phantom: true }] as never })).toThrow(SheetBuildError);
    expect(revealedOnlySheet({ roster: [mon] as never }, []).slots).toHaveLength(1);
  });
  it("gives a block for every committed closed request whose reader raised no flag, one slot per non-phantom entry", () => {
    for (const battle of closed) {
      for (const channel of requestPrefixes(battle, "p1", "closed")) {
        const run = interpretChannel("p1", [...channel.lines]);
        const state = (run.frames[run.frames.length - 1] as { state: PublicState }).state;
        if (run.flags.length > 0 || state.opponent.roster.some((m) => m.phantom === true)) continue;
        expect(revealedOnlySheet(setFactsSide("p1", channel.lines, state.opponent), run.flags).slots).toHaveLength(state.opponent.roster.length);
      }
    }
  });
});

describe("what the builders can see", () => {
  it("takes a channel (or the reader's opponent half) and nothing of the opponent's team, the omniscient log, the record or a seed", () => {
    const never = (): void => {
      sheetFromChannel(channel, OPEN);
      // @ts-expect-error a third argument (the opponent's team) has no parameter
      sheetFromChannel(channel, OPEN, team);
      // @ts-expect-error an omniscient log is not a player's channel
      sheetFromChannel(log, OPEN);
      // @ts-expect-error a battle record is not a player's channel
      sheetFromChannel(record, OPEN);
      // @ts-expect-error a seed or a hidden verdict has no parameter
      sheetFromChannel(channel, OPEN, "sodium,00", record.hidden_verdicts);
      // @ts-expect-error the opponent half alone: no team
      revealedOnlySheet({ roster: [] }, team);
    };
    expect(typeof never).toBe("function");
  });

  it("imports no engine, runner, omniscient or seed module", () => {
    const source = readFileSync(new URL("../src/sheet-builders.ts", import.meta.url), "utf8");
    const imports = [...source.matchAll(/^import .* from "([^"]+)";$/gm)].map((m) => m[1]);
    expect(imports.sort()).toEqual(["./canonical-json.ts", "./observation.ts", "./rules.ts", "@areneon/public-state", "@areneon/schema/types/v1/opponent-sheet.ts", "node:crypto"].sort());
  });

  it("a TrainingExample carrying an oracle block is refused by the reader", () => {
    const example = JSON.parse(readFileSync(`${SAMPLES_DIR}/v1/training-example/invalid/opponent-sheet-oracle-kind.json`, "utf8")) as Json;
    expect(() => readTrainingExample(example)).toThrow();
  });
});

// The open regime with the belief as the source of brought_ppm (ADR-027 section 2 and 3, slice 6).
describe("engineSheetHashOf and sheetWithBrought", () => {
  const FEATURES = "ab".repeat(32);
  const [firstOpen] = open as [RandomBattleFile];
  const [first] = requestPrefixes(firstOpen, "p1", "open") as [PlayerChannel];
  const base = sheetFromChannel(first, OPEN);
  const belief = (brought: [number, "predicted" | "revealed" | "unknown"][], refusal?: "reader_flagged") =>
    ({
      source: { kind: "belief", hash: FEATURES, ...(refusal === undefined ? {} : { refusal }) },
      slots: base.slots.map((slot, i) => ({ ...slot, item: { source: "unknown", entries: [], other_ppm: 0 }, ability: { source: "unknown", entries: [], other_ppm: 0 }, nature: { source: "unknown", entries: [], other_ppm: 0 }, moves: { source: "unknown", entries: [], slots_known: 0 }, brought_ppm: brought[i]?.[0] ?? 0, brought_source: brought[i]?.[1] ?? "unknown" })),
    }) as unknown as typeof base;

  it("hashes the JCS of the feature set, the builders format and the belief feature set hash (written out by hand, as the Python worker derives it)", () => {
    const literal = `{"belief_features_hash":"${FEATURES}","feature_set":"engine-sheet/1","sheet_builders_format":"sheet-builders/1"}`;
    expect(engineSheetHashOf(FEATURES)).toBe(createHash("sha256").update(literal).digest("hex"));
    expect(engineSheetHashOf(FEATURES)).not.toBe(ENGINE_SHEET_HASH);
    expect(engineSheetHashOf("cd".repeat(32))).not.toBe(engineSheetHashOf(FEATURES));
    expect(() => engineSheetHashOf("not a hash")).toThrow(RangeError);
  });

  it("takes brought from the belief and every other field from the sheet; the result passes the reader", () => {
    const brought = base.slots.map((_, i): [number, "predicted"] => [i < 4 ? 900000 : 100000, "predicted"]);
    const block = sheetWithBrought(base, belief(brought), FEATURES);
    expect(block.source).toEqual({ kind: "engine-sheet", hash: engineSheetHashOf(FEATURES) });
    block.slots.forEach((slot, i) => {
      expect(slot).toEqual({ ...(base.slots[i] as object), brought_ppm: brought[i]?.[0], brought_source: "predicted" });
    });
    expect(readOpponentSheet(JSON.parse(JSON.stringify(block)))).toEqual(block);
    // the sheet block itself is unchanged
    expect(base.source.hash).toBe(ENGINE_SHEET_HASH);
    expect(base.slots.every((s) => s.brought_source === "unknown")).toBe(true);
  });

  it("maps a revealed brought share to predicted at 1000000, and a refused belief to unknown, with the same source", () => {
    const settled = sheetWithBrought(base, belief(base.slots.map((): [number, "revealed"] => [1000000, "revealed"])), FEATURES);
    expect(settled.slots.every((s) => s.brought_source === "predicted" && s.brought_ppm === 1000000)).toBe(true);
    expect(opponentSheetProblem(settled)).toBeNull();
    const refused = sheetWithBrought(base, belief([], "reader_flagged"), FEATURES);
    expect(refused.source).toEqual({ kind: "engine-sheet", hash: engineSheetHashOf(FEATURES) });
    expect(refused.slots.every((s) => s.brought_source === "unknown" && s.brought_ppm === 0)).toBe(true);
  });

  it("refuses a belief block of another roster", () => {
    const wrong = belief([]);
    (wrong.slots[0] as { species: string }).species = "someoneelse";
    expect(() => sheetWithBrought(base, wrong, FEATURES)).toThrow(SheetBuildError);
    expect(() => sheetWithBrought(base, { ...wrong, slots: wrong.slots.slice(1) } as typeof base, FEATURES)).toThrow(SheetBuildError);
  });

  it("an engine-sheet block fits the derived hash of the stated source, any other block its stated hash", () => {
    const withBelief = sheetWithBrought(base, belief([]), FEATURES);
    expect(sheetSourceFits(withBelief, FEATURES)).toBe(true);
    expect(sheetSourceFits(withBelief, engineSheetHashOf(FEATURES))).toBe(false);
    expect(sheetSourceFits(base, FEATURES)).toBe(false);
    expect(sheetSourceFits({ ...base, source: { kind: "belief", hash: FEATURES } } as typeof base, FEATURES)).toBe(true);
    expect(sheetSourceFits({ ...base, source: { kind: "belief", hash: engineSheetHashOf(FEATURES) } } as typeof base, FEATURES)).toBe(false);
  });
});

describe("createRevealedOnlyBuilder and a Mega Evolution", () => {
  const mon = (change: object) => ({ name: null, base_species: "x", species: null, volatiles: [], item_known: false, item: null, item_received: false, mega: false, mega_stone: null, ability: null, ability_received: false, moves_revealed: [], ...change });
  const input = (roster: object[]) => ({ request: {} as never, team: [], state: { opponent: { roster } } as never, believed: { roster } as never, flags: [] });
  const ability = (b: SheetBuilder, roster: object[]) => b.build(input(roster)).slots[0]?.ability;

  it("keeps the set's ability shown before the evolution and leaves a Mega forme's own ability unknown", () => {
    const shown = createRevealedOnlyBuilder();
    expect(ability(shown, [mon({ ability: "static" })])?.entries[0]?.id).toBe("static");
    expect(ability(shown, [mon({ ability: "megaab", mega: true, mega_stone: "stone" })])?.entries[0]?.id).toBe("static");
    const hidden = createRevealedOnlyBuilder();
    expect(ability(hidden, [mon({})])?.source).toBe("unknown");
    expect(ability(hidden, [mon({ ability: "megaab", mega: true, mega_stone: "stone" })])?.source).toBe("unknown");
  });
  it("takes no unknown ability before the evolution as the set's", () => {
    const b = createRevealedOnlyBuilder();
    expect(ability(b, [mon({ ability: null, ability_received: true })])?.source).toBe("unknown");
    expect(ability(b, [mon({ ability: "megaab", mega: true, mega_stone: "stone" })])?.source).toBe("unknown");
    const swapped = createRevealedOnlyBuilder();
    ability(swapped, [mon({ ability: "static" })]);
    expect(ability(swapped, [mon({ ability: null })])?.source).toBe("unknown");
    expect(ability(swapped, [mon({ ability: "megaab", mega: true, mega_stone: "stone" })])?.source).toBe("unknown");
  });
});
