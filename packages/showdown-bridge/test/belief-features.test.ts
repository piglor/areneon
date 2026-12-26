// The bridge side of the opponent sheet block (ADR-025 erratum E4): the structural port, the per-game counts and the
// refusals, with a stand-in port (the real model is joined in `packages/team-dataset`, which the bridge does not import).
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import {
  BeliefFeaturesError,
  type BeliefFeaturesPort,
  createSheetBuilder,
  engineSheetHashOf,
  opponentSheetProblem,
  SheetBuildError,
  SheetInputError,
  SheetTotals,
  sheetForChannel,
  sheetStatement,
  refusedSharePpm,
  type SheetInput,
  type TeamVocabulary,
  type Engine,
} from "../src/index.ts";

const HASH = "d".repeat(64);
const unknownSlot = (species: string) => ({
  species,
  brought_ppm: 0,
  brought_source: "unknown" as const,
  item: { source: "unknown" as const, entries: [], other_ppm: 0 },
  ability: { source: "unknown" as const, entries: [], other_ppm: 0 },
  nature: { source: "unknown" as const, entries: [], other_ppm: 0 },
  moves: { source: "unknown" as const, entries: [], slots_known: 0 },
});
const block = (refusal?: NonNullable<OpponentSheet["source"]["refusal"]>): OpponentSheet => ({ source: { kind: "belief", hash: HASH, ...(refusal === undefined ? {} : { refusal }) }, slots: [unknownSlot("alpha")] });

const vocabulary = { format_id: "testformat" } as unknown as TeamVocabulary;
const engine = {} as Engine;
// A wait request: the trapping check declines it (null) without touching the engine.
const input = { request: { wait: true, side: { id: "p1", pokemon: [] } }, team: [], state: { opponent: { roster: [] }, player: "p1" }, believed: { roster: [], set_facts: "held-facts/1" }, flags: [] } as unknown as SheetInput;

function portOf(results: ((OpponentSheet & { refusal_detail?: string }) | Error)[], format = "testformat"): BeliefFeaturesPort & { calls: unknown[] } {
  const calls: unknown[] = [];
  return {
    identity_hash: "e".repeat(64),
    features_hash: HASH,
    prior_hash: "f".repeat(64),
    belief_config_hash: "a".repeat(64),
    prior_format_id: format,
    k: { item: 4, ability: 3, nature: 3, moves: 8 },
    calls,
    sheet(args) {
      calls.push(args);
      const next = results.shift() as (OpponentSheet & { refusal_detail?: string }) | Error;
      if (next instanceof Error) throw next;
      return next;
    },
  };
}

describe("the sheet builder", () => {
  it("hands the port the opponent half that says what the sets hold, the reader's flags and the trapping check (null for a request it declines) and returns the block", () => {
    const port = portOf([block()]);
    const builder = createSheetBuilder({ engine, vocabulary, port, scenario_id: "scenario" });
    expect(builder.build(input)).toEqual(block());
    expect(port.calls).toEqual([{ opponent: { roster: [], set_facts: "held-facts/1" }, flags: [], trapping: null }]);
  });

  it("counts blocks and refusals per code, sorted by code; a refusal is a block, not a thrown error", () => {
    const builder = createSheetBuilder({ engine, vocabulary, port: portOf([block(), block("reader_flagged"), block("disguise_unsettled"), block("reader_flagged")]), scenario_id: "scenario" });
    for (let i = 0; i < 4; i++) builder.build(input);
    expect(builder.counts()).toEqual({ requests: 4, refused: 3, refusals: [{ code: "disguise_unsettled", count: 1 }, { code: "reader_flagged", count: 2 }] });
    expect(refusedSharePpm(builder.counts())).toBe(750000);
    expect(refusedSharePpm({ requests: 0, refused: 0 })).toBe(0);
  });

  it("a refusal caused by the engine-sent sheet is counted under its own key, and the detail never reaches the block", () => {
    const disagreeing = { ...block("evidence_has_no_support"), refusal_detail: "sheet_disagrees" };
    const builder = createSheetBuilder({ engine, vocabulary, port: portOf([disagreeing, block("evidence_has_no_support"), { ...disagreeing }]), scenario_id: "scenario" });
    const built = [builder.build(input), builder.build(input), builder.build(input)];
    expect(built[0]).toEqual(block("evidence_has_no_support"));
    expect(builder.counts()).toEqual({ requests: 3, refused: 3, refusals: [{ code: "evidence_has_no_support", count: 1 }, { code: "sheet_disagrees", count: 2 }] });
  });

  it("a defect of the run propagates and is not counted as a refusal", () => {
    const builder = createSheetBuilder({ engine, vocabulary, port: portOf([new Error("format_mismatch")]), scenario_id: "scenario" });
    expect(() => builder.build(input)).toThrow("format_mismatch");
    expect(builder.counts()).toEqual({ requests: 0, refused: 0, refusals: [] });
  });

  it("refuses a prior of another format than the vocabulary's: never used silently", () => {
    expect(() => createSheetBuilder({ engine, vocabulary, port: portOf([], "otherformat"), scenario_id: "scenario" })).toThrow(BeliefFeaturesError);
  });

  it("a refused block passes the reader rules, as the block of an unrefused unknown field does", () => {
    expect(opponentSheetProblem(block("evidence_has_no_support"))).toBeNull();
    expect(opponentSheetProblem(block())).toBeNull();
  });
});

describe("the input is the player's own view and nothing else", () => {
  it("has no field for the opponent's team, the omniscient log, hidden verdicts, a record or the seed", () => {
    // @ts-expect-error the opponent's real team is not an input
    const team: SheetInput = { ...input, opponent_team: [] };
    // @ts-expect-error the omniscient log is not an input
    const log: SheetInput = { ...input, omniscient: [] };
    // @ts-expect-error hidden verdicts are not an input
    const verdicts: SheetInput = { ...input, hidden_verdicts: [] };
    // @ts-expect-error a battle record is not an input
    const record: SheetInput = { ...input, record: {} };
    // @ts-expect-error the seed is not an input
    const seed: SheetInput = { ...input, seed: "sodium,00" };
    expect([team, log, verdicts, record, seed]).toHaveLength(5);
  });

  it("the module imports no runner, omniscient, record or opponent-model module", () => {
    const code = readFileSync(join(dirname(fileURLToPath(import.meta.url)), "..", "src", "belief-features.ts"), "utf8");
    for (const m of code.matchAll(/^import\s[^;]*?from\s+"([^"]+)";/gms)) expect(m[1], m[0]).not.toMatch(/runner|omniscient|record|opponent-model|hidden|choice-judge/);
  });
});

describe("sheetForChannel and the worker statement", () => {
  it("builds from the request the channel ends in, with the reader's opponent half and flags", () => {
    const seen: unknown[] = [];
    const builder = { build: (input: SheetInput) => (seen.push(input), block()), counts: () => ({ requests: 0, refused: 0, refusals: [] }) };
    const request = JSON.stringify({ wait: true, side: { name: "a", id: "p1", pokemon: [] } });
    const lines = ["|gametype|doubles", "|player|p1|Alice|", "|player|p2|Bob|", "|clearpoke", `|request|${request}`];
    expect(sheetForChannel(builder, { player: "p1", lines, team: [] })).toEqual(block());
    expect(seen).toHaveLength(1);
    expect(seen[0]).toMatchObject({ team: [], flags: [], request: { wait: true } });
  });

  it("refuses a channel that does not end in a request", () => {
    const builder = { build: () => block(), counts: () => ({ requests: 0, refused: 0, refusals: [] }) };
    expect(() => sheetForChannel(builder, { player: "p1", lines: ["|gametype|doubles", "|player|p1|Alice|"], team: [] })).toThrow(SheetInputError);
  });

  it("states the opponent-sheet/1 source with the port's feature set hash", () => {
    expect(sheetStatement({ port: portOf([]) })).toEqual({ feature_set: "opponent-sheet/1", feature_set_hash: HASH });
  });
});

describe("the totals of a process's games", () => {
  it("sum the builders' counts, refusals sorted by code, and report them to stderr", () => {
    const totals = new SheetTotals();
    totals.add(0, [{ requests: 3, refused: 1, refusals: [{ code: "reader_flagged", count: 1 }] }, { requests: 2, refused: 0, refusals: [] }]);
    totals.add(1, [{ requests: 4, refused: 2, refusals: [{ code: "disguise_unsettled", count: 1 }, { code: "reader_flagged", count: 1 }] }]);
    expect(totals.summary()).toEqual({ requests: 9, refused: 3, refusals: [{ code: "disguise_unsettled", count: 1 }, { code: "reader_flagged", count: 2 }] });
    const error = vi.spyOn(console, "error").mockImplementation(() => undefined);
    try {
      totals.report();
      expect(error.mock.calls.flat().join(" ")).toContain('"requests":9');
    } finally {
      error.mockRestore();
    }
  });
});

// The open regime (ADR-027 section 3, slice 6): the block is the engine-sent sheet, and the belief given that sheet as hard
// evidence supplies brought_ppm alone. The block's source names the belief through its feature set hash.
describe("the open-regime sheet builder (engine-sheet/1 with brought_ppm from the belief)", () => {
  const sheetMon = { species: "alpha", item: "leftovers", ability: "intimidate", moves: ["tackle", "protect"], nature: "adamant", gender: null, level: 50 };
  const openInput = (change: { sheet?: unknown; flags?: unknown[]; roster?: unknown[] } = {}): SheetInput => {
    const opponent = { roster: change.roster ?? [{ base_species: "alpha" }], ...(change.sheet === null ? {} : { sheet: change.sheet ?? [sheetMon] }) };
    return { ...input, flags: change.flags ?? [], state: { player: "p1", opponent }, believed: { ...opponent, set_facts: "held-facts/1" } } as unknown as SheetInput;
  };
  const belief = (brought_ppm: number, brought_source: "predicted" | "revealed" | "unknown" = "predicted", species = "alpha"): OpponentSheet => ({
    source: { kind: "belief", hash: HASH },
    slots: [{ ...unknownSlot(species), brought_ppm, brought_source }],
  });
  const open = (results: Parameters<typeof portOf>[0]) => {
    const port = portOf(results);
    return { port, builder: createSheetBuilder({ engine, vocabulary, port, scenario_id: "scenario" }, "open") };
  };

  it("keeps every sheet field from the sheet and takes brought_ppm from the belief; the source names the belief", () => {
    const { port, builder } = open([belief(640000)]);
    const built = builder.build(openInput());
    expect(built.source).toEqual({ kind: "engine-sheet", hash: engineSheetHashOf(HASH) });
    expect(built.source.hash).not.toBe(HASH);
    expect(built.slots[0]).toMatchObject({ species: "alpha", brought_ppm: 640000, brought_source: "predicted" });
    expect(built.slots[0]?.item).toEqual({ source: "sheet", entries: [{ id: "leftovers", ppm: 1000000 }], other_ppm: 0 });
    expect(built.slots[0]?.nature.entries).toEqual([{ id: "adamant", ppm: 1000000 }]);
    expect(built.slots[0]?.moves).toEqual({ source: "sheet", entries: [{ id: "protect", inclusion_ppm: 1000000 }, { id: "tackle", inclusion_ppm: 1000000 }], slots_known: 2 });
    expect(opponentSheetProblem(built)).toBeNull();
    // The belief is handed the reader's opponent half with the sheet in it (the hard evidence), the flags and the trapping check.
    expect(port.calls).toHaveLength(1);
    expect((port.calls[0] as { opponent: { sheet: unknown[] } }).opponent.sheet).toHaveLength(1);
  });

  it("states a settled brought share as predicted (an engine-sheet block never carries brought_source revealed)", () => {
    const { builder } = open([belief(1000000, "revealed")]);
    const built = builder.build(openInput());
    expect(built.slots[0]).toMatchObject({ brought_ppm: 1000000, brought_source: "predicted" });
    expect(opponentSheetProblem(built)).toBeNull();
  });

  it("leaves brought unknown when the belief refuses, keeps the same source, and counts the refusal", () => {
    const { builder } = open([block("evidence_has_no_support"), belief(500000)]);
    const refused = builder.build(openInput());
    expect(refused.source).toEqual({ kind: "engine-sheet", hash: engineSheetHashOf(HASH) });
    expect(refused.slots[0]).toMatchObject({ brought_ppm: 0, brought_source: "unknown" });
    expect(refused.slots[0]?.item.source).toBe("sheet");
    expect(opponentSheetProblem(refused)).toBeNull();
    builder.build(openInput());
    expect(builder.counts()).toEqual({ requests: 2, refused: 1, refusals: [{ code: "evidence_has_no_support", count: 1 }] });
  });

  it("fails closed: no sheet, a flagged line, a belief of another roster", () => {
    expect(() => open([belief(1)]).builder.build(openInput({ sheet: null }))).toThrow(SheetBuildError);
    expect(() => open([belief(1)]).builder.build(openInput({ flags: [{ index: 3, line: "|x|", reason: "r" }] }))).toThrow(SheetBuildError);
    expect(() => open([belief(1, "predicted", "beta")]).builder.build(openInput())).toThrow(SheetBuildError);
    expect(() => open([{ source: { kind: "belief", hash: HASH }, slots: [] as never }]).builder.build(openInput())).toThrow(SheetBuildError);
  });

  it("a closed-format builder refuses a state that holds an engine sheet, and the default regime is closed", () => {
    const closed = createSheetBuilder({ engine, vocabulary, port: portOf([belief(1)]), scenario_id: "scenario" });
    expect(() => closed.build(openInput())).toThrow(BeliefFeaturesError);
    expect(() => createSheetBuilder({ engine, vocabulary, port: portOf([belief(1)]), scenario_id: "scenario" }, "closed").build(openInput())).toThrow("closed-format");
  });
});
