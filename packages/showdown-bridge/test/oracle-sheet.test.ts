// The oracle sheet (ADR-027 section 7, E2 diagnostic): the block of the true opponent team, branded so that nothing that takes a
// block takes it; only the progress evaluation imports its module; the loader and the sidecar refuse the oracle kind as well.
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { OpponentSheet } from "@areneon/schema/types/v1/opponent-sheet.ts";
import type { TrainingExample } from "@areneon/schema/types/v1/training-example.ts";
import { describe, expect, it } from "vitest";
import type { SheetInput } from "../src/belief-features.ts";
import type { PokemonSet } from "../src/engine.ts";
import { type OracleSheet, oracleSeatSheet, ORACLE_NOTICE, ORACLE_PREFIX, oracleSheetOf, OracleSheetError } from "../src/oracle-sheet.ts";
import { opponentSheetProblem, readOpponentSheet } from "../src/index.ts";
import type { ActorSheet } from "../src/policy-actor.ts";
import { sheetSourceFits } from "../src/sheet-builders.ts";
import { writePlaySheets } from "../src/sheet-recompute.ts";

const HASH = "ab".repeat(32);
const mon = (species: string, extra: Partial<PokemonSet> = {}): PokemonSet => ({ name: species, species, item: "Leftovers", ability: "Intimidate", moves: ["Protect", "Fake Out", "Flare Blitz", "Close Combat"], nature: "Adamant", gender: "", evs: {} as never, ivs: {} as never, level: 50, ...extra });
const team = [mon("Incineroar"), mon("Urshifu-Rapid-Strike", { item: "", moves: ["Surging Strikes"] })];
const roster = [{ base_species: "incineroar" }, { base_species: "urshifu" }];

describe("oracleSheetOf", () => {
  it("is the true sheet at source sheet in preview order, brought unknown, and a valid block", () => {
    const wrapped = oracleSheetOf(team, roster, HASH);
    expect(wrapped.notice).toBe("oracle sheet: hidden information, diagnostic only, never a result");
    expect(ORACLE_NOTICE).toBe(wrapped.notice);
    expect(ORACLE_PREFIX).toBe("oracle-");
    const block = wrapped.block;
    expect(block.source).toEqual({ kind: "oracle-diagnostic", hash: HASH });
    expect(block.slots.map((s) => s.species)).toEqual(["incineroar", "urshifu"]);
    expect(block.slots[0]?.moves.entries.map((e) => e.id)).toEqual(["closecombat", "fakeout", "flareblitz", "protect"]);
    expect(block.slots[0]?.item.entries).toEqual([{ id: "leftovers", ppm: 1_000_000 }]);
    expect(block.slots[1]?.item.entries).toEqual([{ id: null, ppm: 1_000_000 }]);
    expect(block.slots.every((s) => s.brought_source === "unknown" && s.brought_ppm === 0)).toBe(true);
    expect(opponentSheetProblem(block)).toBeNull();
    expect(readOpponentSheet(JSON.parse(JSON.stringify(block))).slots).toHaveLength(2);
    // the worker's check: a non-engine-sheet block fits the source the worker states, which is its hash
    expect(sheetSourceFits(block, HASH)).toBe(true);
  });

  it("fails closed on a team that is not the preview's or a Pokemon it cannot state", () => {
    expect(() => oracleSheetOf(team.slice(1), roster, HASH)).toThrow(OracleSheetError);
    expect(() => oracleSheetOf(team, [...roster].reverse(), HASH)).toThrow("is not the preview's slot");
    expect(() => oracleSheetOf([team[0] as PokemonSet, mon("Urshifu", { moves: ["Protect", "protect"] })], roster, HASH)).toThrow("one to four distinct moves");
    expect(() => oracleSheetOf([team[0] as PokemonSet, mon("Urshifu", { moves: [] })], roster, HASH)).toThrow("one to four distinct moves");
    expect(() => oracleSheetOf([team[0] as PokemonSet, mon("Urshifu", { nature: "" })], roster, HASH)).toThrow("no nature");
  });
});

describe("oracleSeatSheet", () => {
  it("builds the true block at every request from the plan's team, ignoring the channel, and counts the requests", () => {
    const { sheet, builder } = oracleSeatSheet(team, HASH);
    expect(sheet.builder).toBe(builder);
    const input = { state: { opponent: { roster } } } as unknown as SheetInput;
    const first = builder.build(input);
    expect(first.source.kind).toBe("oracle-diagnostic");
    expect(first).toEqual(builder.build(input));
    expect(builder.counts()).toEqual({ requests: 2, refused: 0, refusals: [] });
  });
});

describe("what an oracle sheet can reach (type test)", () => {
  it("is not an OpponentSheet, a training block or a seat's sheet: nothing that takes a block takes it", () => {
    const never = (oracle: OracleSheet, plain: OpponentSheet, example: NonNullable<TrainingExample["opponent_sheet"]>): void => {
      // @ts-expect-error an oracle sheet is not an opponent sheet block
      const asBlock: OpponentSheet = oracle;
      // @ts-expect-error nor a block of a training example
      const asExample: NonNullable<TrainingExample["opponent_sheet"]> = oracle;
      // @ts-expect-error a source check takes a block
      sheetSourceFits(oracle, HASH);
      // @ts-expect-error the sidecar writer takes blocks
      void writePlaySheets(HASH, {} as never, HASH, new Map([[1, oracle]]), "dir");
      // @ts-expect-error a seat's builder returns blocks
      const seat: ActorSheet = { builder: { build: () => oracle, counts: () => ({ requests: 0, refused: 0, refusals: [] }) } };
      // @ts-expect-error a plain block is not an oracle sheet either: it cannot be forged
      const forged: OracleSheet = plain;
      // @ts-expect-error nor an example's block
      const forgedFromExample: OracleSheet = example;
      void [asBlock, asExample, seat, forged, forgedFromExample];
    };
    expect(typeof never).toBe("function");
  });
});

describe("who imports the oracle module (source scan)", () => {
  const ROOT = new URL("../../", import.meta.url).pathname;
  const sources = (dir: string): string[] =>
    readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
      if (entry.name === "node_modules" || entry.name === "generated") return [];
      const path = join(dir, entry.name);
      return entry.isDirectory() ? sources(path) : /\.(ts|cjs|mjs)$/.test(entry.name) ? [path] : [];
    });

  it("only the progress evaluation imports it: not the loader, the Episode writers, a worker query writer or any package's source", () => {
    const importers = readdirSync(ROOT)
      .flatMap((pkg) => [join(ROOT, pkg, "src"), join(ROOT, pkg, "scripts")])
      .flatMap((dir) => {
        try {
          return sources(dir);
        } catch {
          return [];
        }
      })
      .filter((file) => /["'][^"']*\/oracle-sheet(\.ts)?["']/.test(readFileSync(file, "utf8")))
      .map((file) => file.slice(ROOT.length));
    expect(importers.sort()).toEqual(["showdown-bridge/src/progress-evaluation.ts"]);
  });
});
