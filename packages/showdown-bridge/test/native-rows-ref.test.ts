// The reference of the native feature rows on open-sheet games, and that it holds nothing of the opponent a player cannot see.
// The rows are the builders' own, with the real probe: about a second a game and seat.
import type { PublicMon } from "@areneon/public-state";
import { describe, expect, it } from "vitest";
import { battleDocument, type BattleDocument, corpusFiles, cosmeticFormNames, cosmeticVariant, formatOf, openSheetFiles, referenceName, rowsReference, FIELD_STATE_SETS } from "../scripts/native-rows-ref.ts";
import { ACTIVE_FORMAT, ACTIVE_OPEN_FORMAT } from "../src/active-regulation.ts";
import type { AssumedSet } from "../src/damage-aware-assumed-set.ts";
import type { PokemonSet } from "../src/engine.ts";
import { exportPaste } from "../src/teams.ts";
import { mutated } from "./damage-aware-invariance-support.ts";
import { engine, toId } from "./damage-aware-support.ts";

type Reference = Awaited<ReturnType<typeof rowsReference>>;
const SEATS = ["p1", "p2"] as const;
const other = (seat: string): string => (seat === "p1" ? "p2" : "p1");
const text = (reference: Reference): string => JSON.stringify(reference);
const linesOf = (document: BattleDocument, seat: string): string[] => (document.channels[seat] as { lines: string[] }).lines;
const requestsOf = (lines: readonly string[]): { forceSwitch?: unknown }[] => lines.filter((line) => line.startsWith("|request|{")).map((line) => JSON.parse(line.slice("|request|".length)) as { forceSwitch?: unknown });
const rowsIn = (reference: Reference): number =>
  (reference.records as { value?: Record<string, { rows: unknown[] }> }[]).reduce((sum, { value }) => sum + (value === undefined ? 0 : Object.values(value).reduce((n, set) => n + set.rows.length, 0)), 0);

/** A set source that is handed the opponent's real team: what a leak would look like. A Pokemon it does not find is assumed to be the first. */
const leaking = (document: BattleDocument, seat: string) => (mon: PublicMon): AssumedSet => {
  const real = document.teams[other(seat)] as PokemonSet[];
  const set = structuredClone(real.find((one) => [mon.species, mon.base_species].includes(toId(one.species))) ?? (real[0] as PokemonSet));
  return { set, paste: exportPaste(engine, [structuredClone(set)]), revealed_moves: set.moves.map(toId), filler_moves: [], unplaceable_moves: [], shown_hp_percent: mon.fainted ? 0 : mon.hp_num, mega: mon.mega };
};

/** The same battle as the player saw it, against an opponent that holds other things than it did. */
const againstAnother = (document: BattleDocument, seat: string): BattleDocument => {
  const changed = { ...document, teams: { ...document.teams, [other(seat)]: mutated(document.teams[other(seat)] as PokemonSet[]) } };
  expect(JSON.stringify(changed.teams[other(seat)])).not.toBe(JSON.stringify(document.teams[other(seat)]));
  return changed;
};

describe("the open-sheet games of the reference", () => {
  const files = openSheetFiles();

  it("are the committed ones, beside the closed ones and under names of their own", () => {
    expect(files).toHaveLength(8);
    expect(new Set(files.map(formatOf))).toEqual(new Set([ACTIVE_OPEN_FORMAT]));
    expect(corpusFiles({ corpora: [{ files: files.map((path) => ({ path })) }] })).toEqual([]);
    expect(referenceName(files[0] as string, "p1")).toBe("open-regime__o00.json.p1.json");
    expect(referenceName(`fixtures/showdown/${ACTIVE_FORMAT}/random/b00.json`, "p2")).toBe("random__b00.json.p2.json");
  });

  it("hold Mega Evolutions, spread moves and forced switches, seen from both seats", () => {
    for (const seat of SEATS) {
      const games = files.map((file) => linesOf(battleDocument(file), seat));
      expect(games.filter((lines) => lines.some((line) => line.startsWith("|-mega|"))).length).toBeGreaterThanOrEqual(6);
      expect(games.filter((lines) => lines.some((line) => line.startsWith("|move|") && line.includes("[spread]"))).length).toBeGreaterThanOrEqual(5);
      expect(games.every((lines) => requestsOf(lines).some((request) => request.forceSwitch !== undefined))).toBe(true);
      expect(games.every((lines) => lines.filter((line) => line.startsWith("|showteam|")).length === 2)).toBe(true);
    }
  });

  it.each(SEATS)("assume the typical set: %s's rows and queries are those of the same games without the sheets", async (seat) => {
    const values = (one: Reference): string => JSON.stringify((one.records as { value: unknown }[]).map((record) => record.value));
    for (const file of files) {
      const open = battleDocument(file);
      const reference = await rowsReference(file, seat, open);
      expect(reference.team_sheets).toBe("open");
      expect(rowsIn(reference), file).toBeGreaterThan(0);
      expect((reference.records as { refusal?: unknown }[]).filter((record) => record.refusal !== undefined)).toEqual([]);
      const lines = linesOf(open, seat).filter((line) => !line.startsWith("|showteam|"));
      const without = await rowsReference(file, seat, { ...open, channels: { [seat]: { ...open.channels[seat], lines } } }, ACTIVE_FORMAT);
      expect(values(without), file).toBe(values(reference));
      expect(without.answers).toEqual(reference.answers);
      // Not because the sets do not matter: with the sets the sheets show, the rows are others.
      if (file === files.at(-1)) expect(values(await rowsReference(file, seat, open, ACTIVE_OPEN_FORMAT, leaking(open, seat)))).not.toBe(values(reference));
    }
  }, 300_000);

  it("are refused under the closed regime", async () => {
    const file = files.at(-1) as string;
    const reference = await rowsReference(file, "p1", battleDocument(file), ACTIVE_FORMAT);
    expect(JSON.stringify(reference.records)).toContain("a closed-sheet format's channel holds a |showteam| line");
  });
});

describe("a closed game of the reference", () => {
  const file = `fixtures/showdown/${ACTIVE_FORMAT}/random/b00.json`;

  it.each(SEATS)("gives %s the same rows whatever the opponent really holds, and a leaking set source does not", async (seat) => {
    const document = battleDocument(file);
    const changed = againstAnother(document, seat);
    expect(linesOf(changed, seat)).toEqual(linesOf(document, seat));
    const reference = await rowsReference(file, seat, document);
    expect(reference.team_sheets).toBe("closed");
    expect(rowsIn(reference)).toBeGreaterThan(0);
    expect(text(await rowsReference(file, seat, changed))).toBe(text(reference));
    const leaked = await rowsReference(file, seat, document, ACTIVE_FORMAT, leaking(document, seat));
    expect(text(await rowsReference(file, seat, changed, ACTIVE_FORMAT, leaking(changed, seat)))).not.toBe(text(leaked));
  }, 300_000);

  it("holds the sets of the state on the field when they are asked for: equal in a closed game, and by the sheet in an open one", async () => {
    const value = (one: Reference, set: string): unknown[] => (one.records as { value: Record<string, { rows: unknown[] }> }[]).map((record) => record.value[set]?.rows);
    const closed = await rowsReference(file, "p1", battleDocument(file), ACTIVE_FORMAT, undefined, FIELD_STATE_SETS);
    expect(Object.keys(closed.hashes as object)).toEqual(FIELD_STATE_SETS);
    expect(value(closed, "probe-damage-sheet/1")).toEqual(value(closed, "probe-damage/4"));
    const open = openSheetFiles()[0] as string;
    const both = await rowsReference(open, "p1", battleDocument(open), ACTIVE_OPEN_FORMAT, undefined, FIELD_STATE_SETS);
    expect(value(both, "probe-damage-sheet/1")).not.toEqual(value(both, "probe-damage/4"));
  }, 120_000);
});

describe("a battle written again with cosmetic forms", () => {
  it("names the form where the engine would, on both sides, and nowhere else", async () => {
    const forms = await cosmeticFormNames();
    expect(forms.get("Florges")).toMatch(/^Florges-[A-Z]/);
    const lines = ["|poke|p2|Florges, L50, F|", "|switch|p2a: Florges|Florges, L50, F|100/100", '|request|{"ident":"p1: Florges","details":"Florges, L50, F"}', "|move|p2a: Florges|Moonblast|p1a: Rotom"];
    const document = { channels: { p1: { lines } }, teams: { p1: [{ species: "Florges" }, { species: "Rotom" }] } } as unknown as BattleDocument;
    const form = forms.get("Florges") as string;
    const variant = cosmeticVariant(document, forms) as BattleDocument;
    expect(linesOf(variant, "p1")).toEqual([`|poke|p2|${form}, L50, F|`, `|switch|p2a: Florges|${form}, L50, F|100/100`, `|request|{"ident":"p1: Florges","details":"${form}, L50, F"}`, lines[3]]);
    expect((variant.teams["p1"] as { species: string }[]).map(({ species }) => species)).toEqual([form, "Rotom"]);
    // One that stays at home is worth no second battle.
    expect(cosmeticVariant({ ...document, channels: { p1: { lines: [lines[0] as string] } } }, forms)).toBeNull();
  });
});
