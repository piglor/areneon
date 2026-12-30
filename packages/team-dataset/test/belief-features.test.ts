// The opponent sheet block with the real model (ADR-025 erratum E4, ADR-027 slice 3): the composition root, the builder over the
// committed random-play channels, the refusals counted per code, the memo, the golden digest. Hidden-information tests of the
// builder itself (invariance, negative control, canary on engine battles) are in `packages/opponent-model/test/hidden.test.ts`.
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { OPPONENT_SHEET_FORMAT, SHEET_K, sheetFeatureSetHash, uninformativeOpponent } from "@areneon/opponent-model";
import { createSheetBuilder, loadRulesSnapshot, readOpponentSheet, refusedSharePpm, resolveFormat, teamVocabularyHash } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { checkScenario } from "../../showdown-bridge/src/mechanics-scenario.ts";
import { loadMechanicsConfig } from "../../showdown-bridge/src/mechanics-config.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { cases, casesOf, extraBattles } from "../../showdown-bridge/test/world-builder-support.ts";
import { createBeliefFeatures, evidenceKey } from "../src/belief-features.ts";
import { SearchWorldsError, searchWorldsFiles } from "../src/search-worlds.ts";
import { engine, FORMAT } from "./support.ts";

const vocabulary = goldenTeamVocabulary();
const manifest = resolveFormat(engine, FORMAT, loadRulesSnapshot(engine.commit)).manifest;
const files = searchWorldsFiles(FORMAT);
const scratch = mkdtempSync(join(tmpdir(), "belief-features-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const portOf = (f = files) => createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest }, f);
// Re-pinned for the held facts: a set keeps its item once it is used up, and what a Pokemon copied or was handed is none of it (belief/7; belief/8 left these blocks as they are; the builder is
// unchanged). Before that for hidden formes: a slot shown as Greninja may be the hidden Greninja-Bond (the engine's shown-species table); the belief identity moved
// with it, so OPPONENT_SHEET_FORMAT does not. Before that, re-pinned for the mixture-r-v1 closed-sheet prior (the values follow the prior; the builder is unchanged). Earlier for M-D: the reader now takes the active regulation's volatile-copy table, so a Baton Pass or Shed Tail switch is read, not flagged.
/** SHA-256 of the JSON of the blocks of the sampled decisions (source hash left out) under the committed prior and belief config. */
const GOLDEN_BLOCKS = "8104238d213d050bf3a0c139239fe883971356bfee96c3e1a7b4d8f3c958847e";
const scenario_id = checkScenario(engine, loadMechanicsConfig(FORMAT));
// Every fourth committed move request of both seats (the same sample the search worlds use).
const decisions = cases().filter((_, i) => i % 4 === 0);

describe("the port", () => {
  const port = portOf();

  it("names the belief identity, the committed prior and the feature set", () => {
    expect(port.prior_format_id).toBe(FORMAT);
    expect(port.k).toEqual(SHEET_K);
    expect(port.features_hash).toBe(sheetFeatureSetHash(port.identity_hash, SHEET_K));
    expect(port.features_hash).not.toBe(port.identity_hash);
    expect(OPPONENT_SHEET_FORMAT).toBe("opponent-sheet-builder/3");
  });

  it("a k value, the belief identity or the reader changes the feature set hash", () => {
    expect(createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest, k: { ...SHEET_K, moves: 6 } }, files).features_hash).not.toBe(port.features_hash);
    expect(createBeliefFeatures({ engine, vocabulary, reader_sha256: "0".repeat(64), manifest }, files).features_hash).not.toBe(port.features_hash);
  });

  it("refuses a prior that is not derived from the committed generator config", () => {
    const model = join(scratch, "model");
    mkdirSync(model, { recursive: true });
    cpSync(files.model_dir, model, { recursive: true });
    const target = join(model, "generator-matched.uniform-v1.a2eddd7d.json");
    const v = JSON.parse(readFileSync(target, "utf8")) as { source: { generator_config_hash: string } };
    v.source.generator_config_hash = "0".repeat(64);
    writeFileSync(target, JSON.stringify(v));
    expect(() => portOf({ ...files, model_dir: model, generator_prior_file: target })).toThrow(SearchWorldsError);
  });
});

describe("the builder over the committed random-play channels", () => {
  const port = portOf();
  const builder = createSheetBuilder({ engine, vocabulary, port, scenario_id });
  const blocks = decisions.map((c) => builder.build({ request: c.input.request, team: c.input.team, state: c.input.state, believed: c.input.believed, flags: c.input.flags }));

  it("every block is a valid OpponentSheet of the committed feature set, one slot per previewed Pokemon", () => {
    expect(blocks.length).toBeGreaterThan(100);
    blocks.forEach((b, i) => {
      expect(() => readOpponentSheet(b), decisions[i]?.id).not.toThrow();
      expect(b.source.hash).toBe(port.features_hash);
      expect(b.source.kind).toBe("belief");
      expect(b.slots.length).toBe((decisions[i] as (typeof decisions)[number]).input.state.opponent.roster.length);
    });
  });

  it("sweep: every block of every random-play request and of every fifth request of the unavailable and search-fidelity battles passes the reader (slots_known never exceeds the moves held at 1,000,000 ppm)", () => {
    const sweepBuilder = createSheetBuilder({ engine, vocabulary, port: portOf(), scenario_id });
    const all = [...cases(), ...casesOf(extraBattles()).filter((_, i) => i % 5 === 0)];
    expect(all.length).toBeGreaterThan(1000);
    for (const c of all) {
      const b = sweepBuilder.build({ request: c.input.request, team: c.input.team, state: c.input.state, believed: c.input.believed, flags: c.input.flags });
      expect(() => readOpponentSheet(b), c.id).not.toThrow();
    }
  }, 600_000);

  it("a flagged request is a refused block with the fixed code, counted; every other block is predicted or revealed", () => {
    const counts = builder.counts();
    const flagged = decisions.filter((c) => c.input.flags.length > 0).length;
    expect(counts.requests).toBe(decisions.length);
    expect(counts.refusals.find((r) => r.code === "reader_flagged")?.count ?? 0).toBe(flagged);
    expect(counts.refused).toBe(counts.refusals.reduce((s, r) => s + r.count, 0));
    expect(refusedSharePpm(counts)).toBe(Math.floor((counts.refused * 1_000_000) / counts.requests));
    for (const b of blocks.filter((x) => x.source.refusal === undefined)) {
      expect(b.slots.every((s) => s.brought_source !== "unknown")).toBe(true);
      expect(b.slots.some((s) => s.brought_source === "revealed")).toBe(true); // the leads are in play at every move request
    }
  });

  it("golden: the digest of every block pins how a value is computed (a change needs an OPPONENT_SHEET_FORMAT bump and a review)", () => {
    // The source hash names the reader file and the pin, which change for other reasons: the values are what is pinned.
    const values = blocks.map((b) => ({ ...b, source: { ...b.source, hash: "-" } }));
    expect(createHash("sha256").update(JSON.stringify(values)).digest("hex")).toBe(GOLDEN_BLOCKS);
  });

  it("is deterministic: a second builder over the same requests gives the same bytes", () => {
    const again = createSheetBuilder({ engine, vocabulary, port: portOf(), scenario_id });
    const second = decisions.map((c) => again.build({ request: c.input.request, team: c.input.team, state: c.input.state, believed: c.input.believed, flags: c.input.flags }));
    expect(JSON.stringify(second)).toBe(JSON.stringify(blocks));
  });
});

describe("the memo", () => {
  it("returns what a recomputation returns, and never hands out the stored object", () => {
    const memoed = portOf();
    const fresh = () => portOf();
    const c = decisions.find((d) => d.input.flags.length === 0 && d.input.state.turn > 0) as (typeof decisions)[number];
    const args = { opponent: c.input.believed, flags: c.input.flags };
    const first = memoed.sheet(args);
    const second = memoed.sheet(args);
    expect(JSON.stringify(second)).toBe(JSON.stringify(first));
    expect(second).not.toBe(first);
    (first.slots[0] as { brought_ppm: number }).brought_ppm = 7; // a caller changing a block does not change the next one
    expect(JSON.stringify(memoed.sheet(args))).toBe(JSON.stringify(second));
    expect(JSON.stringify(fresh().sheet(args))).toBe(JSON.stringify(second));
  });

  it("counts how often a Pokemon's work was asked for and made: a change of one Pokemon is one new work", () => {
    const counted = portOf();
    const c = decisions.find((d) => d.input.flags.length === 0 && d.input.state.turn > 0) as (typeof decisions)[number];
    counted.sheet({ opponent: c.input.believed, flags: [] });
    expect(counted.memo()).toEqual({ asked: 6, made: 6, held: 6 });
    const moved = structuredClone(c.input.believed);
    (moved.roster[0] as (typeof moved.roster)[number]).level = 49;
    counted.sheet({ opponent: moved, flags: [] });
    expect(counted.memo()).toEqual({ asked: 12, made: 7, held: 7 });
  });

  it("the key is the evidence projection: equal for equal evidence, different when evidence changes or a line was flagged", () => {
    const c = decisions.find((d) => d.input.flags.length === 0 && d.input.state.turn > 0) as (typeof decisions)[number];
    const o = c.input.believed;
    expect(evidenceKey(o, [])).toBe(evidenceKey(structuredClone(o), []));
    const changed = structuredClone(o);
    const lead = changed.roster[0] as (typeof changed.roster)[number];
    lead.moves_revealed = [...lead.moves_revealed, "protect"];
    expect(evidenceKey(changed, [])).not.toBe(evidenceKey(o, []));
    expect(evidenceKey(o, [{ index: 1 } as never])).not.toBe(evidenceKey(o, []));
    // hit points are no evidence for the belief: the key ignores them
    const hurt = structuredClone(o);
    (hurt.roster[0] as (typeof hurt.roster)[number]).hp_num = 3;
    expect(evidenceKey(hurt, [])).toBe(evidenceKey(o, []));
  });
});

describe("the memo and the engine-sent sheet", () => {
  const c = decisions.find((d) => d.input.flags.length === 0 && d.input.state.turn > 0) as (typeof decisions)[number];
  const blank = uninformativeOpponent(c.input.believed);
  const entry = (id: string) => vocabulary.roster.find((r) => r.id === id) as (typeof vocabulary.roster)[number];
  /** An open-sheet opponent: the same preview, every Pokemon built with its own plain item and four moves of its pool from `shift` on (the first four where the pool is short). */
  const stones = new Set(vocabulary.roster.flatMap((r) => (r.required_item === undefined ? [] : [r.required_item])));
  const plain = vocabulary.items.filter((id) => !stones.has(id));
  const built = (shift: number) => ({
    ...structuredClone(blank),
    sheet: blank.roster.map((m, i) => {
      const e = entry(m.base_species);
      return { species: e.id, item: plain[i] as string, ability: e.abilities[0] as string, moves: e.moves.length > shift + 3 ? e.moves.slice(shift, shift + 4) : e.moves.slice(0, 4), nature: "serious", gender: null, level: 50 };
    }),
  });

  it("the key holds the sheet per slot: another build is another key, the order of the moves is not", () => {
    const a = built(0);
    const b = built(1);
    expect(a.sheet.some((s, i) => JSON.stringify(s.moves) !== JSON.stringify((b.sheet[i] as (typeof b.sheet)[number]).moves))).toBe(true); // the pair really differs
    expect(evidenceKey(a, [])).not.toBe(evidenceKey(b, []));
    expect(evidenceKey(a, [])).not.toBe(evidenceKey(blank, []));
    const flipped = structuredClone(a);
    flipped.sheet.forEach((s) => s.moves.reverse());
    expect(evidenceKey(flipped, [])).toBe(evidenceKey(a, []));
    (flipped.sheet[0] as (typeof flipped.sheet)[number]).nature = "bold";
    expect(evidenceKey(flipped, [])).not.toBe(evidenceKey(a, []));
  });

  it("two builds of one Team Preview never share a cached block or inclusions", () => {
    const port = portOf();
    const a = built(0);
    const b = built(1);
    const first = port.sheet({ opponent: a, flags: [] });
    const second = port.sheet({ opponent: b, flags: [] });
    expect(JSON.stringify(second)).not.toBe(JSON.stringify(first));
    expect(JSON.stringify(second)).toBe(JSON.stringify(portOf().sheet({ opponent: b, flags: [] })));
    expect(JSON.stringify(port.moveInclusions({ opponent: b, flags: [] }))).toBe(JSON.stringify(portOf().moveInclusions({ opponent: b, flags: [] })));
    expect(JSON.stringify(port.moveInclusions({ opponent: a, flags: [] }))).not.toBe(JSON.stringify(port.moveInclusions({ opponent: b, flags: [] })));
  });

  it("a reveal the sheet cannot hold is a refused block with the sheet detail (counted apart), not a throw", () => {
    const o = built(0);
    const at = o.roster.findIndex((m) => entry(m.base_species).moves.length > 4);
    const extra = entry((o.roster[at] as (typeof o.roster)[number]).base_species).moves.find((m) => !(o.sheet[at] as (typeof o.sheet)[number]).moves.includes(m)) as string;
    (o.roster[at] as (typeof o.roster)[number]).moves_revealed = [extra];
    const block = portOf().sheet({ opponent: o, flags: [] });
    expect(block.source.refusal).toBe("evidence_has_no_support");
    expect(block.refusal_detail).toBe("sheet_disagrees");
  });
});

describe("the memo and the trapping check", () => {
  const c = decisions.find((d) => d.input.flags.length === 0 && d.input.state.turn > 0) as (typeof decisions)[number];
  const args = { opponent: c.input.believed, flags: c.input.flags };

  it("a check that observes nothing is ignored by the belief, so it is memoised like no check", () => {
    const port = portOf();
    let asked = 0;
    const silent = { observed: [] as never[], shows: () => (asked += 1, []), replay: () => 0 };
    const plain = JSON.stringify(portOf().sheet(args));
    expect(JSON.stringify(port.sheet({ ...args, trapping: silent }))).toBe(plain);
    expect(JSON.stringify(port.sheet({ ...args, trapping: silent }))).toBe(plain);
    expect(JSON.stringify(port.sheet(args))).toBe(plain); // the same key as a call with no check
    expect(asked).toBe(0);
  });

  it("varying where a Pokemon stands, with a check that observes nothing, the memoised block equals a fresh one", () => {
    const memoed = portOf();
    const silent = { observed: [] as never[], shows: () => [], replay: () => 0 };
    const lead = c.input.state.opponent.roster.findIndex((m) => m.active_slot !== null);
    expect(lead).toBeGreaterThanOrEqual(0);
    for (const slot of ["a", "b", null, "a"]) {
      const opponent = structuredClone(c.input.believed);
      (opponent.roster[lead] as (typeof opponent.roster)[number]).active_slot = slot;
      const fresh = JSON.stringify(portOf().sheet({ opponent, flags: c.input.flags, trapping: silent }));
      expect(JSON.stringify(memoed.sheet({ opponent, flags: c.input.flags, trapping: silent }))).toBe(fresh);
    }
  });

  it("a check that observes something is never memoised: it is asked again", () => {
    const port = portOf();
    let asked = 0;
    const informative = { observed: [0 as const], shows: () => (asked += 1, [0 as const]), replay: () => 0 };
    port.sheet({ ...args, trapping: informative });
    const first = asked;
    expect(first).toBeGreaterThan(0);
    port.sheet({ ...args, trapping: informative });
    expect(asked).toBe(2 * first);
  });
});

describe("the memo's edges and the errors", () => {
  const c = decisions.find((d) => d.input.flags.length === 0 && d.input.state.turn > 0) as (typeof decisions)[number];

  it("keeps at most 256 blocks, oldest first out, and every answer still equals a recomputation", () => {
    const port = createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest, arm: "generator-matched" }, files);
    const variant = (n: number) => {
      const o = structuredClone(c.input.believed);
      (o.roster[0] as (typeof o.roster)[number]).moves_revealed = [`move${n}`];
      return o;
    };
    const first = JSON.stringify(port.sheet({ opponent: variant(0), flags: [], trapping: null }));
    for (let n = 1; n <= 256; n++) port.sheet({ opponent: variant(n), flags: [] });
    expect(JSON.stringify(port.sheet({ opponent: variant(0), flags: [] }))).toBe(first); // evicted, recomputed
  });

  it("an error that is not the model's refusal propagates, and nothing is kept", () => {
    const port = portOf();
    const trapping = { observed: [], shows: () => [], replay: () => 0 };
    expect(() => port.sheet({ opponent: {} as never, flags: [], trapping })).toThrow(TypeError);
  });
});

describe("the vocabulary is the one the prior was derived against", () => {
  it("the port's belief identity binds the vocabulary hash (a pin bump or a changed vocabulary is another identity)", () => {
    expect(teamVocabularyHash(vocabulary)).toMatch(/^[0-9a-f]{64}$/);
    const other = createBeliefFeatures({ engine, vocabulary, reader_sha256: readerSha256(), manifest: { ...manifest, regulation: `${manifest.regulation}-x` } }, files);
    expect(other.identity_hash).not.toBe(portOf().identity_hash);
  });
});
