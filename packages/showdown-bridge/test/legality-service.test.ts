import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { handSets } from "../scripts/native-legality-gate.ts";
import { corpusLookups, missCounts, prewarmSets, toolContext } from "../scripts/legality-tool.ts";
import type { Engine, PokemonSet } from "../src/engine.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { legalityKey, legalityOutcome, runLegalityService, serveLegality } from "../src/legality-service.ts";
import { jcs, type Json } from "../src/canonical-json.ts";

const context = toolContext();
const { engine } = context;
const sets = new Map(handSets());
const plain = sets.get("legal-plain") as PokemonSet;
const request = (over: Record<string, unknown> = {}): string => JSON.stringify({ format_id: GOLDEN_FORMAT, showdown_commit: engine.commit, sets: [plain], ...over });

describe("legalityKey", () => {
  it("is the SHA-256 of the JCS of {format_id, showdown_commit, set}, whatever the key order", () => {
    const reordered = Object.fromEntries(Object.entries(plain).reverse()) as unknown as PokemonSet;
    const want = createHash("sha256").update(jcs({ format_id: "f", showdown_commit: "c", set: plain } as unknown as Json)).digest("hex");
    expect(legalityKey("f", "c", plain)).toBe(want);
    expect(legalityKey("f", "c", reordered)).toBe(want);
    expect(legalityKey("f", "c", { ...plain, level: 51 })).not.toBe(want);
    expect(legalityKey("g", "c", plain)).not.toBe(want);
    expect(legalityKey("f", "d", plain)).not.toBe(want);
  });
});

describe("legalityOutcome", () => {
  it("gives the validator's words, no paste and no round trip for a refused set", () => {
    const o = legalityOutcome(engine, GOLDEN_FORMAT, sets.get("refused-species") as PokemonSet);
    expect(o.verdict).toBe("refused");
    expect(o.problems.length).toBeGreaterThan(1);
    expect(o.paste).toBeNull();
    expect(o.round_trip_ok).toBe(false);
  });
  it("gives the canonical paste and a passing round trip for a legal set, and is pure", () => {
    const o = legalityOutcome(engine, GOLDEN_FORMAT, plain);
    expect(o).toEqual({ verdict: "legal", problems: [], paste: expect.stringContaining("Garchomp"), round_trip_ok: true });
    expect(legalityOutcome(engine, GOLDEN_FORMAT, structuredClone(plain))).toEqual(o);
  });
  it("does not change the set it is given", () => {
    const copy = structuredClone(plain);
    legalityOutcome(engine, GOLDEN_FORMAT, copy);
    expect(copy).toEqual(plain);
  });
  it("records a paste that does not import, or does not export back unchanged, as round_trip_ok false", () => {
    const stand = (exported: string[], imported: unknown): Engine =>
      ({ sim: { TeamValidator: { get: () => ({ validateSet: () => null }) }, Teams: { export: () => exported.shift() as string, import: () => imported } } }) as unknown as Engine;
    // The import throws (no Pokemon found).
    expect(legalityOutcome(stand(["Garchomp\n"], null), GOLDEN_FORMAT, plain).round_trip_ok).toBe(false);
    // It imports to two Pokemon.
    expect(legalityOutcome(stand(["a"], [plain, plain]), GOLDEN_FORMAT, plain).round_trip_ok).toBe(false);
    // It re-exports differently.
    expect(legalityOutcome(stand(["a", "b"], [plain]), GOLDEN_FORMAT, plain)).toMatchObject({ verdict: "legal", paste: "a" });
  });
  it("finds every distinct assumed set of a corpus slice legal with a passing round trip", () => {
    const only = [`fixtures/showdown/${GOLDEN_FORMAT}/random/b00.json`, `fixtures/showdown/${GOLDEN_FORMAT}/random/b01.json`];
    const seen = new Set<string>();
    let checked = 0;
    for (const lookup of corpusLookups(context, only)) {
      if (seen.has(lookup.key)) continue;
      seen.add(lookup.key);
      const outcome = legalityOutcome(engine, GOLDEN_FORMAT, lookup.set);
      expect(outcome.verdict === "legal" && outcome.round_trip_ok).toBe(true);
      checked += 1;
    }
    expect(checked).toBeGreaterThan(5);
  });
});

describe("serveLegality", () => {
  it("answers a batch in order, a repeat identically", () => {
    const refused = sets.get("refused-species") as PokemonSet;
    const out = JSON.parse(serveLegality(engine, GOLDEN_FORMAT, request({ sets: [refused, plain, refused] }))) as { outcomes: unknown[] };
    expect(out.outcomes).toEqual([legalityOutcome(engine, GOLDEN_FORMAT, refused), legalityOutcome(engine, GOLDEN_FORMAT, plain), legalityOutcome(engine, GOLDEN_FORMAT, refused)]);
    expect(serveLegality(engine, GOLDEN_FORMAT, request())).toBe(serveLegality(engine, GOLDEN_FORMAT, request()));
  });
  it("writes canonical bytes and an empty batch is an empty answer", () => {
    expect(serveLegality(engine, GOLDEN_FORMAT, request({ sets: [] }))).toBe('{"outcomes":[]}');
    const line = serveLegality(engine, GOLDEN_FORMAT, request());
    expect(line).toBe(jcs(JSON.parse(line) as Json));
  });
  it.each([
    ["not JSON", "{", "the request is not JSON"],
    ["an array", "[]", "a request holds exactly format_id, showdown_commit and sets"],
    ["an extra key", request({ more: 1 }), "a request holds exactly format_id, showdown_commit and sets"],
    ["another format", request({ format_id: "gen9ou" }), "the format is not the service's format"],
    ["another pin", request({ showdown_commit: "0".repeat(40) }), "the pin is not the service's pin"],
    ["sets not a list", request({ sets: {} }), "sets is not a list"],
    ["a set that is not an object", request({ sets: [1] }), "a set is an object"],
    ["a set with a missing field", request({ sets: [{ ...plain, name: undefined }] }), "a set holds exactly the ten PokemonSet fields"],
    ["a set with an extra field", request({ sets: [{ ...plain, extra: 1 }] }), "a set holds exactly the ten PokemonSet fields"],
    ["a text field that is not text", request({ sets: [{ ...plain, item: 3 }] }), "a set text field is not a string"],
    ["a level that is not an integer", request({ sets: [{ ...plain, level: 50.5 }] }), "a set level is not an integer"],
    ["moves that are not strings", request({ sets: [{ ...plain, moves: [1] }] }), "a set's moves are not a list of strings"],
    ["a stat table of the wrong shape", request({ sets: [{ ...plain, evs: { hp: 0 } }] }), "a set's stat table is not the six integer stats"],
    ["a stat that is not an integer", request({ sets: [{ ...plain, ivs: { ...plain.ivs, hp: "x" } }] }), "a set's stat table is not the six integer stats"],
  ])("refuses %s with fixed words and no echo", (_n, line, words) => {
    expect(JSON.parse(serveLegality(engine, GOLDEN_FORMAT, line))).toEqual({ error: words });
  });
  it("refuses the batch, with fixed words, when the engine itself throws", () => {
    const broken = { commit: engine.commit, sim: { TeamValidator: { get: () => { throw new Error("secret engine text"); } } } } as unknown as Engine;
    const line = serveLegality(broken, GOLDEN_FORMAT, request());
    expect(JSON.parse(line)).toEqual({ error: "the engine refused the batch" });
    expect(line).not.toContain("secret");
  });
});

describe("runLegalityService", () => {
  it("answers each line in order and skips blank lines", async () => {
    const written: string[] = [];
    async function* input(): AsyncGenerator<string> {
      yield request();
      yield "";
      yield "{";
    }
    await runLegalityService(engine, GOLDEN_FORMAT, input(), (l) => written.push(l));
    expect(written.length).toBe(2);
    expect(written.every((l) => l.endsWith("\n"))).toBe(true);
    expect(JSON.parse(written[1] as string)).toEqual({ error: "the request is not JSON" });
  });
});

describe("the service process", () => {
  const script = join(import.meta.dirname, "..", "scripts", "legality-service.ts");
  const run = (args: string[], stdin: string): Promise<{ code: number | null; out: string; err: string }> =>
    new Promise((resolve) => {
      const child = spawn(process.execPath, [script, ...args], { stdio: ["pipe", "pipe", "pipe"] });
      let out = "";
      let err = "";
      child.stdout.on("data", (d: Buffer) => (out += d.toString()));
      child.stderr.on("data", (d: Buffer) => (err += d.toString()));
      child.on("close", (code) => resolve({ code, out, err }));
      child.stdin.end(stdin);
    });
  it("serves lines over stdio until stdin ends", async () => {
    const r = await run([], `${request()}\n${request()}\n`);
    expect(r.code).toBe(0);
    const lines = r.out.trim().split("\n");
    expect(lines.length).toBe(2);
    expect(lines[0]).toBe(lines[1]);
    expect(JSON.parse(lines[0] as string)).toEqual({ outcomes: [legalityOutcome(engine, GOLDEN_FORMAT, plain)] });
  }, 60_000);
  it("takes only --format <id> and refuses any other argument", async () => {
    expect((await run(["--bogus"], "")).code).toBe(2);
    expect((await run(["--format"], "")).code).toBe(2);
    expect((await run(["--format", GOLDEN_FORMAT], request() + "\n")).code).toBe(0);
  }, 60_000);
});

describe("the measurement tool", () => {
  it("counts lookups, distinct keys, misses and decisions as the ADR section 5 table does", () => {
    const l = (channel: string, request: number, key: string, status_round = false) => ({ channel, request, key, set: plain, status_round });
    const counts = missCounts([l("a", 1, "k1"), l("a", 1, "k2", true), l("a", 2, "k1"), l("b", 1, "k1"), l("b", 1, "k3")]);
    expect(counts).toEqual({ lookups: 5, distinct: 3, misses: 3, decisions: 3, decisions_with_miss: 2, status_rounds: 1 });
    expect(missCounts([])).toEqual({ lookups: 0, distinct: 0, misses: 0, decisions: 0, decisions_with_miss: 0, status_rounds: 0 });
  });
  it("lists one prewarm set per roster entry and ability, all distinct keys, within the ADR's bound", () => {
    const list = prewarmSets(context);
    const want = context.vocabulary.roster.reduce((n, e) => n + e.abilities.length, 0);
    expect(list.length).toBe(want);
    expect(list.length).toBeLessThanOrEqual(1146);
    expect(new Set(list.map((s) => legalityKey(GOLDEN_FORMAT, engine.commit, s))).size).toBe(list.length);
  });
});
