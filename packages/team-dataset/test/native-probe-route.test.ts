// The ledger-aware native probe router (M-B item PA of #1539): admitted entities go native, unadmitted ones never reach the native
// backend, an abstention falls back to the pinned probe, equal queries are asked once, a null ledger routes everything to the pinned
// probe, and the rows are byte-equal to the pinned-only rows. The native backend is a stand-in here (no binary).
import { execFileSync } from "node:child_process";
import { readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { addItem, AdmissionError, admissionHash, admissionLines, type BackendAdmission, buildLedger, freshSeed, MIN_FRESH_ITEMS, N_EXERCISED, newTally } from "@areneon/differential";
import { ACTIVE_FORMAT, batchRunnerOf, GOLDEN_FORMAT, loadEngine, mechanicsQueryHash, NativeAbstain, nativeLedgerPath, type NativeProbeBackend, type ParsedMechanicsQuery, readMechanicsQuery, type Settled } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { harnessConfigs } from "../src/differential-mechanics.ts";
import { nativeProbeRoute, readProbeLedger, refusalReason } from "../src/native-probe-route.ts";

const engine = loadEngine();
const configs = harnessConfigs(engine).sets["probe-damage/2"];
const SPECIES = { garchomp: "Garchomp @ Life Orb\nAbility: Rough Skin\nLevel: 50\n- Earthquake", pikachu: "Pikachu @ Light Ball\nAbility: Static\nLevel: 50\n- Thunderbolt", incineroar: "Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\n- Fake Out", garchompWide: "Garchomp @ Life Orb\nAbility: Rough Skin\nLevel: 50\nEVs: 4 HP\n- Earthquake" };
const stats = (set: string): ParsedMechanicsQuery => readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: { kind: "stats", set } });
const garchomp = stats(SPECIES.garchomp);
const pikachu = stats(SPECIES.pikachu);
const incineroar = stats(SPECIES.incineroar);

/** A ledger over the stats kind: garchomp and incineroar are admitted (N exercising fresh items), pikachu is present in one item short of N. */
const BACKEND = { kind: "native-probe", backend_format: 1, backend_commit: "b".repeat(40) };
function ledgerOf(commit: string = engine.commit, backend: { kind: string; backend_format: number; backend_commit: string } = BACKEND, level: BackendAdmission["level"] = "mechanics-query"): BackendAdmission {
  const spec = { id: "fresh-x", kind: "fresh" as const, seed: freshSeed(backend), pool: "9".repeat(64) };
  const tally = newTally(level === "battle-step" ? { ...spec, battles: 20_000 } : spec);
  const groups = [
    { count: N_EXERCISED, entities: ["kind:stats", "species:garchomp"] },
    { count: N_EXERCISED, entities: ["kind:stats", "species:incineroar"] },
    { count: N_EXERCISED - 1, entities: ["kind:stats", "species:pikachu"] },
    { count: MIN_FRESH_ITEMS["mechanics-query"] - 3 * N_EXERCISED + 1, entities: ["filler:item"] },
  ];
  for (const group of groups) {
    for (let k = 0; k < group.count; k++) {
      const position = tally.items;
      const entities = [...group.entities].sort();
      addItem(tally, { position, key: String(position), entities, exercised: entities, difference: null });
    }
  }
  return buildLedger({ level, backend, showdown_commit: commit, tallies: [tally], ...(level === "battle-step" ? { tier: "provisional" as const, audits: ["1", "2", "3"].map((c) => c.repeat(64)) } : {}) });
}
const LEDGER = ledgerOf();

const tag = (name: string): Settled => ({ ok: true, result: { kind: "tag", name } as never });
const nameOf = (s: Settled): string => (s.ok ? (s.result as unknown as { name: string }).name : "refused");

/** A native stand-in that notes what it was asked; `abstain` names the queries it does not answer. */
const closed = { n: 0 };
function fakeNative(abstain: ParsedMechanicsQuery[] = []): { backend: NativeProbeBackend; asked: string[] } {
  const asked: string[] = [];
  const abstained = new Set(abstain.map(mechanicsQueryHash));
  const backend = {
    backend_format: 1,
    backend_commit: "b".repeat(40),
    counts: { frames: 7, restarts: 2 },
    close: () => void (closed.n += 1),
    run: (batch: readonly ParsedMechanicsQuery[]): Settled[] =>
      batch.map((q): Settled => {
        asked.push(mechanicsQueryHash(q));
        return abstained.has(mechanicsQueryHash(q)) ? { ok: false, error: new NativeAbstain("move:x", "left to the probe") } : tag("native");
      }),
  } as unknown as NativeProbeBackend;
  return { backend, asked };
}
/** The configs with a pinned probe that answers `pinned` and notes what it was asked. */
function pinnedConfigs(): { configs: typeof configs; asked: string[] } {
  const asked: string[] = [];
  return { asked, configs: { ...configs, probe: (_context, q) => (asked.push(mechanicsQueryHash(q)), { result: { kind: "tag", name: "pinned" } as never } as never) } };
}

describe("the ledger", () => {
  const native = fakeNative().backend;
  const text = admissionLines(LEDGER);
  const refused = (ledger: BackendAdmission, pattern: RegExp, hash?: string) => expect(() => readProbeLedger(admissionLines(ledger), engine, native, hash === undefined ? {} : { admission_hash: hash })).toThrow(pattern);

  it("is read through readAdmissionLines for the live backend and a malformed one is refused", () => {
    expect(readProbeLedger(text, engine, native, { admission_hash: admissionHash(LEDGER) })).toEqual(LEDGER);
    expect(() => readProbeLedger("not lines", engine, native)).toThrow(AdmissionError);
  });
  it("is refused for another kind, level, format, commit or hash", () => {
    refused(ledgerOf(engine.commit, { ...BACKEND, kind: "native-battle" }), /native-battle backend/);
    refused(ledgerOf(engine.commit, BACKEND, "battle-step"), /level battle-step/);
    refused(ledgerOf(engine.commit, { ...BACKEND, backend_format: 2 }), /backend format/);
    refused(ledgerOf(engine.commit, { ...BACKEND, backend_commit: "c".repeat(40) }), /backend commit/);
    refused(LEDGER, /admission_hash differs/, "0".repeat(64));
  });
});

describe("nativeProbeRoute", () => {
  it("sends the queries whose entities are all admitted to the native probe and the rest to the pinned probe", () => {
    const native = fakeNative();
    const pinned = pinnedConfigs();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    const { batch } = route.probe_batch(engine, pinned.configs);
    expect(batch([garchomp, pikachu, incineroar]).map(nameOf)).toEqual(["native", "pinned", "native"]);
    expect(native.asked).toEqual([mechanicsQueryHash(garchomp), mechanicsQueryHash(incineroar)]);
    expect(pinned.asked).toEqual([mechanicsQueryHash(pikachu)]);
    expect(route.summary()).toEqual({
      native: 2,
      ledger_routed: 1,
      abstained: 0,
      queries: 3,
      distinct: 3,
      by_kind: { stats: { native: 2, ledger_routed: 1, abstained: 0 } },
      by_reason: { "ledger:species:pikachu": 1 },
      frames: 7,
      restarts: 2,
    });
  });

  it("never lets an unadmitted entity reach the native probe (negative control: plant one among admitted queries)", () => {
    const native = fakeNative();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    const { batch } = route.probe_batch(engine, pinnedConfigs().configs);
    batch([garchomp, pikachu, stats(SPECIES.garchompWide), pikachu]);
    expect(native.asked).not.toContain(mechanicsQueryHash(pikachu));
    // The control bites: with the pikachu entity admitted the very same query reaches the native probe.
    const permissive = fakeNative();
    const open = nativeProbeRoute({ native: permissive.backend, ledger: ledgerOpen() });
    open.probe_batch(engine, pinnedConfigs().configs).batch([pikachu]);
    expect(permissive.asked).toEqual([mechanicsQueryHash(pikachu)]);
  });

  it("falls back to the pinned probe on an abstention and counts it with the entity the layer named", () => {
    const native = fakeNative([incineroar]);
    const pinned = pinnedConfigs();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    const settled = route.probe_batch(engine, pinned.configs).batch([garchomp, incineroar]);
    expect(settled.map(nameOf)).toEqual(["native", "pinned"]);
    expect(pinned.asked).toEqual([mechanicsQueryHash(incineroar)]);
    expect(route.summary()).toMatchObject({ native: 1, ledger_routed: 0, abstained: 1, by_kind: { stats: { native: 1, ledger_routed: 0, abstained: 1 } }, by_reason: { "abstained:move:x": 1 } });
  });

  it("asks equal queries once and gives them one outcome", () => {
    const native = fakeNative();
    const pinned = pinnedConfigs();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    const settled = route.probe_batch(engine, pinned.configs).batch([garchomp, pikachu, garchomp, pikachu, stats(SPECIES.garchomp)]);
    expect(native.asked).toHaveLength(1);
    expect(pinned.asked).toHaveLength(1);
    expect(settled[0]).toBe(settled[2]);
    expect(settled[0]).toBe(settled[4]);
    expect(settled[1]).toBe(settled[3]);
    expect(route.summary()).toMatchObject({ queries: 5, distinct: 2, native: 1, ledger_routed: 1 });
  });

  it("routes everything to the pinned probe on a null or an absent ledger", () => {
    for (const options of [{ ledger: null }, {}]) {
      const native = fakeNative();
      const pinned = pinnedConfigs();
      const route = nativeProbeRoute({ native: native.backend, ...options });
      expect(route.probe_batch(engine, pinned.configs).batch([garchomp, pikachu]).map(nameOf)).toEqual(["pinned", "pinned"]);
      expect(native.asked).toEqual([]);
      expect(route.summary()).toMatchObject({ native: 0, ledger_routed: 2, by_reason: { "ledger:kind:stats": 2 } });
    }
  });

  it("answers an empty batch and adds its counts up across waves", () => {
    const native = fakeNative();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    const { batch } = route.probe_batch(engine, pinnedConfigs().configs);
    expect(batch([])).toEqual([]);
    batch([garchomp]);
    route.probe_batch(engine, pinnedConfigs().configs).batch([garchomp]);
    expect(route.summary()).toMatchObject({ queries: 2, distinct: 2, native: 2 });
  });

  it("gives rows byte-equal to the pinned-only rows (a native stand-in that answers as the pinned probe does)", () => {
    const reference = batchRunnerOf(engine, configs).batch;
    const queries = [garchomp, pikachu, incineroar, garchomp, stats(SPECIES.garchompWide)];
    const pinnedOnly = reference(queries);
    const answering: NativeProbeBackend = { run: (batch: readonly ParsedMechanicsQuery[]) => reference(batch) } as unknown as NativeProbeBackend;
    for (const ledger of [LEDGER, null]) {
      const routed = nativeProbeRoute({ native: answering, ledger }).probe_batch(engine, configs).batch(queries);
      expect(JSON.stringify(routed)).toBe(JSON.stringify(pinnedOnly));
    }
  });

  it("routes a query whose entities cannot be read to the pinned probe", () => {
    const native = fakeNative();
    const pinned = pinnedConfigs();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    const broken = stats("Level: 50");
    expect(route.probe_batch(engine, pinned.configs).batch([broken, garchomp]).map(nameOf)).toEqual(["pinned", "native"]);
    expect(native.asked).toEqual([mechanicsQueryHash(garchomp)]);
    expect(route.summary().by_reason).toEqual({ "ledger:undescribable": 1 });
  });

  it("drains a wave's counts while the summary stays cumulative, reports the backend's frames and restarts, and closes it", () => {
    const native = fakeNative();
    const route = nativeProbeRoute({ native: native.backend, ledger: LEDGER });
    route.probe_batch(engine, pinnedConfigs().configs).batch([garchomp, pikachu]);
    expect(route.drain()).toMatchObject({ queries: 2, native: 1, ledger_routed: 1, by_reason: { "ledger:species:pikachu": 1 } });
    expect(route.drain()).toEqual({ native: 0, ledger_routed: 0, abstained: 0, queries: 0, distinct: 0, by_kind: {}, by_reason: {} });
    route.probe_batch(engine, pinnedConfigs().configs).batch([garchomp]);
    expect(route.drain()).toMatchObject({ queries: 1, native: 1, ledger_routed: 0 });
    expect(route.summary()).toMatchObject({ queries: 3, native: 2, ledger_routed: 1, frames: 7, restarts: 2 });
    const before = closed.n;
    route.close();
    expect(closed.n).toBe(before + 1);
  });

  it("names the refusal of each kind", () => {
    expect(refusalReason({ entity: "move:x" })).toBe("ledger:move:x");
    expect(refusalReason({ pair: ["a:b", "c:d"] })).toBe("ledger:a:b|c:d");
    expect(refusalReason({ kinds: 2 })).toBe("ledger:kinds=2");
  });
});

/** The same ledger with pikachu admitted too. */
function ledgerOpen(): BackendAdmission {
  const backend = { kind: "native-probe", backend_format: 1, backend_commit: "b".repeat(40) };
  const tally = newTally({ id: "fresh-x", kind: "fresh", seed: freshSeed(backend), pool: "9".repeat(64) });
  const groups = [
    { count: N_EXERCISED, entities: ["kind:stats", "species:garchomp"] },
    { count: N_EXERCISED, entities: ["kind:stats", "species:pikachu"] },
    { count: MIN_FRESH_ITEMS["mechanics-query"] - 2 * N_EXERCISED, entities: ["filler:item"] },
  ];
  for (const group of groups) {
    for (let k = 0; k < group.count; k++) {
      const position = tally.items;
      const entities = [...group.entities].sort();
      addItem(tally, { position, key: String(position), entities, exercised: entities, difference: null });
    }
  }
  return buildLedger({ level: "mechanics-query", backend, showdown_commit: engine.commit, tallies: [tally] });
}

describe("the committed probe ledger", () => {
  it("reads at the live pin (#1636), is refused at the one before, and routes to the native probe a query it admits", () => {
    const text = readFileSync(fileURLToPath(new URL(`../../../${nativeLedgerPath(ACTIVE_FORMAT, "probe-ledger")}`, import.meta.url)), "utf8");
    const { backend: identity } = (JSON.parse(text.slice(0, text.indexOf("\n"))) as { header: { backend: { backend_format: number; backend_commit: string }; showdown_commit: string } }).header;
    expect(() => readProbeLedger(text, { commit: "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b" }, identity)).toThrow("another pinned engine");
    const ledger = readProbeLedger(text, engine, identity);
    expect(ledger.backend.kind).toBe("native-probe");
    const native = fakeNative();
    const route = nativeProbeRoute({ native: native.backend, ledger });
    route.probe_batch(engine, pinnedConfigs().configs).batch([garchomp, pikachu, incineroar]);
    expect(route.summary().distinct).toBe(3);
    expect(route.summary().native + route.summary().ledger_routed).toBe(3);
  }, 60_000);
});

describe("isolation: no evaluation, progress, search, sealed or admission path imports the router", () => {
  const root = fileURLToPath(new URL("../../../", import.meta.url));
  const reaches = (source: string): boolean => /(?:\bfrom\s*|\bimport\s*\(\s*|\brequire\s*\(\s*)["'][^"']*native-probe-route[^"']*["']/.test(source) || /\bnativeProbeRoute\b/.test(source);
  const tracked = (): string[] => execFileSync("git", ["ls-files", "-z", "--", "packages", "scripts", "ml", "services", "crates"], { cwd: root, encoding: "utf8" }).split("\0").filter((f) => /\.(ts|js|mjs|cjs)$/.test(f) && !f.includes("node_modules"));
  // The router, its test, the reader of its ledger for a run's workers (held to that below), the composition root that wires it (`native-run.ts`, the native runner of play-generation) and the tests of that wiring: by exact path.
  const ALLOWED = (f: string): boolean => /^packages\/team-dataset\/(src\/native-probe-route\.ts|src\/native-run\.ts|src\/native-features-config\.ts|test\/native-probe-route\.test\.ts|test\/native-probe-wiring\.test\.ts)$/.test(f);

  it("is imported by no source but its own file and test and the composition root that wires it (native-run.ts)", () => {
    const found = tracked().filter((f) => !ALLOWED(f) && statSync(join(root, f), { throwIfNoEntry: false })?.isFile() === true && reaches(readFileSync(join(root, f), "utf8")));
    expect(found).toEqual([]);
  });

  it("the workers' features configuration takes only the ledger's reader, and nothing but training play imports it", () => {
    expect(readFileSync(join(root, "packages/team-dataset/src/native-features-config.ts"), "utf8")).not.toMatch(/\bnativeProbeRoute\b/);
    const importers = tracked().filter((f) => !f.includes("/test/") && statSync(join(root, f), { throwIfNoEntry: false })?.isFile() === true && /["'][^"']*\/native-features-config\.ts["']/.test(readFileSync(join(root, f), "utf8")));
    expect(importers.sort()).toEqual(["packages/team-dataset/scripts/native-features-config.ts", "packages/team-dataset/src/native-run.ts"]);
  });

  it("the scan flags every way in and passes an unrelated import", () => {
    expect(reaches('import { x } from "../src/native-probe-route.ts";')).toBe(true);
    expect(reaches('const m = await import("./native-probe-route.ts");')).toBe(true);
    expect(reaches("const r = nativeProbeRoute({ native });")).toBe(true);
    expect(reaches('import { x } from "../src/native-probe-backend.ts";')).toBe(false);
  });
});
