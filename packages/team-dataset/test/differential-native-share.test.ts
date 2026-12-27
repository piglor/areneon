// The share of a feature set's probe queries a ledger admits: counted over the committed random corpus, and each refusal sorted by what
// the ledger lacks. The gaps are planted in the committed ledger, so the tests do not depend on what the live one happens to lack.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { type BackendAdmission, N_PAIR, readAdmissionLines, readBackendAdmission } from "@areneon/differential";
import { ACTIVE_FORMAT, loadEngine, PINNED_NINJASK_COMMIT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { COMMITTED_CORPORA, corpusBattles, harnessConfigs } from "../src/differential-mechanics.ts";
import { measureShare, shortfall } from "../src/differential-native-share.ts";

const engine = loadEngine();
const FILE = fileURLToPath(new URL(`../../../config/backends/${ACTIVE_FORMAT}.native-probe.admission.${engine.commit.slice(0, 8)}-${PINNED_NINJASK_COMMIT.slice(0, 8)}.jsonl`, import.meta.url));
const ledger = readAdmissionLines(readFileSync(FILE, "utf8"), { showdown_commit: engine.commit });

/** The ledger with its two first pairs of `among` refused: one exercised together too rarely, one never. */
function withPairGaps(among: ReadonlySet<string>): { gaps: BackendAdmission; few: string[]; none: string[] } {
  const [few, none] = ledger.pairs.filter((p) => among.has(p.a) && among.has(p.b) && !p.a.startsWith("kind:") && !p.b.startsWith("kind:"));
  if (few === undefined || none === undefined) throw new Error("the ledger lists too few pairs");
  const refused = (p: typeof few, n: number): typeof few => ({ ...p, admitted: false, co_exercised: n, co_equal: n });
  const pairs = ledger.pairs.map((p) => (p === few ? refused(p, N_PAIR - 1) : p === none ? refused(p, 0) : p));
  return { gaps: readBackendAdmission({ ...ledger, pairs }, { showdown_commit: engine.commit }), few: [few.a, few.b], none: [none.a, none.b] };
}

/** The ledger as it would be had the fresh corpus exercised none of `out`. */
function withoutEntities(out: ReadonlySet<string>): BackendAdmission {
  const fresh = ledger.corpora.find((c) => c.kind === "fresh")?.id;
  const entities = ledger.entities.map((e) => (out.has(e.id) ? { ...e, admitted: false, kinds: [], counts: e.counts.map((c) => (c.corpus === fresh ? { ...c, exercised: 0, equal: 0 } : c)) } : e));
  return readBackendAdmission({ ...ledger, entities, pairs: ledger.pairs.filter((p) => !out.has(p.a) && !out.has(p.b)) }, { showdown_commit: engine.commit });
}

describe("what a ledger lacks to serve a query", () => {
  const damage = (e: (typeof ledger.entities)[number]): number => e.kinds.find((k) => k.kind === "kind:damage")?.co_exercised ?? 0;
  const served = new Set(ledger.entities.filter((e) => e.admitted && damage(e) >= N_PAIR).map((e) => e.id));
  const { gaps, few, none } = withPairGaps(served);
  const lacks = shortfall(gaps);

  it("sorts a refusal by the entity, the kind and the pairs", () => {
    const one = [...served].find((id) => id.startsWith("species:")) as string;
    expect(lacks(["kind:damage", one])).toBeNull();
    expect(lacks(["kind:damage", one, ledger.entities.find((e) => !e.admitted)?.id as string])).toBe("entity");
    expect(lacks([one])).toBe("kind"); // no kind at all
    const rare = ledger.entities.find((e) => e.admitted && !e.id.startsWith("kind:") && damage(e) < N_PAIR);
    expect(lacks(["kind:damage", rare?.id as string])).toBe("kind");
    expect(lacks(["kind:damage", ...few])).toBe("pair_few");
    expect(lacks(["kind:damage", ...none])).toBe("pair_none");
    expect(shortfall(ledger)(["kind:damage", ...few])).toBeNull(); // the gap is the planted one
  });
});

describe("the share on the committed random corpus", () => {
  it("counts every query once per game and seat, and each refusal under one cause", () => {
    const battles = corpusBattles((COMMITTED_CORPORA[0] as { dir: string }).dir, 2);
    // Moves of the battles are taken out of the ledger, so there are refusals to count.
    const moves = new Set(battles.flatMap((b) => [...JSON.stringify(b.channels.p1.lines).matchAll(/\|move\|[^|]*\|([^|]*)\|/g)].map((m) => `move:${(m[1] as string).toLowerCase().replace(/[^a-z0-9]/g, "")}`)));
    const out = new Set(ledger.entities.filter((e) => e.admitted && moves.has(e.id)).map((e) => e.id).slice(0, 6));
    const report = measureShare(engine, harnessConfigs(engine, ACTIVE_FORMAT), withoutEntities(out), battles, "probe-damage/1", 1);
    const kinds = Object.values(report.by_kind);
    expect(Object.keys(report.by_kind).sort()).toEqual(["damage", "stats"]);
    expect(report.decisions).toBeGreaterThan(0);
    expect(kinds.reduce((sum, k) => sum + k.asked, 0)).toBe(report.asked);
    expect(kinds.reduce((sum, k) => sum + k.admitted, 0)).toBe(report.admitted);
    expect(Object.values(report.refused_by).reduce((sum, n) => sum + n, 0)).toBe(report.asked - report.admitted);
    expect(report.admitted).toBeGreaterThan(0);
    expect(report.admitted).toBeLessThan(report.asked);
    expect(report.decisions_all_admitted).toBeLessThan(report.decisions);
    // Only as many reasons as asked for, though there are more.
    expect(Object.keys(report.top_reasons).length).toBe(1);
    expect(report.asked - report.admitted).toBeGreaterThan(Object.values(report.top_reasons)[0] as number);
    // The same battle twice asks everything again.
    const twice = measureShare(engine, harnessConfigs(engine, ACTIVE_FORMAT), ledger, [battles[0], battles[0]] as typeof battles, "probe-damage/1");
    expect(twice.repeated_across_battles * 2).toBe(twice.asked);
    // `/2` asks what `/1` asks and more, the turn order included.
    const wider = measureShare(engine, harnessConfigs(engine, ACTIVE_FORMAT), ledger, battles.slice(0, 1), "probe-damage/2");
    expect(wider.asked).toBeGreaterThan(twice.asked / 2);
    expect(Object.keys(wider.by_kind)).toContain("speed_order");
  }, 120_000);

  it("counts a request the builder refuses as unfeatured", () => {
    const [battle] = corpusBattles((COMMITTED_CORPORA[0] as { dir: string }).dir, 1);
    const lines = battle?.channels.p1.lines as string[];
    const at = lines.findIndex((line) => line.startsWith("|turn|1"));
    // A line the reader cannot take before the first move request makes the state untrustworthy.
    const broken = [...lines.slice(0, at), "|switch|p2a", ...lines.slice(at)];
    const report = measureShare(engine, harnessConfigs(engine, ACTIVE_FORMAT), ledger, [{ ...battle, channels: { ...battle?.channels, p1: { ...battle?.channels.p1, lines: broken } } }] as never, "probe-damage/1");
    expect(report.unfeatured).toBeGreaterThan(0);
  }, 120_000);
});
