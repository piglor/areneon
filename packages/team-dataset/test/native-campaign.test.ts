// The native campaign's compact battle form, its equivalence with the harness's own corpus run, and the ledger built from it.
import { mkdtempSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { freshSeed, tallyHash } from "@areneon/differential";
import { addBattles, type BattleBackend, type BattleStepOutput, type BattleTrace, newBattleCorpus, readBattleTrace, readInteractionClasses } from "@areneon/differential/battle";
import { NATIVE_BATTLE_FORMAT, recordedBattleBackend } from "@areneon/native-engine-bridge";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { beforeAll, describe, expect, it } from "vitest";
import { ACTIVE_FORMAT, loadEngine } from "@areneon/showdown-bridge";
import { poolHash } from "../src/differential-battle.ts";
import { armPool } from "../src/native-engine-arm-cli.ts";
import { addCampaignBattle, AUDIT_FILES, battleVerifier, expectedBattle, ledgerCounts, auditHashes, campaignBattle, campaignItems, campaignLedger, ledgerTier, CampaignError, type CampaignBattle, type CampaignSource, campaignSeed, comparedSteps, shownSpeciesHash } from "../src/native-campaign.ts";

const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));
const classes = readInteractionClasses(JSON.parse(readFileSync(root("config/differential/battle-interaction-classes.v1.json"), "utf8")));
const trace = (name: string, id: string): BattleTrace => ({ ...readBattleTrace(JSON.parse(readFileSync(root(`fixtures/contracts/v1/battle-trace/valid/${name}.json`), "utf8"))), battle_id: id });
const COMMIT = "c".repeat(40);
const SOURCE: CampaignSource = { fork_commit: COMMIT, pool_hash: "9".repeat(64), format_id: ACTIVE_FORMAT, max_turns: 100 };
const PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa";

const echo = (t: BattleTrace): BattleStepOutput[] =>
  t.steps.map((s, k) => {
    const last = k === t.steps.length - 1;
    return { channels: structuredClone(s.channels), requests: structuredClone(s.requests), draws: structuredClone(s.draws), ended: last, winner: last ? t.outcome.winner : null, turns: last ? t.outcome.turns : 0, state_sha256: s.state_sha256 };
  });
const backendOf = (t: BattleTrace, change?: (o: BattleStepOutput[]) => void): BattleBackend => {
  const out = echo(t);
  change?.(out);
  return recordedBattleBackend(new Map([[t.battle_id, out]]), { backend_commit: COMMIT });
};

describe("the campaign seed", () => {
  it("is the fresh seed of the native battle backend version", () => {
    expect(campaignSeed({ backend_commit: COMMIT })).toBe(freshSeed({ backend_commit: COMMIT, backend_format: NATIVE_BATTLE_FORMAT }));
    expect(campaignSeed({ backend_commit: "d".repeat(40) })).not.toBe(campaignSeed({ backend_commit: COMMIT }));
  });
});

describe("one battle", () => {
  it("is kept compactly, with no difference when both modes agree", () => {
    const t = trace("minimal", "fresh/x/0");
    const b = campaignBattle(SOURCE, 0, t, classes, backendOf(t), backendOf(t), 12.4);
    expect(b).toMatchObject({ index: 0, battle_id: "fresh/x/0", seed: t.seed, steps: 2, difference: null, ms: { record: 12 } });
    expect(b.base).toEqual([...b.base].sort());
    expect(b.exercised).toHaveLength(2);
    expect(b.classes).toHaveLength(2);
    expect(comparedSteps(b)).toBe(2);
  });
  it("reads the exercised species with exactly the shown-species table its source names, or with none when it names none", () => {
    const t = trace("minimal", "fresh/x/0");
    const table = { shown_as: { greninjabond: "greninja" } };
    const named = { ...SOURCE, shown_species: shownSpeciesHash(table) };
    expect(campaignBattle(named, 0, t, classes, backendOf(t), backendOf(t), 0, table).source.shown_species).toBe(shownSpeciesHash(table));
    expect(() => campaignBattle(named, 0, t, classes, backendOf(t), backendOf(t), 0)).toThrow(CampaignError);
    expect(() => campaignBattle(named, 0, t, classes, backendOf(t), backendOf(t), 0, { shown_as: {} })).toThrow("not the one the corpus names");
    expect(() => campaignBattle(SOURCE, 0, t, classes, backendOf(t), backendOf(t), 0, table)).toThrow("not the one the corpus names");
  });
  it("keeps the earlier of the two modes' first differences and says which mode it was", () => {
    const t = trace("minimal", "fresh/x/1");
    const dropStart = (o: BattleStepOutput[]) => void ((o[0] as BattleStepOutput).draws = []);
    const dropEnd = (o: BattleStepOutput[]) => void ((o[1] as BattleStepOutput).turns += 1);
    const natural = campaignBattle(SOURCE, 1, t, classes, backendOf(t, dropEnd), backendOf(t), 0);
    expect(natural.difference).toMatchObject({ mode: "natural", kind: "outcome", step: 1 });
    expect(comparedSteps(natural)).toBe(2);
    const forced = campaignBattle(SOURCE, 1, t, classes, backendOf(t, dropEnd), backendOf(t, dropStart), 0);
    expect(forced.difference).toMatchObject({ mode: "forced", kind: "draws", step: 0 });
    expect(comparedSteps(forced)).toBe(1);
    const both = campaignBattle(SOURCE, 1, t, classes, backendOf(t, dropStart), backendOf(t, dropEnd), 0);
    expect(both.difference).toMatchObject({ mode: "natural", step: 0 });
    const forcedOnly = campaignBattle(SOURCE, 1, t, classes, backendOf(t), backendOf(t, dropEnd), 0);
    expect(forcedOnly.difference).toMatchObject({ mode: "forced", kind: "outcome" });
  });
});

describe("the compact form is the harness's own corpus run", () => {
  it("gives the same tally, class counts and differences as addBattles, equal and differing", () => {
    for (const name of ["minimal", "forced-tie"]) {
      for (const bend of [undefined, (o: BattleStepOutput[]) => void ((o[0] as BattleStepOutput).draws = [])]) {
        const t = trace(name, `fresh/${name}`);
        const spec = { id: "fresh-x", kind: "regression" as const, seed: "a".repeat(64), pool: "b".repeat(64) };
        const reference = newBattleCorpus(spec, classes);
        addBattles(reference, classes, backendOf(t, bend), [t], 1);
        const mine = newBattleCorpus(spec, classes);
        addCampaignBattle(mine, campaignBattle(SOURCE, 0, t, classes, backendOf(t, bend), backendOf(t, bend), 0));
        expect(tallyHash(mine.tally)).toBe(tallyHash(reference.tally));
        expect([...mine.classes]).toEqual([...reference.classes]);
        expect(mine.differences.map((d) => [d.kind, d.step, d.seat, d.where])).toEqual(reference.differences.map((d) => [d.kind, d.step, d.seat, d.where]));
        expect([mine.battles, mine.steps, mine.unreached]).toEqual([reference.battles, reference.steps, reference.unreached]);
      }
    }
  });
  it("refuses a step that shows a class the classes file does not have", () => {
    const t = trace("minimal", "fresh/x");
    const b = campaignBattle(SOURCE, 0, t, classes, backendOf(t), backendOf(t), 0);
    b.classes[0] = ["no-such-class"];
    expect(() => addCampaignBattle(newBattleCorpus({ id: "r", kind: "regression", seed: "a".repeat(64), pool: "b".repeat(64) }, classes), b)).toThrow(CampaignError);
  });
  it("numbers items from the corpus's next position, with entities growing by what each step exercised", () => {
    const b: CampaignBattle = { source: SOURCE, index: 0, battle_id: "x", seed: "s", team_hashes: { p1: "1".repeat(64), p2: "2".repeat(64) }, steps: 3, base: ["species:a"], exercised: [["move:x"], [], ["move:y"]], classes: [[], [], []], difference: null, ms: { record: 0, natural: 0, forced: 0 } };
    const items = campaignItems(b, 10);
    expect(items.map((i) => i.position)).toEqual([10, 11, 12]);
    expect(items.map((i) => i.entities)).toEqual([["move:x", "species:a"], ["move:x", "species:a"], ["move:x", "move:y", "species:a"]]);
    expect(new Set(items.map((i) => i.key)).size).toBe(3);
  });
});

describe("the campaign ledger", () => {
  const fake = (index: number, over: Partial<CampaignBattle> = {}): CampaignBattle => ({
    source: SOURCE,
    index,
    battle_id: `fresh/${index}`,
    seed: `sodium,${String(index).padStart(32, "0")}`,
    team_hashes: { p1: "1".repeat(64), p2: "2".repeat(64) },
    steps: 10,
    base: ["species:a", "move:m"],
    exercised: Array.from({ length: 10 }, () => ["move:m", "species:a"]),
    classes: Array.from({ length: 10 }, () => []),
    difference: null,
    ms: { record: 1, natural: 1, forced: 1 },
    ...over,
  });
  const backend = { kind: "native-battle", backend_format: NATIVE_BATTLE_FORMAT, backend_commit: COMMIT };
  const audits = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
  const input = (fresh: CampaignBattle[], battles = 20_000, verify: (b: CampaignBattle) => void = () => undefined) => ({ backend, showdown_commit: PIN, fresh, battles, pool_hash: "9".repeat(64), classes, audits, verify });

  it("admits what 20,000 equal fresh battles exercise, whatever order the shards came in, and states the native share", () => {
    const all = Array.from({ length: 20_000 }, (_, i) => fake(i));
    const { ledger, corpus, native_share_ppm } = campaignLedger(input([...all].reverse()));
    expect(ledger).toMatchObject({ level: "battle-step", tier: "provisional", audits });
    expect(ledger.corpora[0]).toMatchObject({ kind: "fresh", battles: 20_000, items: 200_000 });
    expect(ledger.entities.find((e) => e.id === "move:m")?.admitted).toBe(true);
    expect(corpus.differences).toEqual([]);
    expect(native_share_ppm).toBe(1_000_000);
    expect(campaignLedger(input(all)).ledger).toEqual(ledger);
    expect(ledgerCounts(ledger)).toEqual({ entities: { listed: 2, admitted: 2, by_kind: { move: 1, species: 1 } }, pairs: { listed: 1, admitted: 1 }, revoked: 0 });
  }, 120_000);
  it("names the tier full only when the battles, the classes, the audits and a learned pair all hold", () => {
    const pair = `policy:${"a".repeat(64)}`;
    const mix = ["pending-first", pair, "random-legal", "uniform-all"];
    const ok = { battles: 200_000, classes: new Map([["a", { tagged: 200, equal: 200 }]]), audits, actor_mix: mix, check_met: true };
    expect(ledgerTier(ok)).toBe("full");
    expect(ledgerTier({ ...ok, battles: 199_999 })).toBe("provisional");
    expect(ledgerTier({ ...ok, classes: new Map([["a", { tagged: 200, equal: 200 }], ["b", { tagged: 199, equal: 199 }]]) })).toBe("provisional");
    expect(ledgerTier({ ...ok, classes: new Map([["a", { tagged: 300, equal: 299 }]]) })).toBe("provisional");
    expect(ledgerTier({ ...ok, audits: audits.slice(1) })).toBe("provisional");
    expect(ledgerTier({ ...ok, audits: [...audits, "4".repeat(64)] })).toBe("provisional");
    expect(ledgerTier({ ...ok, actor_mix: ["uniform-all"] })).toBe("provisional");
    expect(ledgerTier({ ...ok, actor_mix: undefined })).toBe("provisional");
    // the floors of the native check rule, the pair's own tests among them: not met and not shown are the same
    expect(ledgerTier({ ...ok, check_met: false })).toBe("provisional");
    expect(ledgerTier({ ...ok, check_met: undefined })).toBe("provisional");
  });
  it("names no exception on a ledger that is not full", () => {
    const pair_exception = { policy_id: `policy:${"a".repeat(64)}`, test: "t3_distance_ppm", needed_ppm: 2, found_ppm: 1, rule_sha256: "5".repeat(64), decision: "ADR-000 E1.1" } as const;
    const { ledger } = campaignLedger({ ...input(Array.from({ length: 6 }, (_, i) => fake(i)), 6), check_met: true, pair_exception });
    expect(ledger.tier).toBe("provisional");
    expect(ledger).not.toHaveProperty("pair_exception");
  });
  it("names the exception on a full ledger", () => {
    const pair = `policy:${"a".repeat(64)}`;
    const pair_exception = { policy_id: pair, test: "t3_distance_ppm", needed_ppm: 2, found_ppm: 1, rule_sha256: "5".repeat(64), decision: "ADR-000 E1.1" } as const;
    const full = { ...input(Array.from({ length: 200_000 }, (_, i) => (i < 40 ? fake(i, { classes: Array.from({ length: 10 }, () => classes.classes.map((c) => c.id)) }) : fake(i))), 200_000), actor_mix: [pair, "uniform-all"], check_met: true };
    const { ledger } = campaignLedger({ ...full, pair_exception });
    expect(ledger.tier).toBe("full");
    expect(ledger.pair_exception).toEqual(pair_exception);
  }, 120_000);
  it("carries the actors' ids in the fresh corpus and refuses an empty actor mix", () => {
    const pair = `policy:${"a".repeat(64)}`;
    const mix = ["random-legal", pair];
    const { ledger } = campaignLedger({ ...input(Array.from({ length: 6 }, (_, i) => fake(i)), 6), actor_mix: [...mix].reverse() });
    expect(ledger.corpora[0]?.actor_mix).toEqual([pair, "random-legal"]);
    expect(ledger.tier).toBe("provisional");
    expect(campaignLedger(input(Array.from({ length: 6 }, (_, i) => fake(i)), 6)).ledger.corpora[0]?.actor_mix).toBeUndefined();
    expect(() => campaignLedger({ ...input(Array.from({ length: 6 }, (_, i) => fake(i)), 6), actor_mix: [] })).toThrow("actor_mix");
  });
  it("revokes the entities of a differing battle's item and counts its battle as not native", () => {
    const all = Array.from({ length: 20_000 }, (_, i) => (i === 7 ? fake(i, { difference: { mode: "forced", kind: "draws", step: 3, seat: null, where: "w" } }) : fake(i)));
    const { ledger, native_share_ppm } = campaignLedger(input(all));
    expect(ledger.revoked.map((r) => r.id)).toEqual(["move:m", "species:a"]);
    expect(ledger.entities.find((e) => e.id === "move:m")?.admitted).toBe(false);
    expect(native_share_ppm).toBe(0);
  }, 120_000);
  it("holds every battle to the corpus through the verifier it is given, and states the share as in-sample", () => {
    const seen: number[] = [];
    campaignLedger(input(Array.from({ length: 6 }, (_, i) => fake(i)), 6, (b) => void seen.push(b.index)));
    expect(seen).toEqual([0, 1, 2, 3, 4, 5]);
    const refuse = (b: CampaignBattle): void => {
      if (b.index === 3) throw new CampaignError("battle 3 is another corpus's");
    };
    expect(() => campaignLedger(input(Array.from({ length: 6 }, (_, i) => fake(i)), 6, refuse))).toThrow("battle 3");
  });
  it("admits nothing with fewer than 20,000 battles and refuses shards with a gap", () => {
    expect(campaignLedger(input(Array.from({ length: 1000 }, (_, i) => fake(i)), 1000)).ledger.entities.every((e) => !e.admitted)).toBe(true);
    expect(() => campaignLedger(input(Array.from({ length: 5 }, (_, i) => fake(i)), 6))).toThrow(CampaignError);
    expect(() => campaignLedger(input([fake(0), fake(2)], 2))).toThrow(CampaignError);
  });
});

describe("the battle verifier", () => {
  let pool: ReturnType<typeof armPool>;
  beforeAll(() => {
    pool = armPool(loadEngine());
  }, 120_000);
  const source = (over: Partial<CampaignSource> = {}): CampaignSource => ({ ...SOURCE, pool_hash: poolHash(pool), ...over });
  const drawn = (index: number, over: Partial<CampaignBattle> = {}): CampaignBattle => {
    const want = expectedBattle(source(), pool, index);
    return { source: source(), index, battle_id: `fresh/${index}`, seed: want.seed, team_hashes: want.team_hashes, steps: 1, base: [], exercised: [[]], classes: [[]], difference: null, ms: { record: 0, natural: 0, forced: 0 }, ...over };
  };
  it("accepts the battle its index draws and refuses another corpus, another seed and other teams", () => {
    const verify = battleVerifier(source(), pool);
    verify(drawn(5));
    expect(() => verify(drawn(5, { source: source({ fork_commit: "d".repeat(40) }) }))).toThrow("another corpus");
    expect(() => verify(drawn(5, { source: source({ pool_hash: "8".repeat(64) }) }))).toThrow("another corpus");
    expect(() => verify(drawn(5, { source: source({ max_turns: 30 }) }))).toThrow("another corpus");
    expect(() => verify(drawn(5, { source: source({ format_id: "gen9other" }) }))).toThrow("another corpus");
    expect(() => verify(drawn(5, { index: 6 }))).toThrow("seed and teams");
    expect(() => verify(drawn(5, { team_hashes: { p1: "0".repeat(64), p2: drawn(5).team_hashes.p2 } }))).toThrow("seed and teams");
    expect(() => verify(drawn(5, { team_hashes: { p1: drawn(5).team_hashes.p1, p2: "0".repeat(64) } }))).toThrow("seed and teams");
  });
  it("draws other battles for another fork commit, whatever the index", () => {
    expect(expectedBattle(source(), pool, 3).seed).not.toBe(expectedBattle(source({ fork_commit: "d".repeat(40) }), pool, 3).seed);
    expect(expectedBattle(source(), pool, 3).seed).not.toBe(expectedBattle(source(), pool, 4).seed);
  });
});

describe("the audit attestations", () => {
  it("are the sorted SHA-256 of the fork's three committed audit artifacts", () => {
    const dir = mkdtempSync(join(tmpdir(), "audits-"));
    const hashes: string[] = [];
    Object.values(AUDIT_FILES).forEach((file, i) => {
      mkdirSync(join(dir, file, ".."), { recursive: true });
      const bytes = Buffer.from(`artifact ${i}`);
      writeFileSync(join(dir, file), bytes);
      hashes.push(createHash("sha256").update(bytes).digest("hex"));
    });
    expect(auditHashes(dir)).toEqual(hashes.sort());
    expect(auditHashes(dir)).toHaveLength(3);
  });
});
