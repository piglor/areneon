// The known errors of a native probe version: what the record may say, which queries it concerns, and which differences it explains.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { ACTIVE_FORMAT, loadEngine, type ParsedMechanicsQuery, PINNED_NINJASK_COMMIT, probeBackend, type Settled } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { harnessConfigs } from "../src/differential-mechanics.ts";
import { REPO_ROOT } from "../src/fixtures.ts";
import { addToShard, CLASS_FAMILIES, type ClassFamily, classSweep, maxHpOf, newClassShard, readClassShards } from "../src/native-probe-classes.ts";
import { answerWords, KnownErrorsError, readKnownErrors } from "../src/native-probe-known-errors.ts";

const engine = loadEngine();
const configs = harnessConfigs(engine);
const probe = probeBackend(engine, { config: configs.oracle, snapshot: configs.snapshot });
const record = JSON.parse(readFileSync(join(REPO_ROOT, "config/native/probe-known-errors.v1.json"), "utf8")) as { backend_commit: string; errors: Record<string, string>[] };
const known = readKnownErrors(engine, record, PINNED_NINJASK_COMMIT);
const ask = (query: ParsedMechanicsQuery): Settled => probe.run([query])[0] as Settled;
const find = (family: ClassFamily, effect: string, move: string, terrain: string | null = null) => {
  for (const q of classSweep(engine, ACTIVE_FORMAT, maxHpOf(probe, ACTIVE_FORMAT), [family])) {
    const damage = q.query.query as { move: string; state: { terrain: string | null } };
    if (q.effect === effect && damage.move === move && damage.state.terrain === terrain) return q;
  }
  throw new Error("the sweep has no such query");
};
const computed = { ok: true, result: { kind: "computed" } } as unknown as Settled;
const noNumber = (reason: string) => ({ ok: true, result: { kind: "unsupported", reason } }) as unknown as Settled;

describe("the known errors of the native probe", () => {
  it("are read for their own version only, sorted, each complete; without a record there are none", () => {
    expect(known.errors.map((e) => e.entity)).toEqual(["item:focusband", "species:kangaskhanmega"]);
    expect(readKnownErrors(engine, null, "a".repeat(40)).errors).toEqual([]);
    const bad = (value: unknown) => expect(() => readKnownErrors(engine, value, PINNED_NINJASK_COMMIT));
    bad({ ...record, format: "x" }).toThrow(KnownErrorsError);
    bad({ ...record, backend_commit: "a".repeat(40) }).toThrow("another probe version");
    bad({ ...record, errors: [{ ...record.errors[0], more: "x" }] }).toThrow("exactly");
    bad({ ...record, errors: [{ ...record.errors[0], reason: "" }] }).toThrow("exactly");
    bad({ ...record, errors: [{ ...record.errors[0], entity: "kind:damage" }] }).toThrow("names an ability");
    bad({ ...record, errors: [...record.errors].reverse() }).toThrow("sorted");
  });

  it("explain a difference only of their entity and in their own way, as the pinned engine answers both cases", () => {
    const kick = find("user-item", "focusband", "highjumpkick").query;
    const terrain = find("user-mega", "kangaskhanite", "fakeout", "psychicterrain").query;
    expect(known.names(kick)).toEqual(["item:focusband"]);
    expect(known.names(terrain)).toEqual(["species:kangaskhanmega"]);
    expect(known.explains(kick, ask(kick), computed)).toBe("item:focusband");
    expect(known.explains(terrain, ask(terrain), noNumber("query_kind"))).toBe("species:kangaskhanmega");
    // The other way round, another reason, or another entity: a new finding.
    expect(known.explains(kick, computed, noNumber("random_effect"))).toBeNull();
    expect(known.explains(kick, noNumber("query_kind"), computed)).toBeNull();
    const other = find("user-item", "leftovers", "highjumpkick").query;
    expect(known.names(other)).toEqual([]);
    expect(known.explains(other, noNumber("random_effect"), computed)).toBeNull();
    expect(answerWords({ ok: false, error: new RangeError("x") } as unknown as Settled)).toBe("error RangeError");
  }, 120_000);
});

describe("the shards of the class sweep", () => {
  const of = { backend_commit: PINNED_NINJASK_COMMIT, record_hash: known.hash };
  const whole = (n: number) =>
    Array.from({ length: n }, (_, shard) => {
      const made = newClassShard({ ...of, shard, shards: n });
      for (const family of CLASS_FAMILIES) {
        made.compared[family] = 4;
        made.abstained[family] = 1;
        made.asked[family] = 5 * n;
      }
      return made;
    });

  it("count what was compared, left to Showdown and explained, and keep every other difference with both answers", () => {
    const shard = newClassShard({ ...of, shard: 0, shards: 1 });
    const kick = find("user-item", "focusband", "highjumpkick");
    const same = { showdown: ask(kick.query), native: ask(kick.query) };
    addToShard(shard, kick, null, known);
    addToShard(shard, kick, same, known);
    addToShard(shard, kick, { showdown: ask(kick.query), native: computed }, known);
    expect(shard).toMatchObject({ abstained: { "user-item": 1 }, compared: { "user-item": 2 }, explained: { "item:focusband": 1 }, unexplained: [] });
    addToShard(shard, kick, { showdown: computed, native: { ok: false, error: new Error("odd") } as unknown as Settled }, known);
    expect(shard.unexplained).toEqual([{ family: "user-item", effect: "focusband", showdown: "computed", native: "error Error", query: kick.query }]);
  }, 120_000);

  it("make one whole sweep, or none: a missing, repeated or foreign shard, an empty family and a new difference are refused", () => {
    const read = (shards: unknown[]) => readClassShards(shards, PINNED_NINJASK_COMMIT, known.hash);
    expect(read(whole(3))).toMatchObject({ compared: { "ability-pair": 12 }, abstained: { "ability-pair": 3 }, asked: { "ability-pair": 15 } });
    const [one, two] = whole(2);
    expect(() => read([])).toThrow("not whole");
    expect(() => read([one])).toThrow("not whole");
    expect(() => read([one, one])).toThrow("not whole");
    expect(() => read([one, { ...two, format: "x" }])).toThrow("not a shard");
    expect(() => read([one, { ...two, record_hash: "0" }])).toThrow("other known errors");
    expect(() => read([one, { ...two, backend_commit: "0" }])).toThrow("another probe version");
    expect(() => read(whole(1).map((s) => ({ ...s, compared: { ...s.compared, "speed-order": 0 } })))).toThrow("not complete for speed-order");
    expect(() => read(whole(2).map((s) => ({ ...s, compared: { ...s.compared, "user-item": 3 } })))).toThrow("not complete for user-item");
    expect(() => read([one, { ...two, asked: { ...two?.asked, "user-item": 11 } }])).toThrow("different sweeps");
    const found = { family: "user-item", effect: "x", showdown: "computed", native: "computed", query: {} };
    expect(() => read(whole(1).map((s) => ({ ...s, unexplained: [found] })))).toThrow("1 differences that no known error explains");
  });
});
