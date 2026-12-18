// `jcsFast`: the one-pass writer that prints a training example without the per-key work of `jcs`. It must print the very bytes of `jcs`
// for every value (it falls back to `jcs` for anything it cannot prove), so the training stream and its hash never move.
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { type Json, jcs, jcsFast, jcsFastCovers } from "../src/canonical-json.ts";
import { goldenBattle, syntheticTeam } from "../src/golden.ts";
import { episodeFromRecord, episodeHash, loadEngine, loadTrainingSet, nodeSha256, stampTeam } from "../src/index.ts";
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { teamFixtures } from "../src/team-fixtures.ts";

const teamFx = teamFixtures(ACTIVE_FORMAT);

const outcome = (run: () => string): string => {
  try {
    return run();
  } catch (error) {
    return `throws ${(error as Error).name}: ${(error as Error).message}`;
  }
};
const same = (value: unknown): void => expect(outcome(() => jcsFast(value as Json))).toBe(outcome(() => jcs(value as Json)));

describe("jcsFast prints the bytes of jcs", () => {
  it("for values the fast path takes: integers, ASCII, sorted and unsorted keys, nesting", () => {
    for (const value of [null, true, false, 0, -0, 1, -1, 2 ** 53 - 1, -(2 ** 53 - 1), "", "abc", 'a"b\\c', "tab\tnew\nline\u0001\u001f", "\u007f~ ", [], {}, [[], {}, [1, [2, [3]]]], { a: 1, b: [true, null, "x"], c: { d: { e: [] } } }, { b: 1, a: 2, c: [{ z: 1, y: 2 }] }, { "": 1, " ": 2, A: 3, a: 4, "~": 5 }]) same(value);
  });

  it("for values it must hand to jcs: non-ASCII, line separators, astral text, large integers, floats, NaN, lone surrogates, undefined, odd objects", () => {
    const cases: unknown[] = [
      "caf\u00e9", "\u2028\u2029", "\ud83d\ude00", "\ud800", "\udc00", { ["\u00e9"]: 1, e: 2 }, { ["\ud800"]: 1 }, { "\u2028": 1, a: [1] },
      2 ** 53, 2 ** 53 + 2, -(2 ** 53), 1e21, 2 ** 60, 1.5, -0.1, 1e-7, Number.NaN, Number.POSITIVE_INFINITY, [1, Number.NaN],
      { a: undefined, b: 1 }, [undefined], Array.from({ length: 3 }, (_, i) => (i === 1 ? undefined : i)), { f: () => 1 }, { toJSON: () => 1 }, new Date(0), new Map([[1, 2]]), Object.create(null),
      { b: { d: 1, c: 2 }, a: [{ y: 1, x: 2 }] }, { __proto__: { inherited: 1 }, own: 2 },
    ];
    for (const value of cases) same(value);
    expect(outcome(() => jcsFast(Object.create(null) as Json))).toBe("{}");
  });

  it("on the fast path for non-ASCII, floats, -0 and integers beyond 2^53, and on jcs for lone surrogates, NaN and odd objects", () => {
    const fast: unknown[] = ["caf\u00e9", "\u2028\u2029", "\ud83d\ude00", { ["\u00e9"]: 1, e: 2 }, 2 ** 53, 1e21, 1.5, -0.1, 1e-7, -0, [1.5, "\u00e9"], { a: [{ b: "\u00e9" }, 0.25] }];
    for (const value of fast) {
      expect(jcsFastCovers(value as Json)).toBe(true);
      same(value);
    }
    const slow: unknown[] = ["\ud800", "\udc00", { ["\ud800"]: 1 }, [["\udc00"]], Number.NaN, [[Number.POSITIVE_INFINITY]], { a: undefined }, [[undefined]], new Date(0), { f: () => 1 }];
    for (const value of slow) expect(jcsFastCovers(value as Json)).toBe(false);
  });

  it("for seeded random documents of every kind", () => {
    let state = 0x1f2e3d4c;
    const next = (): number => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32);
    const pool = ["a", "b", "ab", "B", "z", "_", "caf\u00e9", "\u2028", "x y", 'q"', "\\", "\u0000", "\ud83d\ude00", "~", "10", "9", ""];
    const scalar = (): Json => {
      const r = next();
      if (r < 0.3) return Math.floor(next() * 2000) - 1000;
      if (r < 0.4) return (next() < 0.5 ? 1 : -1) * Math.floor(next() * 2 ** 53);
      if (r < 0.45) return next() * 10;
      if (r < 0.5) return null;
      if (r < 0.55) return next() < 0.5;
      return pool[Math.floor(next() * pool.length)] as string;
    };
    const make = (depth: number): Json => {
      const r = next();
      if (depth === 0 || r < 0.3) return scalar();
      if (r < 0.55) return Array.from({ length: Math.floor(next() * 5) }, () => make(depth - 1));
      const out: { [key: string]: Json } = {};
      for (let i = Math.floor(next() * 5); i > 0; i--) out[pool[Math.floor(next() * pool.length)] as string] = make(depth - 1);
      return out;
    };
    for (let i = 0; i < 3000; i++) same(make(4));
  });
});

describe("jcsFast on seeded random well-formed documents", () => {
  it("takes the fast path for all of them and prints the bytes of jcs", () => {
    let state = 0x9e3779b9;
    const next = (): number => ((state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32);
    const text = ["", "a", "Z", "ab", "|rule|Species Clause: Limit one of each Pok\u00e9mon", "\u2028", "\u00e9\u0301", "\ud83d\ude00", 'q"\\', "\b\f\n\r\t", "\u0000\u001f\u007f", "\uffff", "\u3042", "10"];
    const scalar = (): Json => {
      const r = next();
      if (r < 0.2) return Math.floor(next() * 2000) - 1000;
      if (r < 0.3) return (next() < 0.5 ? 1 : -1) * Math.floor(next() * 2 ** 60);
      if (r < 0.4) return (next() - 0.5) * 10 ** Math.floor(next() * 40 - 20);
      if (r < 0.45) return -0;
      if (r < 0.5) return null;
      if (r < 0.55) return next() < 0.5;
      return text[Math.floor(next() * text.length)] as string;
    };
    const make = (depth: number): Json => {
      const r = next();
      if (depth === 0 || r < 0.3) return scalar();
      if (r < 0.55) return Array.from({ length: Math.floor(next() * 6) }, () => make(depth - 1));
      const out: { [key: string]: Json } = {};
      for (let i = Math.floor(next() * 6); i > 0; i--) out[text[Math.floor(next() * text.length)] as string] = make(depth - 1);
      return out;
    };
    for (let i = 0; i < 4000; i++) {
      const value = make(4);
      expect(jcsFastCovers(value)).toBe(true);
      expect(jcsFast(value)).toBe(jcs(value));
    }
  });
});

describe("jcsFast on every shape of training example the encoder makes", () => {
  it("prints the bytes of jcs for each example of a golden game, and the stream is the jcs lines", async () => {
    const known = teamFx.syntheticHashes(loadEngine(), syntheticTeam());
    const team = stampTeam(syntheticTeam() as PrivateTeamSpec["team"], known);
    const record = await goldenBattle(loadEngine());
    const episodes = await Promise.all((["p1", "p2"] as const).map((player) => episodeFromRecord(record, player, { team, opponent_team: team, known_synthetic: known, behaviour_policy_id: "first-legal", collection: { kind: "league", run_id: "league-1", seed: record.seed, opponent_policy_id: "first-legal" } })));
    const { examples, stream, set } = await loadTrainingSet({ episodes: episodes as unknown as unknown[], evaluation_manifests: [], known_synthetic: known, behaviour_policy_id: "first-legal" });
    expect(examples.length).toBeGreaterThan(10);
    for (const example of examples) {
      expect(jcsFast(example as unknown as Json)).toBe(jcs(example as unknown as Json));
      expect(jcsFastCovers(example as unknown as Json)).toBe(true); // every example of a real game: the log's rule line names "Pokémon"
    }
    const reference = examples.map((example) => `${jcs(example as unknown as Json)}\n`).join("");
    expect(stream).toBe(reference);
    expect(set.stream_sha256).toBe(createHash("sha256").update(reference, "utf8").digest("hex"));
    expect(set.examples).toBe(examples.length);
    expect(await episodeHash(episodes[0] as never, nodeSha256)).toMatch(/^[0-9a-f]{64}$/);
  });
});
