// The per-game sidecar of the loop-play arms: the routed id the games sent to Showdown carry, the decisions per game read from the
// stored Episodes, and the file's reader.
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { buildLoopPlay, decisionsBySeed, LOOP_PLAY_FILE, readLoopPlay, routedPolicyIdOf, writeLoopPlay } from "../../src/throughput/loop-play.ts";
import { tempDir } from "./support.ts";

const POLICY = `policy:${"1".repeat(64)}`;
const ROUTED = routedPolicyIdOf(POLICY);

function play(dir: string): string {
  mkdirSync(join(dir, "episodes"), { recursive: true });
  const episode = (name: string, id: string, seed: string | undefined, n: number): void =>
    writeFileSync(join(dir, "episodes", name), JSON.stringify({ provenance: { behaviour_policy_id: id, collection: seed === undefined ? undefined : { seed } }, decisions: Array.from({ length: n }, () => ({})) }));
  episode("a.json", POLICY, "s0", 4);
  episode("b.json", POLICY, "s0", 6);
  episode("c.json", ROUTED, "s1", 5);
  episode("d.json", "random-legal@v1", "s1", 99); // a baseline's seat is not the pair's
  episode("e.json", POLICY, undefined, 7); // no collection: no game to put it in
  writeFileSync(join(dir, "episodes", "notes.txt"), "not an episode");
  writeFileSync(join(dir, "episodes", "f.json"), JSON.stringify(["not an episode"]));
  writeFileSync(join(dir, "generation.json"), JSON.stringify({ games: [{ game: 1, seed: "s1", engine: "showdown" }, { game: 0, seed: "s0", engine: "native" }, { game: 2, seed: "s2", engine: "native" }] }));
  return dir;
}

describe("routedPolicyIdOf", () => {
  it("is the id of the Python routed_policy_id_of (a vector computed with hashlib)", () => {
    expect(routedPolicyIdOf(POLICY)).toBe("policy:c48f51e5a15f69624aa9cf529d6072112f8aec5ba34cd7a8a078e175047bc9c7");
    expect(routedPolicyIdOf(POLICY)).not.toBe(POLICY);
  });
});

describe("decisionsBySeed", () => {
  it("sums the decisions of the pair's seats per battle seed and skips everything else", () => {
    const dir = play(tempDir());
    expect([...decisionsBySeed(join(dir, "episodes"), new Set([POLICY, ROUTED]))]).toEqual([["s0", 10], ["s1", 5]]);
  });
});

describe("buildLoopPlay", () => {
  it("lists every planned game once, by index, with its engine and decisions (0 for a game with no Episode)", () => {
    const dir = play(tempDir());
    const sidecar = buildLoopPlay({ arm: "native-loop", outDir: dir, ownIds: [POLICY, ROUTED], summary: { committed_attempt: 1, attempts: [{}], native: { native_games: 2, routed_games: 1, shadow_games: 1, divergences: 0 } } });
    expect(sidecar).toEqual({
      format: "loop-play/1", arm: "native-loop", games: 3, decisions: 15,
      native: { native_games: 2, routed_games: 1, shadow_games: 1, divergences: 0 }, committed_attempt: 1, attempts: 1,
      per_game: [{ game: 0, engine: "native", decisions: 10 }, { game: 1, engine: "showdown", decisions: 5 }, { game: 2, engine: "native", decisions: 0 }],
    });
  });

  it("has no native counts for the Showdown arm and refuses files of another shape", () => {
    const dir = play(tempDir());
    const sidecar = buildLoopPlay({ arm: "showdown", outDir: dir, ownIds: [POLICY], summary: null });
    expect(sidecar.native).toBeNull();
    expect([sidecar.committed_attempt, sidecar.attempts]).toEqual([null, null]);
    expect(() => buildLoopPlay({ arm: "x", outDir: dir, ownIds: [], summary: { native: { native_games: -1, routed_games: 0, shadow_games: 0, divergences: 0 } } })).toThrow("not integers");
    writeFileSync(join(dir, "generation.json"), JSON.stringify({ games: [{ game: "one" }] }));
    expect(() => buildLoopPlay({ arm: "x", outDir: dir, ownIds: [], summary: null })).toThrow("not in the shape");
    writeFileSync(join(dir, "generation.json"), JSON.stringify({}));
    expect(() => buildLoopPlay({ arm: "x", outDir: dir, ownIds: [], summary: null })).toThrow("no games");
  });
});

describe("the sidecar file", () => {
  it("round-trips, is absent for a run without one and refuses another file", () => {
    const dir = tempDir();
    expect(readLoopPlay(dir)).toBeNull();
    const sidecar = buildLoopPlay({ arm: "showdown", outDir: play(tempDir()), ownIds: [POLICY], summary: null });
    writeLoopPlay(dir, sidecar);
    expect(readLoopPlay(dir)).toEqual(sidecar);
    writeFileSync(join(dir, LOOP_PLAY_FILE), JSON.stringify({ format: "other" }));
    expect(() => readLoopPlay(dir)).toThrow("not a loop-play/1 file");
  });
});
