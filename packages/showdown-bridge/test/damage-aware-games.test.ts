import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { recordCosmeticForms, recordGames, recordReplacedTerrain, type GamesRecord } from "./support/damage-aware-games.ts";

// ADR-032 L4b-2b (#1588): the recorded seat games the native observed view, assumer and reader are held to.

const FIXTURE = join(import.meta.dirname, `../../../fixtures/loop/${ACTIVE_FORMAT}/damage-aware-v3/games.json`);

describe("the damage-aware seat games record", () => {
  it("is what the actor plays now: a fresh recording is the committed bytes", async () => {
    const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as GamesRecord;
    // the committed file was written with --per-corpus 6 --pairs 3 --max-turns 30
    const fresh = await recordGames({ perCorpus: 6, pairs: 3, maxTurns: committed.max_turns });
    expect(JSON.parse(JSON.stringify(fresh))).toEqual(committed);
  }, 300_000);

  it("holds scored decisions, a pair of battles, and the verdicts and probe answers its decisions need", () => {
    const committed = JSON.parse(readFileSync(FIXTURE, "utf8")) as GamesRecord;
    expect(committed.policy_id).toBe("damage-aware@v3");
    const decisions = committed.games.flatMap((game) => game.decisions);
    expect(decisions.filter((d) => d.phase === "move" && d.choices.length >= 2).length).toBeGreaterThanOrEqual(100);
    expect(committed.games.filter((game) => game.pair !== null).length).toBeGreaterThanOrEqual(2);
    expect(Object.keys(committed.legality).length).toBeGreaterThan(0);
    expect(Object.keys(committed.probe).length).toBeGreaterThan(0);
  });

  it("holds one game with a cosmetic form on both sides, which the actor scores as any other", async () => {
    const committed = JSON.parse(readFileSync(FIXTURE.replace("games.json", "cosmetic-forms.json"), "utf8")) as GamesRecord;
    expect(JSON.parse(JSON.stringify(await recordCosmeticForms()))).toEqual(committed);
    const { channel, counts } = committed.games[0] as GamesRecord["games"][number];
    for (const start of ["|switch|p1a: Florges|Florges-Blue,", "|switch|p2a: Furfrou|Furfrou-Star,"]) expect(channel.some((line) => line.startsWith(start)), start).toBe(true);
    expect(counts["scored_decisions"]).toBeGreaterThan(3);
    expect(counts["assumed_set_fallbacks"]).toBe(0);
  });

  it("holds one game with a replaced terrain, which the actor goes on reading when none is in play", async () => {
    const committed = JSON.parse(readFileSync(FIXTURE.replace("games.json", "replaced-terrain.json"), "utf8")) as GamesRecord;
    expect(JSON.parse(JSON.stringify(await recordReplacedTerrain()))).toEqual(committed);
    const { channel, decisions } = committed.games[0] as GamesRecord["games"][number];
    const at = (start: string): number => channel.findIndex((line) => line.startsWith(start));
    const [grassy, electric, over] = [at("|-fieldstart|move: Grassy Terrain"), at("|-fieldstart|move: Electric Terrain"), at("|-fieldend|move: Electric Terrain")] as [number, number, number];
    expect(grassy).toBeGreaterThan(0);
    expect(grassy < electric && electric < over).toBe(true);
    const after = decisions.filter(({ channel_len }) => channel_len > over);
    expect(after.length).toBeGreaterThan(3);
    for (const { probe_keys } of after) expect(new Set(probe_keys.map((key) => (JSON.parse(key) as { state?: { terrain: string | null } }).state?.terrain))).toContain("grassyterrain");
  });
});
