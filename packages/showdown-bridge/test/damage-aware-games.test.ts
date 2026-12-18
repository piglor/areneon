import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { recordGames, type GamesRecord } from "./support/damage-aware-games.ts";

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
});
