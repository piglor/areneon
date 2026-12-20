// A training game hosted by the REAL native engine (N7 S7f): `playBackendGame` over `nativeBattleBackend` (natural mode, pending candidates judged), then the
// shadow check of that game against Showdown's replay of its recorded choices. Skipped without the built module; the `ninjask` CI job
// requires it (ARENEON_REQUIRE_NINJASK=1).
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import type { BattleBackend, BattleTrace } from "@areneon/differential/battle";
import { teamEntities } from "@areneon/differential/battle";
import { type Actor, actorRule, GOLDEN_FORMAT, loadRandomCorpus, pendingFirstActor, RANDOM_MAX_TURNS, UNAVAILABLE_DIR, type PokemonSet, readTrainingRunConfig, recordBattleTrace, replayActor, runBattle, trainingTeamPool } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { nativeBattleBackend, PLAY_JUDGE, playBackendGame, runShadow } from "../src/index.ts";
import { classes, ledgerOf } from "./shadow-support.ts";
import { COMMIT, engine, HAVE_NATIVE, nativeCommand, PYTHON_MESSAGE, PYTHON_OK, REQUIRED } from "./support.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

it("has the built module when it is required", () => {
  if (REQUIRED) expect(PYTHON_OK, PYTHON_MESSAGE).toBe(true);
  if (REQUIRED) expect(HAVE_NATIVE).toBe(true);
});

const run = HAVE_NATIVE ? describe : describe.skip;
const config = readTrainingRunConfig(activeFormatSample(JSON.parse(readFileSync(join(fileURLToPath(new URL("../../../fixtures/contracts", import.meta.url)), "v1/training-run-config/valid/tiny.json"), "utf8"))) as object);
const first: Actor = (request) => actorRule({ choices: request.legal?.choices ?? [], pending: request.legal?.pending ?? [] });

run("a game hosted by the native engine", () => {
  it("is the game Showdown plays, and its recorded steps pass the shadow check against the replay of its choices", async () => {
    const pool = trainingTeamPool(engine, config.generation.excluded_abilities);
    const teams = { p1: pool.teams[0] as PokemonSet[], p2: pool.teams[1] as PokemonSet[] };
    const seed = "sodium,00000000000000000000000000000021";
    const backend = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT, mode: "natural", judge: "none" });
    try {
      const played = await playBackendGame({ engine, backend: backend as BattleBackend, battle_id: "game-0", format_id: GOLDEN_FORMAT, seed, teams, actors: { p1: first, p2: first }, plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
      const reference = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed, teams, actors: { p1: first, p2: first }, maxTurns: 300 });
      expect(played.record?.channels).toEqual(reference.channels);
      expect(played.record?.winner).toBe(reference.winner);
      const replayed = await recordBattleTrace(engine, { battle_id: "game-0", format_id: GOLDEN_FORMAT, seed, teams, actors: { p1: replayActor(played.record?.choices as never, "p1"), p2: replayActor(played.record?.choices as never, "p2") }, max_turns: 300 });
      const trace = replayed.trace as unknown as BattleTrace;
      const ledger = ledgerOf([{ count: 30, entities: ["species:x"] }]);
      const report = await runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [{ id: "game-0", entities: teamEntities(trace) }], ledger, classes, replay: async () => trace, recorded: () => played.steps, backend_commit: COMMIT });
      expect(report?.differences).toEqual([]);
      expect(report?.steps).toBeGreaterThan(5);
    } finally {
      backend.close();
    }
  }, 600_000);

  it("passes the shadow check on games whose pending candidates the engine refuses: training play judges them, so their verdicts equal Showdown's", async () => {
    // Pending-first play (the unavailable corpus's teams and seeds) submits pending candidates the engine refuses as [Unavailable choice]:
    // Showdown's verdict on them is pending_illegal. A backend that does not judge (judge none) reports them unjudged; that is not a
    // difference, and a real verdict that differs still is.
    const evidence: unknown[] = [];
    for (const [i, battle] of loadRandomCorpus(UNAVAILABLE_DIR).entries()) {
      const backend = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT, mode: "natural", judge: PLAY_JUDGE });
      try {
        const actors = () => ({ p1: pendingFirstActor(battle.actor_seeds.p1), p2: pendingFirstActor(battle.actor_seeds.p2) });
        const id = `unavail-${i}`;
        const played = await playBackendGame({ engine, backend: backend as BattleBackend, battle_id: id, format_id: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: actors(), plan_index: i, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: RANDOM_MAX_TURNS });
        const choices = played.record?.choices as never;
        const replayed = await recordBattleTrace(engine, { battle_id: id, format_id: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: { p1: replayActor(choices, "p1"), p2: replayActor(choices, "p2") }, max_turns: RANDOM_MAX_TURNS });
        const trace = replayed.trace as unknown as BattleTrace;
        const ledger = ledgerOf([{ count: 30, entities: ["species:x"] }]);
        const report = await runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [{ id, entities: teamEntities(trace) }], ledger, classes, replay: async () => trace, recorded: () => played.steps, backend_commit: COMMIT });
        for (const d of report?.differences ?? []) {
          const seat = d.seat as "p1" | "p2";
          const native = played.steps[d.step]?.requests[seat][0]?.mask ?? [];
          const reference = trace.steps[d.step]?.requests[seat][0]?.mask ?? [];
          evidence.push({ battle: id, step: d.step, seat, where: d.where, differing: native.flatMap((m, k) => (m.verdict === reference[k]?.verdict && m.choice === reference[k]?.choice ? [] : [{ k, choice: m.choice, native: m.verdict, showdown: reference[k]?.verdict }])) });
        }
        if (process.env.ARENEON_MASK_EVIDENCE !== undefined) writeFileSync(process.env.ARENEON_MASK_EVIDENCE, JSON.stringify(evidence, null, 1));
        expect(report?.differences, id).toEqual([]);
      } finally {
        backend.close();
      }
    }
  }, 900_000);
});
