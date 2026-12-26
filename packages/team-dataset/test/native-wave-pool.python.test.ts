// The replay threads on the real native engine: each thread starts its own battle server, and what it hands back is what this thread's replay gives.
// Needs the built module (see `packages/native-engine-bridge/test/support.ts`); the `ninjask` CI job requires it (ARENEON_REQUIRE_NINJASK=1).
import { readFileSync } from "node:fs";
import { nativeBattleBackend, PLAY_JUDGE, playBackendGame } from "@areneon/native-engine-bridge";
import { type Actor, activeFormatSample, actorRule, type NativeGameRecord, type PokemonSet, readTrainingRunConfig, trainingTeamPool } from "@areneon/showdown-bridge";
import { expect, it } from "vitest";
import { COMMIT, engine, FORMAT, HAVE_NATIVE, nativeCommand, PYTHON_MESSAGE, REQUIRED } from "../../native-engine-bridge/test/support.ts";
import { nativeReplay, type ReplayTask, showdownReplay } from "../src/native-wave-host.ts";
import { ReplayPool } from "../src/native-wave-pool.ts";

if (!HAVE_NATIVE && REQUIRED) throw new Error(`ARENEON_REQUIRE_NINJASK=1: the native module is needed. ${PYTHON_MESSAGE}`);

it.skipIf(!HAVE_NATIVE)("replays native games on both engines in two threads as this thread does, and names a record that is not what its replay gives", async () => {
  const config = readTrainingRunConfig(activeFormatSample(JSON.parse(readFileSync(new URL("../../../fixtures/contracts/v1/training-run-config/valid/tiny.json", import.meta.url), "utf8"))) as object);
  const { teams } = trainingTeamPool(engine, config.generation.excluded_abilities);
  const first: Actor = (request) => actorRule({ choices: request.legal?.choices ?? [], pending: request.legal?.pending ?? [] });
  const command = nativeCommand();
  const backend = nativeBattleBackend(engine, { command, backend_commit: COMMIT, mode: "natural", judge: PLAY_JUDGE });
  const pool = new ReplayPool(2, { showdown_commit: engine.commit, backend_commit: COMMIT, commands: { [FORMAT]: command } });
  try {
    const tasks: ReplayTask[] = [];
    for (const game of [0, 1, 2, 3]) {
      const seed = `sodium,${String(game + 1).padStart(32, "0")}`;
      const pair = { p1: teams[game] as PokemonSet[], p2: teams[game + 1] as PokemonSet[] };
      const { record } = await playBackendGame({ engine, backend, battle_id: `game-${game}`, format_id: FORMAT, seed, teams: pair, actors: { p1: first, p2: first }, plan_index: game, team_indices: { p1: game, p2: game + 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
      expect(record).not.toBeNull();
      tasks.push({ battle_id: `game-${game}`, format_id: FORMAT, seed, teams: pair, record: record as NativeGameRecord, max_turns: 300, stepped: false });
    }
    const replayed = await Promise.all(tasks.map((task) => pool.replay(task)));
    for (const [i, task] of tasks.entries()) {
      expect(replayed[i]?.steps?.length).toBeGreaterThan(0);
      expect(replayed[i]?.steps).toEqual(await nativeReplay(engine, backend, task));
      expect(JSON.stringify(replayed[i]?.trace)).toBe(JSON.stringify(await showdownReplay(engine, task)));
    }
    const other = structuredClone(tasks[1] as ReplayTask);
    other.record.channels.p1 = [...other.record.channels.p1, "|more|"];
    await expect(pool.replay(other)).rejects.toThrow("does not reproduce its channels and request hashes (game 1");
  } finally {
    await pool.close();
    await backend.closeAndWait();
  }
}, 180_000);
