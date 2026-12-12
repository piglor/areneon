// A stand-in pool and engine for the orchestration tests of the wave port: the request packs teams through `engine.sim.Teams.pack`, which the stub answers
// with a fixed text per team, so no engine has to load.
import type { Engine, GamePlan, PokemonSet } from "@areneon/showdown-bridge";
import { buildWaveRequest, type WaveRequest, type WaveSampling } from "../../src/native-wave-request.ts";

const SIZE = 64;
export const stubEngine = { sim: { Teams: { pack: (sets: PokemonSet[]) => `packed:${sets[0]?.species ?? ""}` } } } as unknown as Engine;
export const stubTeams: PokemonSet[][] = Array.from({ length: SIZE }, (_, i) => [{ name: `t${i}`, species: `Species${i}`, item: "", ability: "", moves: ["tackle"], nature: "", evs: {}, ivs: {}, level: 50, gender: "" } as unknown as PokemonSet]);
export const stubHashes: string[] = Array.from({ length: SIZE }, (_, i) => i.toString(16).padStart(64, "0"));
export const SAMPLING: WaveSampling = { mode: "sample", temperature_ppm: 1_000_000, truncation_min_ppm: 0 };

/** The options a `waveBackend` of these tests adds to its own: the pool, its hashes, the sampling and the environment path. */
export const waveDefaults = { engine: stubEngine, teams: stubTeams, team_hashes: stubHashes, sampling: SAMPLING, inference_env_path: "inference-env.json" };

/** The request of `plan` over the stub pool. */
export const requestOf = (plan: readonly GamePlan[], ctx = { generation: 1, attempt: 1, ledger_hash: "ledger" }, threads = 2): WaveRequest =>
  buildWaveRequest({ engine: stubEngine, teams: stubTeams, team_hashes: stubHashes, plan, ctx, policy_id: "policy:x", threads, sampling: SAMPLING, inference_env_path: "inference-env.json" });

/** A self-play plan entry over the stub pool. */
export const selfEntry = (game: number, teams: { p1: number; p2: number } = { p1: game % 3, p2: (game + 1) % 3 }): GamePlan => ({ game, seed: `sodium,${String(game).padStart(32, "0")}`, teams, opponent: "self", policy_seat: "both", baseline_seed: 0 });
