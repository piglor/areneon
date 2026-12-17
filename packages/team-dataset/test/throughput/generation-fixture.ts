// What the generation launcher's and the window CLI's tests share: a run directory with two generations' checkpoint records, a run config, the damage-aware seat's
// configuration and the commands a native window runs under.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { jcs, type Json } from "@areneon/showdown-bridge";
import { tempDir } from "./support.ts";

/** The hash a checkpoint record holds for a run config file: SHA-256 of its JCS bytes. */
export const hashOfFile = (path: string): string => createHash("sha256").update(jcs(JSON.parse(readFileSync(path, "utf8")) as Json)).digest("hex");

export const PREVIEW_A = "a".repeat(64);
export const BATTLE_A = "b".repeat(64);
export const PREVIEW_B = "c".repeat(64);
export const BATTLE_B = "d".repeat(64);
export const FAKE_SESSION = new URL("./fake-session-play.ts", import.meta.url).pathname;

export interface WindowDir {
  dir: string;
  runDir: string;
  config: string;
  seat: string;
  /** A service command that runs nothing and names the seat configuration, as `ARENEON_WAVE_SERVICE_COMMAND` takes it. */
  service: string;
  host: string;
}

/** One generation's checkpoint records and stored weights in a run directory. */
export function writeGeneration(runDir: string, generation: number, ids: { preview: string; battle: string }, over: { lineage?: string; configHash?: string; skip?: "preview" | "battle"; unstored?: "preview" | "battle"; role?: string } = {}): void {
  const name = `g${String(generation).padStart(6, "0")}`;
  mkdirSync(join(runDir, "generations", name, "records"), { recursive: true });
  mkdirSync(join(runDir, "checkpoints"), { recursive: true });
  for (const role of ["preview", "battle"] as const) {
    if (over.skip !== role) writeFileSync(join(runDir, "generations", name, "records", `${role}.json`), JSON.stringify({ schema_version: 1, checkpoint_id: ids[role], role: role === "preview" ? (over.role ?? role) : role, lineage_id: over.lineage ?? "lineage-1", run_config_hash: over.configHash ?? "e".repeat(64) }));
    if (over.unstored !== role) writeFileSync(join(runDir, "checkpoints", `${ids[role]}.safetensors`), "weights");
  }
}

/** A window directory: generations 1 (pair A) and 2 (pair B) of one lineage, a config of 1,500 games, and the seat configuration of the plan's rate and seed. */
export function windowDir(over: { games?: number; seat?: object } = {}): WindowDir {
  const dir = tempDir();
  const runDir = join(dir, "run");
  const config = join(dir, "config.json");
  writeFileSync(config, JSON.stringify({ generation: { games: over.games ?? 1500 } }));
  writeGeneration(runDir, 1, { preview: PREVIEW_A, battle: BATTLE_A }, { configHash: hashOfFile(config) });
  writeGeneration(runDir, 2, { preview: PREVIEW_B, battle: BATTLE_B }, { configHash: hashOfFile(config) });
  const seat = join(dir, "damage-aware.json");
  writeFileSync(seat, JSON.stringify(over.seat ?? { shadow_rate_ppm: 100000, shadow_seed: "1", root: "/r" }));
  const service = JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.service", "--worker-bin", "/w/areneon-wave-worker", "--slots", "512", "--damage-aware-config", seat]);
  const host = JSON.stringify([process.execPath, "-e", "0", "areneon_ml.native_play.wave_host", "--damage-aware-config", seat]);
  return { dir, runDir, config, seat, service, host };
}
