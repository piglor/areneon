// A stand-in for play-generation.ts, native (with --native-state) or Showdown (without), for the throughput harness tests: the flags of the native play, a child process standing
// for the native engine's server (its CPU must be counted), the run record with native counts, generation.json, two Episodes per
// game and the native summary the real play leaves. `--attempts N` / `--divergences N` make it report a re-run or a shadow difference.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    config: { type: "string" }, generation: { type: "string" }, "policy-id": { type: "string" }, preview: { type: "string" }, battle: { type: "string" },
    "run-dir": { type: "string" }, "engine-data": { type: "string" }, "encoder-version": { type: "string" }, "worker-python": { type: "string" },
    out: { type: "string" }, "policy-workers": { type: "string" }, "game-processes": { type: "string" }, profile: { type: "boolean" },
    "native-state": { type: "string" }, "native-summary": { type: "string" }, "routed-policy-id": { type: "string" },
    "native-probe-ledger": { type: "string" }, "native-probe-admission-hash": { type: "string" },
    attempts: { type: "string", default: process.env.FAKE_ATTEMPTS ?? "1" }, divergences: { type: "string", default: process.env.FAKE_DIVERGENCES ?? "0" },
  },
});
const burn = (ms: number): void => {
  for (let usage = process.cpuUsage(); usage.user + usage.system < ms * 1000; usage = process.cpuUsage()) {
    // spin
  }
};
const policy = values["policy-id"] as string;
const routed = values["routed-policy-id"];
const isNative = values["native-state"] !== undefined;
// The "engine server": a child whose command line names battle_server.py, burning CPU the harness must count.
// It burns a fixed amount of its own CPU, writes what it measured to server-cpu.json beside the native summary, then lingers (wall time, no CPU) so the harness's walks see its final CPU.
const SERVER_CODE = "const t=process.cpuUsage();for(let u=t;u.user+u.system<200000;u=process.cpuUsage()){}const u=process.cpuUsage();require('node:fs').writeFileSync(process.argv[2],JSON.stringify({cpu_us:u.user+u.system}));setTimeout(()=>{},600)";
const serverCpuFile = isNative ? join(dirname(values["native-summary"] as string), "server-cpu.json") : "";
if (isNative) mkdirSync(dirname(serverCpuFile), { recursive: true });
const server = new Promise<void>((resolve) => !isNative ? resolve() : spawn(process.execPath, ["-e", SERVER_CODE, "battle_server.py", serverCpuFile], { stdio: "ignore" }).on("exit", () => resolve()));
burn(150);
await server;

const sample = JSON.parse(readFileSync(new URL(`../../../../fixtures/contracts/v1/league-run-record/valid/${isNative ? "native" : "tiny"}.json`, import.meta.url), "utf8")) as Record<string, unknown>;
const out = values.out as string;
mkdirSync(join(out, "episodes"), { recursive: true });
writeFileSync(join(out, "league-run.json"), JSON.stringify({ ...sample, pair_policy_id: policy, ...(isNative ? { native: { ...(sample.native as object), divergences: Number(values.divergences) } } : {}) }));
// Six planned games: five native (the last one forfeited), one routed to Showdown under the routed id. A game's own seats: 2 Episodes.
const games = Array.from({ length: 6 }, (_, game) => ({ game, seed: `sodium,${String(game).padStart(32, "0")}`, opponent: "self", outcome: game === 4 ? "forfeit" : "played", winner: null, turns: 3, ...(isNative && game !== 5 ? { engine: "native" } : {}) }));
writeFileSync(join(out, "generation.json"), JSON.stringify({ games }));
for (const row of games) {
  if (row.outcome === "forfeit") continue;
  for (const seat of [0, 1]) {
    const id = isNative && row.game === 5 ? (routed as string) : policy;
    writeFileSync(join(out, "episodes", `${row.game}-${seat}.json`), JSON.stringify({ provenance: { behaviour_policy_id: id, collection: { kind: "league", seed: row.seed } }, decisions: Array.from({ length: 10 + row.game }, () => ({})) }));
  }
}
if (isNative) {
  const attempts = Array.from({ length: Number(values.attempts) }, (_, i) => ({ attempt: i + 1 }));
  writeFileSync(values["native-summary"] as string, JSON.stringify({ committed_attempt: attempts.length, attempts, native: { ...(sample.native as object), divergences: Number(values.divergences) } }));
}
// the probe-rows shadow's totals the runner adds to the line (M-B PD); the env bends them for the void cases
const rowsShadow = () => ({ games: process.env.FAKE_ROWS_GAMES === undefined ? 3 : Number(process.env.FAKE_ROWS_GAMES), episodes: 5, without_sidecar: process.env.FAKE_ROWS_WITHOUT === undefined ? 1 : Number(process.env.FAKE_ROWS_WITHOUT), rows: process.env.FAKE_ROWS_ROWS === undefined ? 41 : Number(process.env.FAKE_ROWS_ROWS), differences: process.env.FAKE_ROWS_DIFF === undefined ? 0 : Number(process.env.FAKE_ROWS_DIFF), ms: 900 });
if (values["native-probe-ledger"] !== undefined) {
  // what the probe router logs once per generation (`probeStatsLine`), and what the game process was given, for the test to read back
  if (process.env.FAKE_NO_PROBE_LINE === undefined) console.error(`native probe: ${JSON.stringify({ queries: 1000, distinct: 400, native: 300, ledger_routed: 90, abstained: 10, by_kind: { damage: 400 }, by_reason: {}, frames: 12, restarts: 1, ...(process.env.FAKE_NO_ROWS_SHADOW === undefined ? { rows_shadow: rowsShadow() } : {}) })}`);
  if (process.env.FAKE_CORRUPT_SHARE !== undefined) writeFileSync(join(out, "..", "native-probe.json"), "{}");
  writeFileSync(join(out, "probe-env.json"), JSON.stringify({ bin: process.env.ARENEON_NINJASK_PROBE, data: process.env.ARENEON_NINJASK_DATA, ledger: values["native-probe-ledger"], hash: values["native-probe-admission-hash"] ?? null }));
}
console.log(JSON.stringify({ generation: 1, run_config_hash: sample.run_config_hash, training_set_hash: "d".repeat(64), examples: 122 }));
console.log(JSON.stringify({ profile: { decisions: 122, game_processes: { processes: 1, cpu_ms: 10, e_sim_ms: 1, e_judge_ms: 2, e_probe_ms: 3, o_obs_ms: 4, ipc_wait_ms: 5, pool_load_ms: 40, merge_ms: 6 }, policy_workers: { workers: 1, queries: 1, cpu_ms: 1, w_enc_ms: 7, w_fwd_ms: 8 } } }));
