// A stand-in for `play-generation.ts --native-state --native-wave` for the wave launcher's tests: it records the flags it was given and the
// wave host command it was handed (`ARENEON_WAVE_HOST_COMMAND`, run once as the fake wave host process, whose CPU the harness must count), and
// leaves what the real play leaves: the run record, generation.json, the Episodes, the native summary with its wave block, and the stdout lines.
// FAKE_NO_SUMMARY, FAKE_NO_WAVE, FAKE_NO_STAGES, FAKE_ATTEMPTS, FAKE_DIVERGENCES, FAKE_NO_SHADOW, FAKE_REFERENCE_LIMIT, FAKE_COUNT_MISMATCHES, FAKE_NO_SAMPLE, FAKE_EMPTY_SHADOW, FAKE_BAD_SHADOW, FAKE_BAD_SEAT, FAKE_SEAT_MISSING, FAKE_SEAT_DIFFS, FAKE_SEAT_REF_ERRORS, FAKE_BAD_STAGE, FAKE_NO_LEAGUE, FAKE_NO_PROFILE, FAKE_HASH and FAKE_ROUTED_DECISIONS, FAKE_NO_AUDIT, FAKE_AUDIT_MODE, FAKE_AUDIT_CHECKED, FAKE_AUDIT_MS and FAKE_EXIT bend the output for the void cases.
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  options: {
    config: { type: "string" }, generation: { type: "string" }, "policy-id": { type: "string" }, preview: { type: "string" }, battle: { type: "string" },
    "run-dir": { type: "string" }, "engine-data": { type: "string" }, "encoder-version": { type: "string" }, "worker-python": { type: "string" },
    out: { type: "string" }, "policy-workers": { type: "string" }, "game-processes": { type: "string" }, profile: { type: "boolean" },
    "native-state": { type: "string" }, "native-summary": { type: "string" }, "routed-policy-id": { type: "string" },
    "native-wave": { type: "boolean" }, "native-threads": { type: "string" }, "native-workers": { type: "string" },
  },
});
const out = values.out as string;
const list = JSON.parse(process.env.ARENEON_WAVE_HOST_COMMAND ?? process.env.ARENEON_WAVE_SERVICE_COMMAND ?? "[]") as string[];
if (list.length > 0) spawnSync(list[0] as string, list.slice(1), { stdio: "ignore" });
const sample = JSON.parse(readFileSync(new URL("../../../../fixtures/contracts/v1/league-run-record/valid/native.json", import.meta.url), "utf8")) as Record<string, unknown>;
mkdirSync(join(out, "episodes"), { recursive: true });
if (process.env.FAKE_NO_LEAGUE === undefined) writeFileSync(join(out, "league-run.json"), JSON.stringify({ ...sample, pair_policy_id: values["policy-id"] }));
const routed = process.env.FAKE_ROUTED_DECISIONS;
writeFileSync(join(out, "generation.json"), JSON.stringify({ games: [{ game: 0, seed: "s0", engine: "native" }, ...(routed === undefined ? [] : [{ game: 1, seed: "s1", engine: "showdown" }])] }));
if (routed !== undefined) writeFileSync(join(out, "episodes", "1.json"), JSON.stringify({ provenance: { behaviour_policy_id: values["policy-id"], collection: { seed: "s1" } }, decisions: Array.from({ length: Number(routed) }, () => ({})) }));
writeFileSync(join(out, "episodes", "0.json"), JSON.stringify({ provenance: { behaviour_policy_id: values["policy-id"], collection: { seed: "s0" } }, decisions: Array.from({ length: 122 }, () => ({})) }));
writeFileSync(join(out, "flags.json"), JSON.stringify({ argv: process.argv.slice(2), host: list, host_env: process.env.ARENEON_WAVE_HOST_COMMAND, service_env: process.env.ARENEON_WAVE_SERVICE_COMMAND, audit: process.env.ARENEON_AUDIT_COMMAND }));
const attempts = Array.from({ length: Number(process.env.FAKE_ATTEMPTS ?? "1") }, (_, i) => ({ attempt: i + 1 }));
const stages = process.env.FAKE_NO_STAGES === undefined ? { engine_ns: process.env.FAKE_BAD_STAGE === undefined ? 1_500_000 : -1, reducer_encoder_ns: 2_499_999, policy_ns: 3_000_000, sampler_ns: 400_000 } : undefined;
const wave = process.env.FAKE_NO_WAVE === undefined ? { threads: { rust: Number(values["native-threads"]) }, ...(stages === undefined ? {} : { stages }), host_stats: { cycles: 4 }, ...(process.env.FAKE_SEAT_DIFFS === undefined && process.env.FAKE_SEAT_REF_ERRORS === undefined && process.env.FAKE_SEAT_MISSING === undefined && process.env.FAKE_BAD_SEAT === undefined ? {} : { seat_shadow: { differences: process.env.FAKE_BAD_SEAT !== undefined ? -1 : Number(process.env.FAKE_SEAT_DIFFS ?? "0"), missing_reports: Number(process.env.FAKE_SEAT_MISSING ?? "0"), reference_errors: Number(process.env.FAKE_SEAT_REF_ERRORS ?? "0") } }) } : undefined;
if (process.env.FAKE_NO_SUMMARY === undefined) writeFileSync(values["native-summary"] as string, JSON.stringify({ committed_attempt: attempts.length, attempts, native: { ...(sample.native as object), divergences: Number(process.env.FAKE_DIVERGENCES ?? "0") }, ...(process.env.FAKE_NO_AUDIT === undefined ? { tensor_audit: { mode: process.env.FAKE_AUDIT_MODE ?? "full", checked: Number(process.env.FAKE_AUDIT_CHECKED ?? "122"), mismatched: 0, ms: Number(process.env.FAKE_AUDIT_MS ?? "7") } } : {}), ...(process.env.FAKE_SHEET_MS === undefined ? {} : { sheet_blocks: process.env.FAKE_SHEET_MS === "null" ? null : { decisions: 122, recomputed: 11, ms: Number(process.env.FAKE_SHEET_MS) } }), ...(process.env.FAKE_NO_SHADOW === undefined ? { shadow: process.env.FAKE_BAD_SHADOW !== undefined ? ["not an object"] : process.env.FAKE_EMPTY_SHADOW !== undefined ? [] : [{ attempt: 1, battles: process.env.FAKE_NO_SAMPLE === undefined ? 4 : 0, steps: 40, count_mismatches: Number(process.env.FAKE_COUNT_MISMATCHES ?? "0"), differences: [], reference_limit: Number(process.env.FAKE_REFERENCE_LIMIT ?? "0") }] } : {}), ...(wave === undefined ? {} : { wave }) }));
if (process.env.FAKE_NO_SUMMARY_LINE === undefined) console.log(JSON.stringify({ generation: 1, run_config_hash: process.env.FAKE_HASH ?? sample.run_config_hash, training_set_hash: "d".repeat(64), examples: Number(process.env.FAKE_EXAMPLES ?? "122") }));
if (process.env.FAKE_NO_PROFILE === undefined) console.log(JSON.stringify({ profile: { decisions: 122, game_processes: { processes: 1, cpu_ms: 10, e_sim_ms: 1, e_judge_ms: 2, e_probe_ms: 3, o_obs_ms: 4, ipc_wait_ms: 5, pool_load_ms: 40, merge_ms: 6 }, policy_workers: { workers: 1, queries: 1, cpu_ms: 1, w_enc_ms: 7, w_fwd_ms: 8 } } }));
if (process.env.FAKE_EXIT !== undefined) console.error("play-generation: the fake play stopped by rule\n");
if (process.env.FAKE_EXIT !== undefined) process.exit(Number(process.env.FAKE_EXIT));
