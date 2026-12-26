// A stand-in for `play-generation.ts --session` for the generation launcher's tests: it speaks `generation-session/1` (a `session` line, then for each
// request line the generation's own lines and a `generation_end` line; `end` closes it), plays each generation by running the one-shot fake play
// (`fake-wave-play.ts` for a native request, `fake-play.ts` for a Showdown one, so the files and lines are what the launcher's readers expect) and logs what
// it was given in FAKE_SESSION_LOG (one JSON line for the command line and the environment, one per request).
// FAKE_DIE_AT=n ends the process with code 9 on generation n's request, FAKE_HANG_AT=n never answers it, FAKE_WRONG_END=n names the wrong generation in its
// generation_end, FAKE_FAIL_AT=n ends generation n with code 1, FAKE_STRAY=1 prints lines that are not records,
// FAKE_NO_EXIT=1 ignores the `end` request, FAKE_END_CODE=n exits with n on it, FAKE_CLOSE=1 closes stdout before the first request (and goes on running).
// With ARENEON_PHASE_LOG it writes phase lines there as a real session does: a `start` line and a malformed one when it starts, a `play` line per generation
// (its CPU the generation's number).
import { spawn, spawnSync } from "node:child_process";
import { appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { parseArgs } from "node:util";

const { values } = parseArgs({
  strict: false,
  options: { session: { type: "boolean" }, "native-wave": { type: "boolean" }, "native-threads": { type: "string" }, "native-workers": { type: "string" }, "game-processes": { type: "string" } },
});
const log = (entry: unknown): void => {
  if (process.env.FAKE_SESSION_LOG !== undefined) appendFileSync(process.env.FAKE_SESSION_LOG, `${JSON.stringify(entry)}\n`);
};
const at = (name: string): number | undefined => (process.env[name] === undefined ? undefined : Number(process.env[name]));
log({ argv: process.argv.slice(2), node: process.execArgv, audit: process.env.ARENEON_NATIVE_AUDIT, rayon: process.env.RAYON_NUM_THREADS, service: process.env.ARENEON_WAVE_SERVICE_COMMAND, host: process.env.ARENEON_WAVE_HOST_COMMAND, auditCommand: process.env.ARENEON_AUDIT_COMMAND, threads: process.env.ARENEON_NATIVE_THREADS, env: process.env });
const phaseLog = process.env.ARENEON_PHASE_LOG;
const phase = (text: string): void => {
  if (phaseLog !== undefined && phaseLog !== "") appendFileSync(phaseLog, text);
};
phase(`${JSON.stringify({ cpu_ms: 7, phase: "start", process: "fake", wall_ms: 9 })}\nnot a phase line\n`);
console.log(JSON.stringify({ kind: "session", format: "generation-session/1" }));
// FAKE_CHILDREN=dir starts two children that outlive a careless kill: a plain one, and one in a process group of its own that stays in this session (job control, which bash has without a terminal and dash has not); their pids go in dir.
if (process.env.FAKE_CHILDREN !== undefined) {
  const dir = process.env.FAKE_CHILDREN;
  appendFileSync(`${dir}/plain`, String(spawn("sleep", ["60"], { stdio: "ignore" }).pid));
  spawn("bash", ["-c", `set -m; sleep 60 & echo $! > ${dir}/grouped; wait`], { stdio: "ignore" });
}
if (process.env.FAKE_CLOSE !== undefined) process.stdout.end();
const burn = (ms: number): void => {
  for (let usage = process.cpuUsage(); usage.user + usage.system < ms * 1000; usage = process.cpuUsage()) {
    // spin
  }
};
for await (const line of createInterface({ input: process.stdin })) {
  const request = JSON.parse(line) as Record<string, string | number>;
  if (request.kind === "end") {
    if (process.env.FAKE_NO_EXIT !== undefined) await new Promise(() => undefined);
    process.exit(Number(process.env.FAKE_END_CODE ?? 0));
  }
  log(request);
  const generation = request.generation as number;
  if (at("FAKE_DIE_AT") === generation) process.exit(9);
  if (at("FAKE_HANG_AT") === generation) await new Promise(() => undefined);
  if (process.env.FAKE_CLOSE !== undefined) await new Promise(() => undefined);
  if (process.env.FAKE_STRAY !== undefined) console.log("a stray line\n5");
  burn(20);
  phase(`${JSON.stringify({ cpu_ms: generation, phase: "play", process: "fake", wall_ms: 2 })}\n`);
  const native = request.native_state !== undefined;
  const script = new URL(native ? "./fake-wave-play.ts" : "./fake-play.ts", import.meta.url).pathname;
  const flags = native
    ? ["--generation", String(generation), "--policy-id", String(request.policy_id), "--out", String(request.out), "--native-summary", String(request.native_summary), "--native-wave", "--native-threads", String(values["native-threads"])]
    : ["--generation", String(generation), "--policy-id", String(request.policy_id), "--out", String(request.out), "--game-processes", String(values["game-processes"])];
  const played = spawnSync(process.execPath, [script, ...flags], { encoding: "utf8", env: process.env });
  process.stdout.write(played.stdout);
  const failed = at("FAKE_FAIL_AT") === generation;
  const code = failed ? 1 : (played.status ?? 1);
  console.log(JSON.stringify({ kind: "generation_end", generation: at("FAKE_WRONG_END") === generation ? generation + 1 : generation, code }));
  if (code !== 0) process.exit(code);
}
