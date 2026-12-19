// TEMPORARY (delete before the PR is ready): replays chosen battles of the scripted corpus on the native engine and dumps, for each, the seed,
// the two teams and both engines' draw sequences of every step (Showdown's are the step inputs, the native engine's its outputs).
// Synthetic train-md-v1 teams only.
import { appendFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { DEFAULT_NATIVE_THREADS, nativeBattleBackend, nativeServerCommand } from "@areneon/native-engine-bridge";
import type { BattleBackend } from "@areneon/differential/battle";
import { ACTIVE_FORMAT } from "@areneon/showdown-bridge";
import { runCampaign } from "../src/native-campaign-cli.ts";

const [fork, dataset, python, data, mod, out] = process.argv.slice(2) as [string, string, string, string, string, string];
const INDEXES = [7317, 12726, 24453, 20199, 26616, 26967, 6684, 7953, 11004];
const root = fileURLToPath(new URL("../../..", import.meta.url));
writeFileSync(out, "");
for (const index of INDEXES) {
  const log: { mode: string; handle: string; seed?: string; teams?: unknown; steps: unknown[] }[] = [];
  const native = (engine: Parameters<typeof nativeBattleBackend>[0], mode: "natural" | "forced", judge: "all" | "none"): BattleBackend & { close(): void } => {
    const real = nativeBattleBackend(engine, { command: nativeServerCommand({ repoRoot: root, python, module: mod, data, format: ACTIVE_FORMAT, threads: DEFAULT_NATIVE_THREADS }), backend_commit: fork, mode, judge, start_ms: 30000 } as never) as BattleBackend & { close(): void };
    const byHandle = new Map<string, (typeof log)[number]>();
    return {
      id: real.id,
      backend_format: real.backend_format,
      backend_commit: real.backend_commit,
      start(batch) {
        const outs = real.start(batch);
        outs.forEach((o, i) => {
          if (o.ok !== true) return;
          const entry = { mode, handle: o.result.handle, seed: batch[i]?.seed, teams: batch[i]?.teams, steps: [{ step: 0, showdown_draws: batch[i]?.draws, native_draws: o.result.output.draws, native_channels: o.result.output.channels }] };
          byHandle.set(o.result.handle, entry);
          log.push(entry);
        });
        return outs;
      },
      step(batch) {
        const outs = real.step(batch);
        outs.forEach((o, i) => {
          const entry = byHandle.get(batch[i]?.handle as string);
          if (entry === undefined || o.ok !== true) return;
          entry.steps.push({ step: entry.steps.length, showdown_actions: batch[i]?.actions, showdown_draws: batch[i]?.draws, native_draws: o.result.draws, native_channels: o.result.channels });
        });
        return outs;
      },
      release: (h) => real.release(h),
      ...(real.project === undefined ? {} : { project: real.project.bind(real) }),
      close: () => real.close(),
    } as BattleBackend & { close(): void };
  };
  const shardOut = `${out}.shard-${index}.jsonl`;
  await runCampaign(["shard", "--fork-commit", fork, "--shard", `${index}/30000`, "--battles", "30000", "--pool", `dataset:${dataset}`, "--out", shardOut], root, (l) => console.error(l), { native: native as never });
  appendFileSync(out, `${JSON.stringify({ index, runs: log })}\n`);
}
