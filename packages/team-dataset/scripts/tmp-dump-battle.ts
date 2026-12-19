/* eslint-disable @typescript-eslint/no-non-null-assertion */
// TEMPORARY (never merged): replays battles of the scripted corpus on the native engine and dumps, at each battle's first differing step,
// both engines' lines and draws, the seed and the teams. Synthetic train-md-v1 teams only.
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { DEFAULT_NATIVE_THREADS, nativeBattleBackend, nativeServerCommand } from "@areneon/native-engine-bridge";
import { ACTIVE_FORMAT, loadEngine } from "@areneon/showdown-bridge";
import { campaignSeed } from "../src/native-campaign.ts";
import { freshSpec, traceOf } from "../src/differential-battle.ts";
import { armPoolDetail } from "../src/native-engine-arm-cli.ts";
import { filterRefused, refusalsOf } from "../src/native-refusal.ts";

const [fork, dataset, python, data, mod, out, ...indexes] = process.argv.slice(2) as string[];
const root = fileURLToPath(new URL("../../..", import.meta.url));
const engine = loadEngine();
const mk = (mode: "natural" | "forced") => nativeBattleBackend(engine, { command: nativeServerCommand({ repoRoot: root, python: python as string, module: mod as string, data: data as string, format: ACTIVE_FORMAT, threads: DEFAULT_NATIVE_THREADS }), backend_commit: fork as string, mode, judge: "all", start_ms: 30000 } as never);
const asker = mk("natural");
const detail = armPoolDetail(engine, dataset);
const { pool } = filterRefused(detail.pool, refusalsOf(asker, detail.pool.teams));
const result: unknown[] = [];
for (const i of indexes) {
  const index = Number(i);
  const trace = await traceOf(engine, freshSpec(campaignSeed({ backend_commit: fork as string }), pool, index, ACTIVE_FORMAT, 100));
  for (const mode of ["natural", "forced"] as const) {
    const backend = mk(mode);
    const started = backend.start([{ battle_id: trace.battle_id, format_id: trace.format_id, seed: trace.seed, teams: { p1: [...trace.teams.p1], p2: [...trace.teams.p2] }, draws: trace.steps[0]!.draws }])[0]!;
    if (!started.ok) throw started.error;
    const handle = started.result.handle;
    const steps: unknown[] = [];
    let outStep = started.result.output;
    for (let n = 0; n < trace.steps.length; n++) {
      if (n > 0) {
        const s = trace.steps[n]!;
        const r = backend.step([{ handle, actions: s.actions, draws: s.draws }])[0]!;
        if (!r.ok) throw r.error;
        outStep = r.result;
      }
      const want = trace.steps[n]!;
      const same = JSON.stringify(want.channels.p1.filter((l) => !l.startsWith("|request|"))) === JSON.stringify(outStep.channels.p1.filter((l) => !l.startsWith("|request|"))) && JSON.stringify(want.channels.p2.filter((l) => !l.startsWith("|request|"))) === JSON.stringify(outStep.channels.p2.filter((l) => !l.startsWith("|request|")));
      if (!same) {
        steps.push({ step: n, actions: want.actions, showdown: { p1: want.channels.p1.filter((l) => !l.startsWith("|request|")), p2: want.channels.p2.filter((l) => !l.startsWith("|request|")), draws: want.draws }, native: { p1: outStep.channels.p1.filter((l) => !l.startsWith("|request|")), p2: outStep.channels.p2.filter((l) => !l.startsWith("|request|")), draws: outStep.draws } });
        break;
      }
    }
    backend.release([handle]);
    result.push({ index, mode, seed: trace.seed, teams: trace.teams, first_channel_difference: steps[0] ?? null });
  }
}
writeFileSync(out as string, JSON.stringify(result, null, 1));
