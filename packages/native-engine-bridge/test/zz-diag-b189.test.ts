/* eslint-disable @typescript-eslint/no-non-null-assertion */
// TEMPORARY diagnostic (to be removed): print both sides of search-fidelity/b189 around the first channel difference.
import type { BattleBackend, BattleStepOutput, BattleTrace } from "@areneon/differential/battle";
import { compareBattles } from "@areneon/differential/battle";
import { committedBattles, recordBattleTrace } from "@areneon/showdown-bridge";
import { expect, it } from "vitest";
import { nativeBattleBackend } from "../src/index.ts";
import { COMMIT, engine, HAVE_NATIVE, nativeCommand } from "./support.ts";

(HAVE_NATIVE ? it : it.skip)("prints b189", async () => {
  const found = committedBattles(["search-fidelity"]).find((b) => b.spec.battle_id === "search-fidelity/b189");
  expect(found).toBeDefined();
  const trace = (await recordBattleTrace(engine, found!.spec)).trace as unknown as BattleTrace;
  for (const mode of ["natural", "forced"] as const) {
    const inner = nativeBattleBackend(engine, { command: nativeCommand(), backend_commit: COMMIT, mode });
    const seen: BattleStepOutput[] = [];
    const wrapped = {
      ...inner,
      start: (i: never) => { const r = inner.start(i); for (const x of r) if (x.ok) seen.push((x.result as { output: BattleStepOutput }).output); return r; },
      step: (i: never) => { const r = inner.step(i); for (const x of r) if (x.ok) seen.push(x.result as BattleStepOutput); return r; },
      project: inner.project?.bind(inner),
      release: inner.release.bind(inner),
      close: inner.close.bind(inner),
    } as unknown as BattleBackend;
    const [res] = compareBattles(wrapped, [trace], 1);
    const out: string[] = [`DIAG mode=${mode} id=${trace.battle_id} difference=${JSON.stringify(res?.difference)}`];
    const d = res?.difference;
    if (d && d.seat) {
      const want = trace.steps[d.step]!.channels[d.seat].filter((l: string) => !l.startsWith("|request|"));
      const got = (seen[d.step]?.channels[d.seat] ?? []).filter((l) => !l.startsWith("|request|"));
      const at = Number(/line (\d+)/.exec(d.where)?.[1] ?? 0);
      out.push("DIAG showdown:", ...want.slice(Math.max(0, at - 5), at + 6).map((l: string, i: number) => `DIAG   S ${Math.max(0, at - 5) + i}: ${l}`));
      out.push("DIAG native:", ...got.slice(Math.max(0, at - 5), at + 6).map((l, i) => `DIAG   N ${Math.max(0, at - 5) + i}: ${l}`));
      out.push(`DIAG actions step ${d.step}: ${JSON.stringify(trace.steps[d.step]!.actions)}`);
      out.push(`DIAG teams p1: ${trace.teams.p1.map((p) => `${p.species}/${p.ability}/${p.item}/${p.moves.join(",")}`).join(" | ")}`);
      out.push(`DIAG teams p2: ${trace.teams.p2.map((p) => `${p.species}/${p.ability}/${p.item}/${p.moves.join(",")}`).join(" | ")}`);
      out.push(`DIAG all showdown lines of step ${d.step} p1: ${JSON.stringify(trace.steps[d.step]!.channels.p1.filter((l: string) => !l.startsWith("|request|")))}`);
    }
    process.stderr.write(`${out.join("\n")}\n`);
    inner.close();
  }
}, 600_000);
