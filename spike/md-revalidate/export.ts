// Spike (never merged): export engine data and team vocabulary of one build for several formats.
//   SHOWDOWN_DIR=... node spike/md-revalidate/export.ts OUT_DIR FORMAT...
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine } from "../../packages/showdown-bridge/src/engine.ts";
import { exportEngineData } from "../../packages/showdown-bridge/src/engine-data.ts";
import { exportTeamVocabulary } from "../../packages/showdown-bridge/src/team-vocabulary.ts";

const [outArg, ...formats] = process.argv.slice(2);
const out = outArg ?? "out";
const dir = (process.env.SHOWDOWN_DIR ?? "");
const head = execFileSync("git", ["-C", dir, "rev-parse", "HEAD"], { encoding: "utf8" }).trim();
const engine = loadEngine(dir, head);
mkdirSync(out, { recursive: true });
for (const f of formats) {
  try {
    const table = exportEngineData(engine, f);
    writeFileSync(join(out, `engine-data.${f}.json`), JSON.stringify(table, null, 2));
    const vocab = exportTeamVocabulary(engine, f, table);
    writeFileSync(join(out, `team-vocabulary.${f}.json`), JSON.stringify(vocab, null, 2));
    console.log(f, "ok", head);
  } catch (e) {
    writeFileSync(join(out, `error.${f}.txt`), String((e as Error).stack ?? e));
    console.log(f, "FAILED", (e as Error).message.slice(0, 300));
  }
}
