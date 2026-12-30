// Not a test: what the test of the watchdog runs as a play process (`tests/ml/loop/test_watchdog_sheet_rebuild.py`).
//   node packages/team-dataset/test/trap-contradiction-play.ts first|share|fault
// It builds one Episode's sheet blocks in the real worker threads, with a rule that calls every effect harmless and a request whose trapping flag is hidden: `first` plays each candidate once,
// `share` has met them all and replays every block, `fault` is an Episode that cannot be read. It ends with code 1 when the blocks could not be built.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { isMainThread } from "node:worker_threads";
import { ACTIVE_FORMAT, activeFormatSample, type Engine, type LeaveOut, leaveOutOf, loadEngine, readTrainingRunConfig, resolveFormat, type SheetTask, type TrainingRunConfig } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { SAMPLES_DIR } from "../../showdown-bridge/src/samples.ts";
import { createBeliefFeatures } from "../src/belief-features.ts";
import { SheetPool } from "../src/sheet-pool.ts";
import { createSheetService as realService, type SheetService, type SheetServiceSpec } from "../src/sheet-service.ts";

/** The rule with every candidate already met, as in a thread that has worked for a while; `ppm` of the blocks are replayed. */
export const metRule = (ppm: number, change: Partial<LeaveOut> = {}) => (engine: Engine, format: string): LeaveOut =>
  ({ ...(leaveOutOf(engine, format) as LeaveOut), ppm, confirmed: { has: () => true } as unknown as LeaveOut["confirmed"], ...change });
/** A rule that calls every effect harmless; `share`: every candidate counts as met, and every block is replayed. */
export const blindRule = (share: boolean) => metRule(share ? 1_000_000 : 0, { clear: () => true, ...(share ? {} : { confirmed: new Set<string>() }) });

/** What each thread of the pool runs. */
export const createSheetService = (spec: SheetServiceSpec & { share?: boolean }): SheetService => realService(spec, undefined, blindRule(spec.share === true));

export function configOf(engine: Engine): TrainingRunConfig {
  const { features_hash } = createBeliefFeatures({ engine, vocabulary: goldenTeamVocabulary(), reader_sha256: readerSha256(), manifest: resolveFormat(engine, ACTIVE_FORMAT).manifest });
  const tiny = activeFormatSample(JSON.parse(readFileSync(join(SAMPLES_DIR, "v1/training-run-config/valid/tiny.json"), "utf8")) as { model: { encoder: object } });
  const options = { opponent_sheet: { feature_set: "opponent-sheet/1", feature_set_hash: features_hash } };
  return readTrainingRunConfig({ ...tiny, model: { ...tiny.model, encoder: { ...tiny.model.encoder, options } } });
}

/** The first requests of a committed battle, up to the first that shows a trap: a Mega Gengar on the other side. `hidden` takes the flag away, so the request and the engine disagree. */
export function trapTask(hidden: boolean): SheetTask {
  const battle = JSON.parse(readFileSync(new URL(`../../../fixtures/showdown/${ACTIVE_FORMAT}/random/b38.json`, import.meta.url), "utf8")) as { teams: { p1: SheetTask["team"] }; channels: { p1: { lines: string[] } } };
  const { lines } = battle.channels.p1;
  const ends = lines.flatMap((line, at) => (line.startsWith("|request|{") && !line.includes('"wait":true') ? [at + 1] : []));
  const last = ends.findIndex((end) => (lines[end - 1] as string).includes(FLAG));
  if (last < 0) throw new Error("the battle shows no trap");
  const shown = lines.slice(0, ends[last]);
  return { player: "p1", lines: hidden ? shown.map((line) => line.replaceAll(FLAG, "")) : shown, ends: ends.slice(0, last + 1), team: battle.teams.p1, regime: "closed" };
}
const FLAG = ',"maybeTrapped":true';

if (isMainThread && process.argv[1] === fileURLToPath(import.meta.url)) {
  const [kind] = process.argv.slice(2);
  const pool = new SheetPool(1, { config: configOf(loadEngine()), scenarios: "needed", share: kind === "share" } as SheetServiceSpec, import.meta.url);
  try {
    const task = trapTask(true);
    await pool.build(1, kind === "fault" ? { ...task, lines: ["|"], ends: [1] } : task);
  } catch (error) {
    console.error(`play: ${(error as Error).message}`);
    process.exitCode = 1;
  }
  await pool.close();
}
