// A pair's passed tests, as `areneon_ml.loop.pair_tests` writes them: what a campaign with a learned pair starts on. The figures are made up.
import { createHash } from "node:crypto";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PairTests } from "../../src/native-check-report.ts";

/** What stands in for the three files such results name, by the ledger option that takes each. */
const SOURCES = { health: "a health report", evaluation: "an evaluation record", shards: "a shard" };
const sha = (text: string): string => createHash("sha256").update(text).digest("hex");

/** The ledger's arguments that hand over those files. */
export function sourceFiles(): string[] {
  const dir = mkdtempSync(join(tmpdir(), "pair-sources-"));
  return Object.entries(SOURCES).flatMap(([name, text]) => {
    writeFileSync(join(dir, name), text);
    return [`--pair-tests-${name}`, join(dir, name)];
  });
}

export const passingTests = (policy_id: string): PairTests => ({
  format: "pair-tests/1",
  policy_id,
  t1: { preview_alarm: false, battle_alarm: false, report_sha256: sha(SOURCES.health) },
  t2: { games: 400, score_lower_bound_ppm: 700_000, record_sha256: sha(SOURCES.evaluation) },
  t3: { steps_per_group: 30_000, distance_ppm: 330_000, scripted_distance_ppm: 75_000, shards_sha256: [sha(SOURCES.shards)] },
});

/** The arguments that hand such a file to the campaign (`over`: what to change in it). */
export function passed(policy_id: string, over: Partial<PairTests> = {}): string[] {
  const file = join(mkdtempSync(join(tmpdir(), "pair-tests-")), "pair-tests.json");
  writeFileSync(file, JSON.stringify({ ...passingTests(policy_id), ...over }));
  return ["--pair-tests", file];
}
