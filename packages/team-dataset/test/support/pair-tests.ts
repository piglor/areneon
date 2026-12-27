// A pair's passed tests, as `areneon_ml.loop.pair_tests` writes them: what a campaign with a learned pair starts on. The figures are made up.
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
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

/** What to make wrong in a campaign's folder: the list's state, the state file's, its pair, or a state file the list does not name. */
export interface CampaignFault {
  list?: string;
  own?: string;
  policy_id?: string;
  unlisted?: boolean;
}

/** The ledger's arguments with the list of the campaign their files are from: every file they name, as `pair_campaign` lists it, and its state beside it. */
export function fromCampaign(args: readonly string[], fault: CampaignFault = {}): string[] {
  const where: Record<string, (k: number) => string> = {
    "--shards": (k) => `shards/shard-${k}.jsonl`,
    "--pair-tests-shards": (k) => `tests/shard-${k}.jsonl`,
    "--pair-tests": () => "pair-tests.json",
    "--pair-tests-health": () => "pair-tests.health.json",
    "--pair-tests-evaluation": () => "progress/g000001/progress.json",
    "--pair-identity": () => "pair-identity.json",
  };
  // An option given twice counts once, with its last value, as the command reads it.
  const files = args.flatMap((option, i) =>
    where[option] === undefined || args.lastIndexOf(option) !== i ? [] : (args[i + 1] as string).split(",").map((file, k) => ({ path: (where[option] as (k: number) => string)(k), size: readFileSync(file).length, sha256: createHash("sha256").update(readFileSync(file)).digest("hex") })),
  );
  const dir = mkdtempSync(join(tmpdir(), "pair-campaign-"));
  const results = JSON.parse(readFileSync(args[args.lastIndexOf("--pair-tests") + 1] as string, "utf8")) as PairTests;
  const settings = { policy_id: fault.policy_id ?? results.policy_id, fork_commit: "f".repeat(40), dataset_hash: "d".repeat(64), rule_sha256: "a".repeat(64), native_sha256: "b".repeat(64), processes: 1 };
  const state = { format: "pair-campaign/1", settings, used_ms: 1, sampled: true, test_end: 1, state: fault.own ?? "passed", cause: null, battle: fault.own === "difference" ? 7 : null, tests: {} };
  writeFileSync(join(dir, "campaign.json"), JSON.stringify(state));
  const own = { path: "campaign.json", size: 1, sha256: fault.unlisted === true ? "0".repeat(64) : sha(JSON.stringify(state)) };
  const list = join(dir, "files.json");
  const run = { schema_version: 1, data_class: "synthetic", run_key: "test-run", run_config_hash: "c".repeat(64), generation: 1, dataset_hashes: ["d".repeat(64)] };
  writeFileSync(list, JSON.stringify({ ...run, state: fault.list ?? "passed", files: [own, ...files].sort((a, b) => (a.path < b.path ? -1 : 1)) }));
  return [...args, "--pair-campaign", list];
}
