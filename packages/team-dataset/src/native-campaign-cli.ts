// The commands of the native campaign (`scripts/native-campaign.ts`; docs/architecture/native-battle.md):
//
//   shard  --fork-commit SHA --shard K/S --battles N --out SHARD.jsonl [--max-turns 100] [--dataset DIR] [--native-python PY --native-data DIR --native-module DIR]
//          battles K, K+S, ... below N of the fresh corpus: each recorded on the unmodified pinned engine, replayed on the native backend
//          natural-seed and forced-draw, compared at every step; one compact line per battle. Resumable: lines already in --out are kept.
//   ledger --fork-commit SHA --shards A.jsonl,B.jsonl --battles N --out LEDGER.jsonl --report REPORT.json [--regression]
//          the provisional level-2 ledger from the shards in battle order (the same bytes whatever shards the battles came from), the
//          committed battles as a regression corpus (natural-seed), and a counts report with the f estimate.
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { admissionHash, admissionLines, sha256Jcs } from "@areneon/differential";
import { type BattleBackend, battleCorpusSummary, type BattleCorpus, type BattleTrace, addBattles } from "@areneon/differential/battle";
import { type Judge, NATIVE_BATTLE_FORMAT, nativeBattleBackend } from "@areneon/native-engine-bridge";
import { type Engine, committedBattles, loadEngine } from "@areneon/showdown-bridge";
import { armPool } from "./native-engine-arm-cli.ts";
import { freshSpec, loadInteractionClasses, newBattleCorpus, poolHash, traceOf } from "./differential-battle.ts";
import { auditHashes, type CampaignBattle, campaignBattle, campaignLedger, campaignSeed, ledgerCounts } from "./native-campaign.ts";

const FORMAT = "gen9championsvgc2026regmc";
const OPTIONS = {
  "fork-commit": { type: "string" },
  shard: { type: "string" },
  shards: { type: "string" },
  battles: { type: "string" },
  out: { type: "string" },
  report: { type: "string" },
  "max-turns": { type: "string", default: "100" },
  dataset: { type: "string" },
  regression: { type: "boolean" },
  "fork-dir": { type: "string" },
  "native-python": { type: "string" },
  "native-data": { type: "string" },
  "native-module": { type: "string" },
  "native-start-ms": { type: "string", default: "30000" },
  "native-threads": { type: "string" },
} as const;

export class CampaignUsageError extends Error {
  override name = "CampaignUsageError";
}

const count = (name: string, text: string | undefined, min: number): number => {
  const value = Number(text);
  if (text === undefined || !/^\d+$/.test(text) || value < min || !Number.isSafeInteger(value)) throw new CampaignUsageError(`--${name} must be an integer of at least ${min}`);
  return value;
};

/** The lines already in a shard file (a resumed shard keeps them), one battle each. */
export function readShard(path: string): CampaignBattle[] {
  if (!existsSync(path)) return [];
  return readFileSync(path, "utf8")
    .split("\n")
    .filter((l) => l !== "")
    .map((l) => JSON.parse(l) as CampaignBattle);
}

export interface ShardPorts {
  /** Battle `index`'s trace, recorded on the pinned engine, and the milliseconds it took. */
  record(index: number): Promise<{ trace: BattleTrace; ms: number }>;
  natural: BattleBackend;
  forced: BattleBackend;
  classes: ReturnType<typeof loadInteractionClasses>;
  log?(line: string): void;
}

/** Compare battles `k, k + s, ...` below `battles`, appending a line per battle to `out` and skipping those already there. */
export async function runShard(ports: ShardPorts, shard: [number, number], battles: number, out: string): Promise<number> {
  const [k, s] = shard;
  const done = new Set(readShard(out).map((b) => b.index));
  let written = 0;
  for (let index = k; index < battles; index += s) {
    if (done.has(index)) continue;
    const { trace, ms } = await ports.record(index);
    const battle = campaignBattle(index, trace, ports.classes, ports.natural, ports.forced, ms);
    appendFileSync(out, `${JSON.stringify(battle)}\n`);
    written += 1;
    ports.log?.(`shard ${k}/${s} battle ${index}: ${battle.difference === null ? "equal" : `${battle.difference.mode} ${battle.difference.kind} at step ${battle.difference.step}`}`);
  }
  return written;
}

type Values = ReturnType<typeof parseArgs<{ options: typeof OPTIONS }>>["values"];

function nativeCommand(values: Values, repoRoot: string): { command: { bin: string; prefix: string[]; dex: string; env: Record<string, string> } } {
  const python = values["native-python"];
  const data = values["native-data"];
  const mod = values["native-module"];
  if (python === undefined || data === undefined || mod === undefined) throw new CampaignUsageError("--native-python, --native-data and --native-module are required");
  return { command: { bin: python, prefix: [join(repoRoot, "packages/native-engine-bridge/python/battle_server.py")], dex: join(data, "format", `${FORMAT}.json`), env: { PYTHONPATH: mod, ...(values["native-threads"] === undefined ? {} : { RAYON_NUM_THREADS: String(count("native-threads", values["native-threads"], 1)) }) } } };
}

export type ClosableBackend = BattleBackend & { close(): void };

/** Test seams: the native backends (default: the real ones over the Python server) and how many committed battles the regression corpus takes. */
export interface CampaignSeams {
  native?: (engine: Engine, mode: "natural" | "forced", judge: Judge) => ClosableBackend;
  regression_limit?: number;
}

const nativeOf = (engine: Engine, values: Values, repoRoot: string, seams: CampaignSeams, mode: "natural" | "forced"): ClosableBackend =>
  seams.native?.(engine, mode, "all") ?? nativeBattleBackend(engine, { ...nativeCommand(values, repoRoot), backend_commit: values["fork-commit"] as string, mode, judge: "all", start_ms: count("native-start-ms", values["native-start-ms"], 1) });

function parse(argv: readonly string[]): { mode: string; values: Values } {
  const [mode, ...rest] = argv;
  try {
    return { mode: mode ?? "", values: parseArgs({ args: rest, options: OPTIONS }).values };
  } catch (error) {
    throw new CampaignUsageError((error as Error).message);
  }
}

export async function runCampaign(argv: readonly string[], repoRoot: string, log: (line: string) => void = () => undefined, seams: CampaignSeams = {}): Promise<unknown> {
  const { mode, values } = parse(argv);
  if (mode !== "shard" && mode !== "ledger") throw new CampaignUsageError("campaign: shard | ledger");
  const fork = values["fork-commit"];
  if (fork === undefined || !/^[0-9a-f]{40}$/.test(fork)) throw new CampaignUsageError("--fork-commit is 40 lower-case hex digits");
  const battles = count("battles", values.battles, 1);
  if (values.out === undefined) throw new CampaignUsageError("--out is required");
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const pool = armPool(engine, values.dataset);
  const classes = loadInteractionClasses();
  if (mode === "shard") {
    const parts = (values.shard ?? "").split("/").map(Number);
    const [k, s] = parts as [number, number];
    if (parts.length !== 2 || !Number.isSafeInteger(k) || !Number.isSafeInteger(s) || s < 1 || k < 0 || k >= s) throw new CampaignUsageError("--shard is K/S with 0 <= K < S");
    const maxTurns = count("max-turns", values["max-turns"], 1);
    const seed = campaignSeed({ backend_commit: fork });
    const natural = nativeOf(engine, values, repoRoot, seams, "natural");
    const forced = nativeOf(engine, values, repoRoot, seams, "forced");
    try {
      const record = async (index: number): Promise<{ trace: BattleTrace; ms: number }> => {
        const t0 = performance.now();
        const trace = await traceOf(engine, freshSpec(seed, pool, index, FORMAT, maxTurns));
        return { trace, ms: performance.now() - t0 };
      };
      const written = await runShard({ record, natural, forced, classes, log }, [k, s], battles, values.out);
      return { written };
    } finally {
      natural.close();
      forced.close();
    }
  }
  if (values.shards === undefined || values.report === undefined) throw new CampaignUsageError("ledger needs --shards and --report");
  const forkDir = values["fork-dir"] ?? join(repoRoot, "vendor/ninjask");
  const fresh = values.shards.split(",").flatMap((file) => readShard(file));
  const regression: BattleCorpus[] = [];
  if (values.regression === true) regression.push(await regressionCorpus(engine, values, repoRoot, seams, classes));
  const backend = { kind: "native-battle", backend_format: NATIVE_BATTLE_FORMAT, backend_commit: fork };
  const { ledger, corpus, native_share_ppm } = campaignLedger({ backend, showdown_commit: engine.commit, fresh, battles, pool_hash: poolHash(pool), classes, audits: auditHashes(forkDir), regression });
  writeFileSync(values.out, admissionLines(ledger));
  const sum = (pick: (b: CampaignBattle) => number): number => fresh.slice(0, battles).reduce((n, b) => n + pick(b), 0);
  const report = {
    admission_hash: admissionHash(ledger),
    tier: ledger.tier,
    audits: ledger.audits,
    fresh: { ...(battleCorpusSummary(corpus) as object), entities: undefined },
    native_share_ppm,
    cost_ms: { record: sum((b) => b.ms.record), natural: sum((b) => b.ms.natural), forced: sum((b) => b.ms.forced) },
    regression: regression.map((c) => ({ id: c.tally.spec.id, battles: c.battles, steps: c.steps, differences: c.differences.length })),
    ...ledgerCounts(ledger),
  };
  writeFileSync(values.report, `${JSON.stringify(report, null, 2)}\n`);
  return report;
}

/** The committed battles (random, unavailable, singles, search-fidelity) recorded on the pin and compared natural-seed: debugging evidence, never admission. */
async function regressionCorpus(engine: Engine, values: Values, repoRoot: string, seams: CampaignSeams, classes: ReturnType<typeof loadInteractionClasses>): Promise<BattleCorpus> {
  const specs = committedBattles(["random", "unavailable", "singles", "search-fidelity"]).slice(0, seams.regression_limit);
  const backend = nativeOf(engine, values, repoRoot, seams, "natural");
  try {
    const corpus = newBattleCorpus({ id: "regression-committed-battles", kind: "regression", seed: campaignSeed({ backend_commit: values["fork-commit"] as string }), pool: sha256Jcs(specs.map((s) => s.spec.battle_id)), battles: specs.length }, classes);
    for (let first = 0; first < specs.length; first += 16) {
      const traces: BattleTrace[] = [];
      for (const { spec } of specs.slice(first, first + 16)) traces.push(await traceOf(engine, spec));
      addBattles(corpus, classes, backend, traces, 16);
    }
    return corpus;
  } finally {
    backend.close();
  }
}
