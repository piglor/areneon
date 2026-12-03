// Record the TS `damage-aware@v3` actor's decisions on committed corpora as the native port's regression set (ADR-032 L4b, #1588).
//
//   node packages/showdown-bridge/scripts/damage-aware-regression.ts [--per-corpus 12] [--max-turns 30] [--max-decisions N] [--out FILE] [--branches]
// `--branches` records the fault-injected games instead (`recordBranches`: probe refusals, failed assumed sets, flagged lines, a mirror match).
//
// For each battle of each corpus (random-play, unavailable, search-fidelity) the actor plays one seat (alternating) against
// `random-legal`, `pending-first` or itself. Every decision is recorded as the scorer was given it and as the probe answered it
// (`damage-aware-trace.ts`), with the choice and the actor's counts after it. The Rust port replays the record
// (the native loop crate's `damage_aware_regression` test) and must reproduce every choice and every count. A regression set
// only: it is drawn from committed corpora, so it is not admission evidence (ADR-030 rule 7). SHOWDOWN_DIR points at a built checkout.
import { writeFileSync } from "node:fs";
import { loadDamageAwareConfig } from "../src/damage-aware-config.ts";
import { recordBranches, recordRegression } from "../src/damage-aware-regression.ts";
import { loadEngine } from "../src/engine.ts";
import { GOLDEN_FORMAT, goldenTeamVocabulary } from "../src/golden.ts";
import { loadMechanicsConfig } from "../src/mechanics-config.ts";
import { loadRulesSnapshot } from "../src/rules-load.ts";

const flag = (name: string, fallback: number, least = 1): number => {
  const at = process.argv.indexOf(`--${name}`);
  if (at < 0) return fallback;
  const value = Number(process.argv[at + 1]);
  if (!Number.isInteger(value) || value < least) throw new Error(`--${name} needs an integer of at least ${least}`);
  return value;
};
const out = process.argv.indexOf("--out") >= 0 ? process.argv[process.argv.indexOf("--out") + 1] : undefined;

const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
const vocabulary = goldenTeamVocabulary();
const record = process.argv.includes("--branches") ? recordBranches : recordRegression;
const result = await record({
  engine,
  vocabulary,
  config: loadDamageAwareConfig("v3", vocabulary),
  mechanics: loadMechanicsConfig(GOLDEN_FORMAT),
  snapshot: loadRulesSnapshot(engine.commit),
  perCorpus: flag("per-corpus", 12),
  maxTurns: flag("max-turns", 30),
  maxDecisions: flag("max-decisions", Number.MAX_SAFE_INTEGER),
});
if (out !== undefined) writeFileSync(out, `${JSON.stringify(result)}\n`);
console.log(JSON.stringify({ games: result.games.length, decisions: result.decisions, scored: result.games.flatMap((g) => g.decisions).filter((d) => d.scored).length }));
