// Fixtures of the shadow tests: a battle-step ledger built from a fresh tally, and shadow reports over the contract corpus's traces.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { addItem, type BackendAdmission, buildLedger, freshCorpusId, freshSeed, newTally } from "@areneon/differential";
import { type BattleStepOutput, type BattleTrace, readBattleTrace, readInteractionClasses, teamEntities } from "@areneon/differential/battle";
import { PINNED_SHOWDOWN_COMMIT } from "@areneon/showdown-bridge";
import { REFERENCE_LIMIT, runShadow, type ShadowReport } from "../src/index.ts";

export const PIN = PINNED_SHOWDOWN_COMMIT;
export const BACKEND = { kind: "native-battle", backend_format: 1, backend_commit: "c".repeat(40) };
export const AUDITS = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
const root = (path: string): string => fileURLToPath(new URL(`../../../${path}`, import.meta.url));

export const classes = readInteractionClasses(JSON.parse(readFileSync(root("config/differential/battle-interaction-classes.v1.json"), "utf8")));
export const sample = (name: string): BattleTrace => readBattleTrace(JSON.parse(readFileSync(root(`fixtures/contracts/v1/battle-trace/valid/${name}.json`), "utf8")));

interface Group {
  count: number;
  entities: string[];
  exercised?: string[];
}

/** A provisional battle-step ledger whose fresh corpus holds the groups, topped up to 200,000 items with an unexercised filler. */
export function ledgerOf(groups: Group[], poolHash = "9".repeat(64)): BackendAdmission {
  const spec = { id: freshCorpusId(BACKEND), kind: "fresh" as const, seed: freshSeed(BACKEND), pool: poolHash, battles: 20_000 };
  const tally = newTally(spec);
  const total = groups.reduce((n, g) => n + g.count, 0);
  const all = [...groups, { count: 200_000 - total, entities: ["filler:x"], exercised: [] as string[] }];
  for (const g of all) {
    for (let k = 0; k < g.count; k++) {
      const position = tally.items;
      addItem(tally, { position, key: String(position), entities: [...g.entities].sort(), exercised: [...(g.exercised ?? g.entities)].sort(), difference: null });
    }
  }
  return buildLedger({ level: "battle-step", backend: BACKEND, showdown_commit: PIN, tallies: [tally], tier: "provisional", audits: AUDITS });
}

/** What the native engine recorded for a trace when it agrees with it. */
export function echo(trace: BattleTrace): BattleStepOutput[] {
  return trace.steps.map((s, k) => {
    const last = k === trace.steps.length - 1;
    return { channels: structuredClone(s.channels), requests: structuredClone(s.requests), draws: structuredClone(s.draws), ended: last, winner: last ? trace.outcome.winner : null, turns: last ? trace.outcome.turns : 0, state_sha256: s.state_sha256 };
  });
}

export const traceNamed = (id: string): BattleTrace => ({ ...structuredClone(sample("minimal")), battle_id: id });
export const entitiesOf = (trace: BattleTrace): string[] => teamEntities(trace);

/** A shadow report over one game of the contract corpus: equal, with the first step's draws dropped (a difference), or a reference limit. */
export async function reportOf(ledger: BackendAdmission, generation: number, attempt: number, kind: "equal" | "differs" | "limit", id = `g${generation}`): Promise<ShadowReport> {
  const trace = traceNamed(id);
  const recorded = echo(trace);
  if (kind === "differs") recorded[0] = { ...(recorded[0] as BattleStepOutput), draws: [] };
  const report = await runShadow({
    generation,
    attempt,
    plan_hash: "8".repeat(64),
    games: [{ id, entities: entitiesOf(trace) }],
    ledger,
    classes,
    replay: async () => (kind === "limit" ? REFERENCE_LIMIT : trace),
    recorded: () => recorded,
    backend_commit: BACKEND.backend_commit,
  });
  return report as ShadowReport;
}
