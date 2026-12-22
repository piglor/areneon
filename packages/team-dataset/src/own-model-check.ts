// What a difference in the check with the run's own model does to a run's standing (ADR-031 erratum E31.2, Check 2), as the training
// loop asks for it: from the standing file the play script resumes from and the recorded result, the events to log and the ledger's
// change. It plays nothing and writes nothing; the loop's driver appends the events under the run lock.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { readNativeCheckResultText, sha256Jcs } from "@areneon/differential";
import { afterOwnModelCheck, type ResumeInput, resumeStanding } from "@areneon/native-engine-bridge";
import { applyLedgerDelta, type LedgerDelta, ledgerDelta } from "./native-ledger-delta.ts";

export class OwnModelCheckUsageError extends Error {
  override name = "OwnModelCheckUsageError";
}

type State = ResumeInput & { last_committed: number; ledger_delta?: LedgerDelta | null };

/** The shape of an aborted generation's summary: the driver already knows how to recover one after a crash. */
export interface Revocation {
  aborted: true;
  events: ReturnType<typeof resumeStanding>["events"];
  ledger_delta: LedgerDelta | null;
}

export function revocationOf(state: State, resultText: string, at: number): Revocation {
  const result = readNativeCheckResultText(resultText);
  const root = state.ledger;
  const ledger = state.ledger_delta === undefined || state.ledger_delta === null ? root : applyLedgerDelta(root, state.ledger_delta);
  const standing = resumeStanding({ ...state, ledger });
  const last = standing.events.at(-1);
  // The next generation's: a taint names earlier generations only, and the last committed one may hold what is revoked.
  const generation = state.last_committed + 1;
  const attempt = last?.generation === generation ? last.attempt : 1;
  const after = afterOwnModelCheck(standing, { generation, attempt, at: Math.max(at, last?.at ?? 0) }, result, sha256Jcs(result as never));
  return { aborted: true, events: after.events.slice(standing.events.length), ledger_delta: ledgerDelta(root, after.ledger) };
}

/** `--state FILE --result FILE --at SECONDS`: the revocation as one line of JSON. */
export function ownModelCheckCommand(argv: readonly string[]): string {
  const { values } = parseArgs({ args: [...argv], options: { state: { type: "string" }, result: { type: "string" }, at: { type: "string" } } });
  const { state, result, at } = values;
  if (state === undefined || result === undefined || at === undefined || !/^\d{1,15}$/.test(at)) throw new OwnModelCheckUsageError("--state FILE, --result FILE and --at SECONDS are required");
  return `${JSON.stringify(revocationOf(JSON.parse(readFileSync(state, "utf8")) as State, readFileSync(result, "utf8"), Number(at)))}\n`;
}
