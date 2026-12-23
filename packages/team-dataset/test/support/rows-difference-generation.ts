// The play script's side of `rows-difference.python.test.ts`: the real attempt machine over a play in which a feature row of the native
// attempt differs from the pinned probe's. It reads the standing the driver handed over and writes the summary the driver reads.
//
//   node packages/team-dataset/test/support/rows-difference-generation.ts STATE.json GENERATION SUMMARY.json
import { readFileSync, writeFileSync } from "node:fs";
import { jcs } from "@areneon/showdown-bridge";
import { resumeStanding, runGeneration } from "@areneon/native-engine-bridge";
import { applyLedgerDelta } from "../../src/native-ledger-delta.ts";

const [state_path, generation, summary_path] = process.argv.slice(2) as [string, string, string];
const state = JSON.parse(readFileSync(state_path, "utf8")) as { ledger: never; ledger_delta?: never; events: { at: number }[]; last_committed?: number };
const start = resumeStanding({ ...state, ledger: state.ledger_delta ? applyLedgerDelta(state.ledger, state.ledger_delta) : state.ledger } as never);
const modes: string[] = [];
const result = await runGeneration(start, Number(generation), {
  now: () => state.events.at(-1)?.at ?? 0,
  play: ({ standing }) => {
    modes.push(standing.mode);
    return Promise.resolve({ games: [], ...(standing.mode === "native" ? { canary_failed: true, rows_differ: true } : {}) } as never);
  },
  forced: () => Promise.reject(new Error("no game differs")),
  discard: () => Promise.resolve(),
  shadow: () => Promise.resolve(null),
});
if (modes.join() !== "native,showdown") throw new Error(`the attempts played ${modes.join()}`);
writeFileSync(summary_path, `${jcs({ committed_attempt: result.committed_attempt, events: result.standing.events.slice(start.events.length) as never, history: null })}\n`);
