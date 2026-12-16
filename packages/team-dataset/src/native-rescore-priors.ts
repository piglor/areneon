// The played priors of a native wave attempt: for a deterministic sample of its policy decisions the wave host leaves the probabilities the policy
// answered with (what the sampler drew from, before any truncation), as integer ppm per candidate in canonical order. They are the policy's own
// outputs, kept beside the attempt for its re-score and nowhere else: no record, hash or identity reads them.
//
// The format is closed and versioned (`native-priors/1`): a directory `rescore-priors/<attempt>/` of `*.jsonl` files (one per host process), each
// whose first line is `{"format":"native-priors/1"}` and each following line one decision `{"game","player","prior_ppm","request_seq"}` (keys sorted).
// A decision in two files, an unknown field, format or shape is refused (fail closed).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export const PRIORS_FORMAT = "native-priors/1";

export class NativePriorsError extends Error {
  override name = "NativePriorsError";
}

/** One decision's played priors. */
export interface PlayedPriors {
  game: number;
  player: "p1" | "p2";
  request_seq: number;
  prior_ppm: number[];
}

/** The key a decision is looked up by. */
export const priorsKey = (game: number, player: string, request_seq: number): string => `${game}/${player}/${request_seq}`;

/** The directory the wave host leaves an attempt's played priors in, beside the generation's other operational files. */
export const priorsDir = (out: string, attempt: number): string => join(out, "rescore-priors", String(attempt));

const count = (value: unknown): value is number => typeof value === "number" && Number.isInteger(value) && value >= 0;

/** A host process's file: the header, then one line per decision (the reference writer; the host writes the same bytes). */
export function writePriors(dir: string, name: string, entries: readonly PlayedPriors[]): void {
  mkdirSync(dir, { recursive: true });
  const lines = [JSON.stringify({ format: PRIORS_FORMAT }), ...entries.map((e) => JSON.stringify({ game: e.game, player: e.player, prior_ppm: e.prior_ppm, request_seq: e.request_seq }))];
  writeFileSync(join(dir, `${name}.jsonl`), `${lines.join("\n")}\n`);
}

/** Every decision of the attempt's files; an absent directory holds none. */
export function readPriors(dir: string): Map<string, number[]> {
  let names: string[];
  try {
    names = readdirSync(dir).filter((name) => name.endsWith(".jsonl")).sort();
  } catch {
    return new Map();
  }
  const found = new Map<string, number[]>();
  for (const name of names) {
    const lines = readFileSync(join(dir, name), "utf8").split("\n").filter((line) => line !== "");
    const [header, ...rest] = lines.map((line) => {
      try {
        return JSON.parse(line) as Record<string, unknown>;
      } catch {
        throw new NativePriorsError("a played-priors line is not JSON");
      }
    });
    if (header === undefined || Object.keys(header).join() !== "format" || header.format !== PRIORS_FORMAT) throw new NativePriorsError("a played-priors file does not start with the native-priors/1 header");
    for (const line of rest) {
      const player = line.player;
      const prior = line.prior_ppm;
      if (Object.keys(line).sort().join() !== "game,player,prior_ppm,request_seq" || !count(line.game) || !count(line.request_seq) || (player !== "p1" && player !== "p2") || !Array.isArray(prior) || prior.length === 0 || !prior.every(count)) {
        throw new NativePriorsError("a played-priors line is not a closed native-priors/1 decision");
      }
      const key = priorsKey(line.game, player, line.request_seq);
      if (found.has(key)) throw new NativePriorsError("a decision has played priors twice");
      found.set(key, prior);
    }
  }
  return found;
}
