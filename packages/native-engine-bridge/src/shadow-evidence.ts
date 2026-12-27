// The shadow check of a generation whose games are replayed in several places. Each game's replay is compared where it was played (`runShadow` over that one
// game) and leaves its evidence; whoever decides joins the evidence of the generation's one sample. The joined report is the one `runShadow` gives for the
// whole sample in one place, so the ledger takes the same corpus however the games were split.
//
// The evidence is stored as text: a header line `{"format":"shadow-evidence/1"}`, then one JCS line per game. The format is closed; a line of another shape is
// refused, with fixed words that quote no value.
import { type CorpusTally, type Difference, jcs, type Json, newTally } from "@areneon/differential";
import type { BattleCorpusDifference } from "@areneon/differential/battle";
import type { ForcedOutcome } from "./classify.ts";
import { type Exposure, exposureOf } from "./exposure.ts";
import { REFERENCE_LIMIT, shadowCorpus, type ShadowInput, type ShadowReport } from "./shadow.ts";

export const SHADOW_EVIDENCE_FORMAT = "shadow-evidence/1";

export class ShadowEvidenceError extends Error {
  override name = "ShadowEvidenceError";
}

/** One replayed game: the counts of its steps as a corpus of its own, and what differed. */
export interface GameEvidence {
  game: string;
  /** The pinned reference could not replay the game: its one item is a difference in every entity. */
  limited: boolean;
  steps: number;
  /** The compared steps' keys, in order. */
  keys: string[];
  /** By entity: present, exercised, equal, differing, and the position of the first difference (null: none). Sorted by entity. */
  entities: [string, number, number, number, number, number | null][];
  differences: Difference[];
  /** The game's first difference. */
  difference: Omit<BattleCorpusDifference, "battle_id"> | null;
  /** Of a game that differs: how the native engine's replay with the reference's draws compares. */
  forced: ForcedOutcome | null;
}

/** The evidence in a report over one game. */
export function gameEvidence(report: ShadowReport, forced: ForcedOutcome | null): GameEvidence {
  const [game, ...more] = report.sample;
  const { tally } = report;
  if (game === undefined || more.length > 0 || tally.count_mismatches > 0) throw new ShadowEvidenceError("the evidence of a game is a report over that one game");
  const [found] = report.differences;
  if ((found === undefined) !== (forced === null)) throw new ShadowEvidenceError("a game that differs, and no other, was replayed with forced draws");
  const { battle_id: _game, ...difference } = found ?? { battle_id: game };
  return {
    game,
    limited: report.reference_limit.length > 0,
    steps: report.steps,
    keys: [...tally.keys],
    entities: [...tally.entities].map(([id, e]): GameEvidence["entities"][number] => [id, e.present, e.exercised, e.equal, e.differing, e.first_difference]).sort(([a], [b]) => (a < b ? -1 : 1)),
    differences: tally.differences,
    difference: found === undefined ? null : (difference as Omit<BattleCorpusDifference, "battle_id">),
    forced,
  };
}

function add(tally: CorpusTally, one: GameEvidence): void {
  const offset = tally.items;
  tally.items += one.keys.length;
  for (const key of one.keys) {
    tally.keys.push(key);
    tally.seen.add(key);
  }
  for (const [id, present, exercised, equal, differing, first] of one.entities) {
    const row = tally.entities.get(id) ?? { present: 0, exercised: 0, equal: 0, differing: 0, first_difference: null };
    row.present += present;
    row.exercised += exercised;
    row.equal += equal;
    row.differing += differing;
    row.first_difference ??= first === null ? null : first + offset;
    tally.entities.set(id, row);
  }
  tally.differences.push(...one.differences.map((d) => ({ ...d, position: d.position + offset })));
}

export type JoinInput = Pick<ShadowInput, "generation" | "attempt" | "plan_hash" | "games" | "ledger" | "routing_format">;

/** The report over `sample` (in the games' order) from each game's evidence; null when the generation has no native game. */
export function joinEvidence(input: JoinInput, sample: readonly string[], evidence: ReadonlyMap<string, GameEvidence>): ShadowReport | null {
  if (input.games.length === 0) return null;
  const found = sample.map((id) => {
    const one = evidence.get(id);
    if (one === undefined) throw new ShadowEvidenceError("a game of the shadow sample has no evidence");
    return one;
  });
  const tally = newTally(shadowCorpus(input, sample));
  // As in one place: the compared games first, then those the reference could not replay.
  for (const limited of [false, true]) for (const one of found) if (one.limited === limited) add(tally, one);
  const report: ShadowReport & { exposure?: Exposure } = {
    generation: input.generation,
    attempt: input.attempt,
    sample: [...sample],
    tally,
    differences: found.flatMap((one) => (one.difference === null ? [] : [{ battle_id: one.game, ...one.difference }])),
    reference_limit: found.filter((one) => one.limited).map((one) => one.game),
    battles: found.length,
    steps: found.reduce((sum, one) => sum + one.steps, 0),
  };
  if (input.routing_format === 2) report.exposure = exposureOf(input.ledger, input.games, sample);
  return report;
}

export const shadowEvidenceText = (evidence: readonly GameEvidence[]): string => [{ format: SHADOW_EVIDENCE_FORMAT }, ...evidence].map((line) => `${jcs(line as unknown as Json)}\n`).join("");

const isCount = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const closed = (value: Record<string, unknown>, fields: string): boolean => Object.keys(value).sort().join() === fields;
const isEntity = (value: unknown): boolean => Array.isArray(value) && value.length === 6 && typeof value[0] === "string" && value.slice(1, 5).every(isCount) && (value[5] === null || isCount(value[5]));
const isTallied = (value: unknown): boolean =>
  isObject(value) && closed(value, "entities,field,position,reason") && isCount(value.position) && typeof value.reason === "string" && typeof value.field === "string" && Array.isArray(value.entities) && value.entities.every((id) => typeof id === "string");
const isDifference = (value: unknown): boolean =>
  isObject(value) && closed(value, "kind,seat,step,where") && typeof value.kind === "string" && (value.seat === null || value.seat === "p1" || value.seat === "p2") && isCount(value.step) && typeof value.where === "string";
const FORCED: readonly unknown[] = ["equal", "differs", REFERENCE_LIMIT];

function isEvidence(value: unknown): value is GameEvidence {
  if (!isObject(value) || !closed(value, "difference,differences,entities,forced,game,keys,limited,steps")) return false;
  const { game, limited, steps, keys, entities, differences, difference, forced } = value;
  if (typeof game !== "string" || typeof limited !== "boolean" || !isCount(steps)) return false;
  if (!Array.isArray(keys) || !keys.every((key) => typeof key === "string" && /^[0-9a-f]{64}$/.test(key))) return false;
  if (!Array.isArray(entities) || !entities.every(isEntity) || !Array.isArray(differences) || !differences.every(isTallied)) return false;
  if (difference === null ? forced !== null : !isDifference(difference) || !FORCED.includes(forced)) return false;
  // One item is a difference exactly when the game differs or could not be replayed.
  return differences.length === (difference !== null || limited ? 1 : 0) && !(limited && difference !== null);
}

/** Reads the stored evidence; a game is there once. */
export function readShadowEvidence(text: string): GameEvidence[] {
  const lines = text.split("\n").filter((line) => line !== "");
  const [header, ...games] = lines.map((line): unknown => {
    try {
      return JSON.parse(line);
    } catch {
      throw new ShadowEvidenceError("a line of shadow evidence is not JSON");
    }
  });
  if (!isObject(header) || !closed(header, "format") || header.format !== SHADOW_EVIDENCE_FORMAT) throw new ShadowEvidenceError("shadow evidence starts with its format");
  if (!games.every(isEvidence)) throw new ShadowEvidenceError("a line of shadow evidence is not the evidence of a game");
  if (new Set(games.map(({ game }) => game)).size !== games.length) throw new ShadowEvidenceError("a game has shadow evidence twice");
  return games;
}
