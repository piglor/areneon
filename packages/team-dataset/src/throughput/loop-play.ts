// What the two loop-play arms of the M-A comparison (#1539) leave beside the harness record: per game, the engine that played it and
// the decisions it made, read from the generation the play script wrote (`generation.json` and the stored Episodes). The ArmReport
// holds only totals, so the same-admitted-pool ratio, which needs the split of the native arm's decisions by engine, comes from this file.
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { jcs, type Json } from "@areneon/showdown-bridge";

export const LOOP_PLAY_FILE = "loop-play.json";
export const LOOP_PLAY_FORMAT = "loop-play/1";

export type Engine = "showdown" | "native";

export interface NativeCounts {
  native_games: number;
  routed_games: number;
  shadow_games: number;
  divergences: number;
}

export interface LoopPlay {
  format: typeof LOOP_PLAY_FORMAT;
  arm: string;
  games: number;
  decisions: number;
  /** The native arm's routing and shadow counts; null for the Showdown arm. */
  native: NativeCounts | null;
  /** The attempt that committed and the number of attempts played (native arm only). */
  committed_attempt: number | null;
  attempts: number | null;
  /** Every planned game once, by plan index: the engine that played it and the decisions of the pair's seats (0 for a forfeited game, which has no Episode). */
  per_game: { game: number; engine: Engine; decisions: number }[];
}

/** The behaviour id of the games a native generation sent to Showdown (ADR-032 section 4): `policy:` + SHA-256 of the JCS of `{native_routed_of: <the pair's id>}` (the Python twin is `routed_policy_id_of`). */
export const routedPolicyIdOf = (policyId: string): string => `policy:${createHash("sha256").update(jcs({ native_routed_of: policyId })).digest("hex")}`;

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);
const readJson = (path: string): unknown => JSON.parse(readFileSync(path, "utf8")) as unknown;

/** The decisions of the pair's seats per battle seed, from the Episodes the play stored (a seat of the pair is one whose behaviour id is `own`). */
export function decisionsBySeed(episodesDir: string, own: ReadonlySet<string>): Map<string, number> {
  const found = new Map<string, number>();
  for (const name of readdirSync(episodesDir)) {
    if (!name.endsWith(".json")) continue;
    const episode = readJson(join(episodesDir, name));
    if (!isObject(episode) || !isObject(episode.provenance) || !Array.isArray(episode.decisions)) continue;
    const collection = episode.provenance.collection;
    const seed = isObject(collection) ? collection.seed : undefined;
    if (typeof seed !== "string" || typeof episode.provenance.behaviour_policy_id !== "string" || !own.has(episode.provenance.behaviour_policy_id)) continue;
    found.set(seed, (found.get(seed) ?? 0) + episode.decisions.length);
  }
  return found;
}

export interface BuildInput {
  arm: string;
  /** The play's `--out` directory. */
  outDir: string;
  /** The pair's id, and for a native play the id the routed games carry. */
  ownIds: readonly string[];
  /** The native play's summary (the parsed `--native-summary` file), else null. */
  summary: unknown;
}

export function buildLoopPlay(input: BuildInput): LoopPlay {
  const generation = readJson(join(input.outDir, "generation.json"));
  if (!isObject(generation) || !Array.isArray(generation.games)) throw new Error("the play's generation.json has no games");
  const bySeed = decisionsBySeed(join(input.outDir, "episodes"), new Set(input.ownIds));
  const per_game = (generation.games as unknown[]).map((row) => {
    if (!isObject(row) || !Number.isSafeInteger(row.game) || typeof row.seed !== "string") throw new Error("a game row of generation.json is not in the shape the harness reads");
    return { game: row.game as number, engine: (row.engine === "native" ? "native" : "showdown") as Engine, decisions: bySeed.get(row.seed) ?? 0 };
  });
  per_game.sort((a, b) => a.game - b.game);
  const summary = isObject(input.summary) ? input.summary : null;
  const counts = summary !== null && isObject(summary.native) ? summary.native : null;
  const native: NativeCounts | null =
    counts === null
      ? null
      : (Object.fromEntries(["native_games", "routed_games", "shadow_games", "divergences"].map((key) => {
          if (!Number.isSafeInteger(counts[key]) || (counts[key] as number) < 0) throw new Error("the native summary's counts are not integers");
          return [key, counts[key]];
        })) as unknown as NativeCounts);
  return {
    format: LOOP_PLAY_FORMAT,
    arm: input.arm,
    games: per_game.length,
    decisions: per_game.reduce((sum, g) => sum + g.decisions, 0),
    native,
    committed_attempt: summary !== null && Number.isSafeInteger(summary.committed_attempt) ? (summary.committed_attempt as number) : null,
    attempts: summary !== null && Array.isArray(summary.attempts) ? summary.attempts.length : null,
    per_game,
  };
}

export const writeLoopPlay = (dir: string, play: LoopPlay): void => writeFileSync(join(dir, LOOP_PLAY_FILE), `${jcs(play as unknown as Json)}\n`);

/** The sidecar beside a record, or null when the record has none. Refuses a file of another shape. */
export function readLoopPlay(dir: string): LoopPlay | null {
  const path = join(dir, LOOP_PLAY_FILE);
  if (!existsSync(path)) return null;
  const value = readJson(path);
  if (!isObject(value) || value.format !== LOOP_PLAY_FORMAT || !Array.isArray(value.per_game) || typeof value.arm !== "string") throw new Error(`${LOOP_PLAY_FILE} is not a ${LOOP_PLAY_FORMAT} file`);
  return value as unknown as LoopPlay;
}
