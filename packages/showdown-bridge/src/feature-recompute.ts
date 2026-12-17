// The candidate feature rows of the training stream, recomputed by the game processes (ADR-022 section 4, #1185).
//
// The stream's rows are a pure function of an Episode (its channel prefix at each decision, its own team and the
// candidates), so any process may compute them. Done serially by the process that writes the stream, they were a
// tail that did not shrink with the number of game processes. Here each game process recomputes the rows of the
// Episodes it wrote, as soon as its games are done, into files of a scratch directory; the stream writer uses a
// file only when it names the Episode and the feature set it is asked for and holds one entry per decision, and
// recomputes the rows itself otherwise. The files are never part of a generation, an Episode or any contract, and
// the stream's bytes are the same with or without them (the stream writer still reads and checks every Episode).
import { existsSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";
import type { FeatureConfigs } from "./candidate-features.ts";
import { type Json, jcs } from "./canonical-json.ts";
import type { Engine } from "./engine.ts";
import { episodeHash } from "./episode.ts";
import { type AnyCandidateFeatures, configuredSetHash } from "./feature-build.ts";
import { decisionObservations, readEpisode } from "./episode-io.ts";
import { nodeSha256 } from "./player-channel.ts";
import type { SyntheticTeamHashes } from "./team-class.ts";
import { episodeFeatureRows } from "./training-loader.ts";

/** The file a process leaves the rows of one Episode in. */
const rowsFile = (dir: string, hash: string): string => join(dir, `${hash}.rows.json`);

/** One Episode stored on disk, as a game process wrote it. */
export interface RowsEpisode {
  hash: string;
  path: string;
}

/**
 * Recompute the rows of each stored Episode and leave them in `dir` (created if needed), one file per Episode.
 * An Episode that does not read back as the one its name addresses, or whose rows cannot be built, gets no file:
 * the stream writer recomputes it and gives the loader's own refusal. `stopped` is checked before each Episode.
 */
export async function writeFeatureRows(
  { engine, configs, known_synthetic }: { engine: Engine; configs: FeatureConfigs; known_synthetic: SyntheticTeamHashes },
  episodes: readonly RowsEpisode[],
  dir: string,
  stopped: () => boolean = () => false,
): Promise<number> {
  mkdirSync(dir, { recursive: true });
  const setHash = configuredSetHash(engine, configs);
  const reader = readFeatureRows(engine, configs, dir);
  let written = 0;
  for (const { hash, path } of episodes) {
    if (stopped()) break;
    try {
      const episode = await readEpisode(JSON.parse(readFileSync(path, "utf8")), { known_synthetic });
      if ((await episodeHash(episode, nodeSha256)) !== hash) continue;
      const request_seqs = (await decisionObservations(episode)).map((o) => o.identity.request_seq);
      // The play-time sidecar of this Episode (`writePlayRows`) is kept only if the reader accepts it; a stale or damaged file is rebuilt.
      if (existsSync(rowsFile(dir, hash)) && reader(hash, request_seqs) !== undefined) continue;
      const rows = await episodeFeatureRows(episode, hash, { engine, configs });
      writeFileSync(rowsFile(dir, hash), jcs({ episode_hash: hash, feature_set_hash: setHash, request_seqs, rows } as unknown as Json));
      written++;
    } catch {
      // No file: the stream writer recomputes this Episode and reports what is wrong with it, if anything.
    }
  }
  return written;
}

/**
 * The play-time sidecar (#1271): the rows the policy seat attached to its queries while the game was played, written as
 * the Episode's rows file. `played` maps a request number of the seat's channel to the rows built for it. The file is
 * written only when every decision of the Episode has rows, in the Episode's decision order; otherwise nothing is
 * written and the post-game pass (`writeFeatureRows`) or the stream writer builds them, so a game with a gap costs time
 * and never a byte. The rows are the ones the same builder makes from the same channel prefix, team and candidates, which
 * the stream writer would recompute (a test holds the file equal to the recomputation).
 */
export async function writePlayRows(
  { engine, configs }: { engine: Engine; configs: FeatureConfigs },
  episode: Parameters<typeof decisionObservations>[0],
  hash: string,
  played: ReadonlyMap<number, AnyCandidateFeatures>,
  dir: string,
  observed?: Awaited<ReturnType<typeof decisionObservations>>,
): Promise<boolean> {
  const setHash = configuredSetHash(engine, configs);
  const rows: AnyCandidateFeatures[] = [];
  const request_seqs: number[] = [];
  for (const observation of observed ?? (await decisionObservations(episode))) {
    const found = played.get(observation.identity.request_seq);
    if (found === undefined || found.feature_set_hash !== setHash) return false;
    rows.push(found);
    request_seqs.push(observation.identity.request_seq);
  }
  mkdirSync(dir, { recursive: true });
  writeFileSync(rowsFile(dir, hash), jcs({ episode_hash: hash, feature_set_hash: setHash, request_seqs, rows } as unknown as Json));
  return true;
}

/**
 * The reader for `TrainingInput.features.precomputed`: the rows `writeFeatureRows` left for an Episode, or undefined
 * when there is no file, it is not for this Episode and this feature set, or it does not parse (then the rows are
 * recomputed, so a stale or damaged file can cost time but never change a byte).
 */
export function readFeatureRows(engine: Engine, configs: FeatureConfigs, dir: string): (hash: string, request_seqs: readonly number[]) => AnyCandidateFeatures[] | undefined {
  const setHash = configuredSetHash(engine, configs);
  return (hash, request_seqs) => {
    try {
      const found = JSON.parse(readFileSync(rowsFile(dir, hash), "utf8")) as { episode_hash?: unknown; feature_set_hash?: unknown; request_seqs?: unknown; rows?: unknown };
      if (found.episode_hash !== hash || found.feature_set_hash !== setHash || !Array.isArray(found.rows)) return undefined;
      // Each row belongs to the request the Episode's decision at that place answers.
      if (!Array.isArray(found.request_seqs) || found.request_seqs.length !== request_seqs.length || found.request_seqs.some((seq, i) => seq !== request_seqs[i])) return undefined;
      const rows = found.rows as AnyCandidateFeatures[];
      return rows.every((row) => row.feature_set_hash === setHash) ? rows : undefined;
    } catch {
      return undefined;
    }
  };
}

/** One row of a play-time sidecar that is not the pinned probe's row: the Episode, the request the row belongs to, and its place among the decisions. Never a value. */
export interface SidecarRowsDifference {
  episode_hash: string;
  request_seq: number | null;
  index: number;
}

/** What the probe-rows shadow saw: Episodes and rows compared, Episodes with no usable sidecar (not compared), the differences, and the time the recomputation took. */
export interface SidecarRowsReport {
  episodes: number;
  rows: number;
  without_sidecar: number;
  differences: SidecarRowsDifference[];
  ms: number;
}

/**
 * The probe-rows shadow (M-B PD, #1539): recompute the rows of each Episode with the pinned probe only (`episodeFeatureRows`, the post-game path) and compare
 * them byte for byte (the JCS of each row) with the play-time sidecar `writePlayRows` left. An Episode whose sidecar is missing or that the stream writer would
 * not accept (`readFeatureRows`) is counted, not compared: the stream recomputes it, so no byte of the stream depends on it. An Episode that does not read
 * back as the one its name addresses throws: the stream writer would refuse it too.
 */
export async function compareSidecarRows(
  { engine, configs, known_synthetic }: { engine: Engine; configs: FeatureConfigs; known_synthetic: SyntheticTeamHashes },
  episodes: readonly RowsEpisode[],
  dir: string,
): Promise<SidecarRowsReport> {
  const reader = readFeatureRows(engine, configs, dir);
  const report: SidecarRowsReport = { episodes: episodes.length, rows: 0, without_sidecar: 0, differences: [], ms: 0 };
  for (const { hash, path } of episodes) {
    // the whole per-Episode body is the shadow's cost: read, hash, observations, sidecar read, recomputation and compare
    const t0 = performance.now();
    const episode = await readEpisode(JSON.parse(readFileSync(path, "utf8")), { known_synthetic });
    if ((await episodeHash(episode, nodeSha256)) !== hash) throw new Error("an Episode does not read back as the one its name addresses");
    const request_seqs = (await decisionObservations(episode)).map((o) => o.identity.request_seq);
    const played = reader(hash, request_seqs);
    if (played === undefined) {
      report.without_sidecar++;
      report.ms += performance.now() - t0;
      continue;
    }
    const pinned = await episodeFeatureRows(episode, hash, { engine, configs });
    const count = Math.max(played.length, pinned.length);
    report.rows += count;
    for (let index = 0; index < count; index++) {
      const [mine, theirs] = [played[index], pinned[index]];
      if (mine === undefined || theirs === undefined || jcs(mine as unknown as Json) !== jcs(theirs as unknown as Json)) {
        report.differences.push({ episode_hash: hash, request_seq: request_seqs[index] ?? null, index });
        break;
      }
    }
    report.ms += performance.now() - t0;
  }
  report.ms = Math.round(report.ms);
  return report;
}
