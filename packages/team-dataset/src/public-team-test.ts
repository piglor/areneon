// A frozen pair on whole public teams, for `python -m areneon_ml.loop public-test` (docs/public-teams.md). It plays the scripted opponents and,
// when one is named, another frozen pair. Both sides play the same teams from both seats, on closed sheets.
//
// Teams whose spreads were all published and teams with a completed one are paired among themselves, so there is a result on published teams
// alone. The pairs and the battle seeds follow from the snapshot, so every network is tested on the same games.
//
// The answer names no team. A pair of teams is told as the numbers of their groups (teams that share species), because results within a group
// are not independent and the interval has to know. A failure is a fixed code: an engine's own words could quote a team.

import { readFileSync } from "node:fs";
import {
  canonicalTeamHash, type Engine, engineDataHash, type FrozenPair, loadEngine, playPrivateTest, PrivateTestRefusal, type PrivateTestSeams, type PrivateTestSources, readEngineDataAny, readTrainingRunConfig, recordHash,
  withFrozenPairs,
} from "@areneon/showdown-bridge";
import { type PublicTeams, PublicTeamRefusal, readPublicTeams, reportOf } from "./public-teams.ts";

/** What the Python command asks, one JSON value on stdin. It has verified both run directories. */
export interface PublicTestRequest {
  config: string;
  engine_data: string;
  worker_python: string;
  snapshots_root: string;
  snapshot_hash: string;
  /** Every team (for networks that never saw the snapshot), or the held-out ones. */
  side: "all" | "holdout";
  /** Play at most this many pairs of each part; null: all. */
  max_pairs: number | null;
  generation: number;
  manifest_sha256: string;
  pair: FrozenPair & { policy_ids: { sample: string; argmax: string } };
  opponent: (FrozenPair & { policy_ids: { sample: string; argmax: string } }) | null;
}

export const SPREADS = ["published", "completed"] as const;

/** One opponent in one mode on one part of the teams. `pairs` holds both group numbers and the candidate's half-games, 0 to 4. */
export interface PublicTestMatch {
  match_id: string;
  spreads: (typeof SPREADS)[number];
  opponent_policy_id: string;
  wins: number;
  ties: number;
  losses: number;
  forfeits: number;
  pairs: [number, number, number][];
}

export interface PublicTestAnswer {
  format_id: string;
  snapshot_hash: string;
  side: "all" | "holdout";
  /** Teams of this side by where their spreads come from, and those left out for an ability the run never plays. */
  teams: { published: number; completed: number; excluded_ability: number };
  not_covered_by_holdout: ReturnType<typeof reportOf>["not_covered_by_holdout"];
  matches: PublicTestMatch[];
}

type Entry = PublicTeams["teams"][number];

/** The salt of the pairing and the seeds: the snapshot's own, so a rerun and another network play the same games. */
const saltOf = (snapshot_hash: string, spreads: string): string => recordHash(["public-team-test/1", snapshot_hash, spreads]);

export async function playPublicTest(request: PublicTestRequest, sources: Pick<PrivateTestSources, "belief_worlds" | "belief_features">, ports: PrivateTestSeams & { engine?: Engine; today?: string } = {}): Promise<PublicTestAnswer> {
  const engine = ports.engine ?? loadEngine(process.env.SHOWDOWN_DIR || undefined);
  const config = readTrainingRunConfig(JSON.parse(readFileSync(request.config, "utf8")));
  const today = ports.today ?? new Date().toISOString().slice(0, 10);
  const snapshot = readPublicTeams({ engine, format_id: config.format_id, root: request.snapshots_root, snapshot_hash: request.snapshot_hash, today });
  const side = snapshot.teams.filter((team) => request.side === "all" || team.row.holdout);
  const playable = side.filter((team) => !team.sets.some((set) => config.generation.excluded_abilities.includes(set.ability)));
  const parts = SPREADS.map((spreads) => ({ spreads, teams: playable.filter((team) => team.row.spreads.every((one) => one === "published") === (spreads === "published")) }));
  if (parts.every(({ teams }) => teams.length < 2)) throw new PrivateTestRefusal("too_few_teams");
  const { policy_ids, ...pair } = request.pair;
  const frozen = {
    engine, config, ...pair, engine_data_file: request.engine_data, engine_data_hash: engineDataHash(readEngineDataAny(JSON.parse(readFileSync(request.engine_data, "utf8")))), worker_python: request.worker_python,
    ...(request.opponent === null ? {} : { opponent: request.opponent }),
  };
  const matches = await withFrozenPairs(frozen, sources, ports, async (pairs) => {
    const found: PublicTestMatch[] = [];
    for (const { spreads, teams } of parts) {
      // The same six sets in another order are one team here.
      const byHash = new Map<string, Entry>(teams.map((team) => [canonicalTeamHash(team.sets), team]));
      const most = Math.min(Math.floor(byHash.size / 2), request.max_pairs ?? Infinity);
      if (most === 0) continue;
      const group = (hash: string): number => (byHash.get(hash) as Entry).group;
      const rows = new Map<string, PublicTestMatch["pairs"]>();
      const { record } = await playPrivateTest({
        engine, config, generation: request.generation, generation_manifest_sha256: request.manifest_sha256, checkpoints: pair.checkpoints, policy_ids, candidate_data_class: "synthetic", ...pairs,
        teams: [...byHash].map(([canonical_team_hash, team]) => ({ canonical_team_hash, sets: team.sets })), source: { kind: "snapshot", snapshot_hash: request.snapshot_hash }, subset: request.side,
        salt: saltOf(request.snapshot_hash, spreads), max_pairs: most,
        on_pair: ({ match_id, teams: [a, b], halves }) => void rows.set(match_id, [...(rows.get(match_id) ?? []), [group(a), group(b), halves]]),
      });
      for (const match of record.matches) {
        const { match_id, opponent_policy_id, wins, ties, losses } = match;
        found.push({ match_id, spreads, opponent_policy_id, wins, ties, losses, forfeits: match.forfeits.reduce((sum, { count }) => sum + count, 0), pairs: rows.get(match_id) as PublicTestMatch["pairs"] });
      }
    }
    return found;
  });
  const count = (spreads: string): number => (parts.find((part) => part.spreads === spreads) as (typeof parts)[number]).teams.length;
  return {
    format_id: config.format_id, snapshot_hash: request.snapshot_hash, side: request.side,
    teams: { published: count("published"), completed: count("completed"), excluded_ability: side.length - playable.length },
    not_covered_by_holdout: reportOf(snapshot).not_covered_by_holdout, matches,
  };
}

/** The words of a failure that may be shown: a refusal's own, else nothing about it. */
export const publicTestFailure = (error: unknown): string => (error instanceof PublicTeamRefusal || error instanceof PrivateTestRefusal ? error.message : "public-test: failed");
