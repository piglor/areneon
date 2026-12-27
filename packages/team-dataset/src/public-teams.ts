// The snapshot of public tournament teams a run may train on beside its generated ones, and its reader.
//
// These are whole teams other players published: neither synthetic nor the owner's. They are handled as `private` everywhere (every file says so,
// so the data-class guard refuses to commit one), and a game with one of them is private for both players. Where each came from is recorded: the
// source, what was read and when, its terms, the decision that admits it and the day it has to be deleted. No player's name is kept: a set has no
// field for one, and a nickname is refused.
//
// A directory `<snapshot_hash>/` holds `manifest.json` and `teams.jsonl`. The hash is of the manifest, which holds the hash of the teams. The reader
// believes nothing it can compute: every team goes through the pinned validator again and the split is made again. A refusal names a rule and a
// position, never a team.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { canonicalTeamHash, type Engine, importPaste, jcs, type PokemonSet, recordHash, resolveFormat, teamHash, validateTeam } from "@areneon/showdown-bridge";

export const PUBLIC_TEAMS_FORMAT = "public-teams/1";
export const PUBLIC_TEAMS_MANIFEST = "manifest.json";
export const PUBLIC_TEAMS_FILE = "teams.jsonl";

/** Where a set's Stat Points come from: the player's own, or completed from (1) another team, (2) the same without the item, (3) usage statistics. */
export const SPREAD_ORIGINS = ["published", "same_item", "same_nature", "usage"] as const;
export type SpreadOrigin = (typeof SPREAD_ORIGINS)[number];

export const PUBLIC_TEAM_REFUSALS = {
  unreadable: "a file of the snapshot cannot be read",
  not_closed: "an object has other fields than its format",
  bad_value: "a field is not of its form",
  hash_mismatch: "the snapshot is not the one that was named",
  other_format: "the snapshot is for another format",
  other_engine: "the snapshot was made with another engine",
  expired: "a source is past the day its teams have to be deleted",
  unknown_source: "a team names a source the snapshot does not list",
  repeated: "a team or a source is there twice",
  nickname: "a set has a nickname",
  team_invalid: "a team is not legal in the format",
  points_missing: "a set has fewer Stat Points than the snapshot allows",
  split_differs: "the held-out teams are not the ones the rule gives",
  empty: "no team is left",
} as const;
export type PublicTeamRefusalCode = keyof typeof PUBLIC_TEAM_REFUSALS;

export class PublicTeamRefusal extends Error {
  override name = "PublicTeamRefusal";
  readonly code: PublicTeamRefusalCode;
  constructor(code: PublicTeamRefusalCode, position?: number) {
    super(`public-teams: ${PUBLIC_TEAM_REFUSALS[code]}${position === undefined ? "" : ` (number ${position})`}`);
    this.code = code;
  }
}

/** One source as it was read. */
export interface PublicTeamSource {
  source_id: string;
  url: string;
  /** Days, `YYYY-MM-DD`. */
  retrieved_on: string;
  delete_after: string;
  /** SHA-256 of what was read. */
  content_sha256: string;
  /** The terms as read; null: none were found. */
  terms: { url: string; sha256: string } | null;
  /** The decision that admits the source. */
  grant_ref: string;
}

/** How the held-out teams are chosen: teams that share this many species belong together, and a group is held out whole. */
export interface SplitRule {
  shared_species: number;
  holdout_ppm: number;
  seed: string;
}

export interface PublicTeamRow {
  data_class: "private";
  source_id: string;
  /** The source's own id of the team: how a request to delete it is found. */
  item_id: string;
  /** The team's place and the number of players, when the source says so. */
  result: { placing: number; players: number } | null;
  holdout: boolean;
  spreads: SpreadOrigin[];
  paste: string;
}

export interface PublicTeamsManifest {
  format: typeof PUBLIC_TEAMS_FORMAT;
  data_class: "private";
  format_id: string;
  showdown_commit: string;
  sources: PublicTeamSource[];
  split: SplitRule;
  /** The seed of the completed spreads, the least Stat Points of a set, and the usage table that was read (null: none). */
  completion: { seed: string; min_points: number; usage_table_hash: string | null };
  teams: number;
  teams_sha256: string;
}

export const fail = (code: PublicTeamRefusalCode, position?: number): never => {
  throw new PublicTeamRefusal(code, position);
};

/** `value` as an object with exactly `keys`. */
export function closed(value: unknown, keys: readonly string[], position?: number): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return fail("not_closed", position);
  if (Object.keys(value).sort().join() !== [...keys].sort().join()) fail("not_closed", position);
  return value as Record<string, unknown>;
}

const HASH = /^[0-9a-f]{64}$/;
const DAY = /^\d{4}-\d{2}-\d{2}$/;
export const SOURCE_ID = /^[a-z0-9][a-z0-9-]{0,31}$/;
export const ITEM_ID = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$/;
const SEED = /^[a-z0-9][a-z0-9./-]{0,127}$/;
const LINK = /^https:\/\/[^\s]{1,500}$/;
const REFERENCE = /^\S[^\n]{0,199}$/;

export const text = (value: unknown, pattern: RegExp, position?: number): string => (typeof value === "string" && pattern.test(value) ? value : fail("bad_value", position));
export const whole = (value: unknown, least: number, most: number, position?: number): number =>
  Number.isSafeInteger(value) && (value as number) >= least && (value as number) <= most ? (value as number) : fail("bad_value", position);
export const list = (value: unknown, position?: number): unknown[] => (Array.isArray(value) ? (value as unknown[]) : fail("bad_value", position));

export function readSources(value: unknown, today: string): PublicTeamSource[] {
  text(today, DAY);
  const sources = list(value).map((one, i) => {
    const at = i + 1;
    const raw = closed(one, ["source_id", "url", "retrieved_on", "delete_after", "content_sha256", "terms", "grant_ref"], at);
    const terms = raw.terms === null ? null : closed(raw.terms, ["url", "sha256"], at);
    const source: PublicTeamSource = {
      source_id: text(raw.source_id, SOURCE_ID, at),
      url: text(raw.url, LINK, at),
      retrieved_on: text(raw.retrieved_on, DAY, at),
      delete_after: text(raw.delete_after, DAY, at),
      content_sha256: text(raw.content_sha256, HASH, at),
      terms: terms === null ? null : { url: text(terms.url, LINK, at), sha256: text(terms.sha256, HASH, at) },
      grant_ref: text(raw.grant_ref, REFERENCE, at),
    };
    if (today > source.delete_after) fail("expired", at);
    return source;
  });
  if (new Set(sources.map((s) => s.source_id)).size !== sources.length) fail("repeated");
  return sources;
}

export function readSplitRule(value: unknown): SplitRule {
  const raw = closed(value, ["shared_species", "holdout_ppm", "seed"]);
  return { shared_species: whole(raw.shared_species, 1, 6), holdout_ppm: whole(raw.holdout_ppm, 1, 999_999), seed: text(raw.seed, SEED) };
}

export function readCompletion(value: unknown): PublicTeamsManifest["completion"] {
  const raw = closed(value, ["seed", "min_points", "usage_table_hash"]);
  return { seed: text(raw.seed, SEED), min_points: whole(raw.min_points, 1, 1000), usage_table_hash: raw.usage_table_hash === null ? null : text(raw.usage_table_hash, HASH) };
}

export function readResult(value: unknown, position: number): PublicTeamRow["result"] {
  if (value === null) return null;
  const raw = closed(value, ["placing", "players"], position);
  const players = whole(raw.players, 1, 1_000_000, position);
  return { placing: whole(raw.placing, 1, players, position), players };
}

const codeUnits = (a: string, b: string): number => Number(a > b) - Number(a < b);
export const pointsOf = (set: PokemonSet): number => Object.values(set.evs).reduce((sum, points) => sum + points, 0);
/** A team without its Stat Points: what the split reads, so a completed spread never moves a team. */
export const plainKey = (sets: readonly PokemonSet[]): string => canonicalTeamHash(sets.map((set) => ({ ...set, evs: { hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 } })));

export interface Split {
  /** The group of each team, numbered from 0. */
  group: number[];
  holdout: boolean[];
}

/** The most teams that are held out: a larger group never is. */
const mostHeldOut = (teams: number, rule: SplitRule): number => Math.floor((teams * rule.holdout_ppm) / 1_000_000);

/**
 * Teams that share `shared_species` species are one group, and so is a chain of them. The groups are taken in the order of a keyed hash, and each is
 * held out if the share is not passed by it. So a group larger than the share always trains, and the held-out part is never larger than asked for.
 */
export function splitTeams(teams: readonly (readonly PokemonSet[])[], rule: SplitRule): Split {
  const species = teams.map((team) => new Set(team.map((set) => set.species)));
  const parent = teams.map((_, i) => i);
  const root = (i: number): number => {
    let at = i;
    while (parent[at] !== at) at = parent[at] as number;
    return at;
  };
  species.forEach((mine, i) => {
    for (let j = 0; j < i; j++) if ([...(species[j] as Set<string>)].filter((one) => mine.has(one)).length >= rule.shared_species) parent[root(i)] = root(j);
  });
  const members = new Map<number, number[]>();
  teams.forEach((_, i) => members.set(root(i), [...(members.get(root(i)) ?? []), i]));
  const order = [...members.values()]
    .map((group) => ({ group, key: recordHash(["public-team-split/1", rule.seed, group.map((i) => plainKey(teams[i] as PokemonSet[])).sort(codeUnits)[0]]) }))
    .sort((a, b) => codeUnits(a.key, b.key));
  const most = mostHeldOut(teams.length, rule);
  const split: Split = { group: teams.map(() => 0), holdout: teams.map(() => false) };
  let held = 0;
  order.forEach(({ group }, number) => {
    const out = held + group.length <= most;
    if (out) held += group.length;
    for (const i of group) {
      split.group[i] = number;
      split.holdout[i] = out;
    }
  });
  return split;
}

/** One team of a verified snapshot, as a battle starts with it. */
export interface PublicTeam {
  row: PublicTeamRow;
  sets: PokemonSet[];
  hash: string;
  group: number;
}

export interface PublicTeams {
  snapshot_hash: string;
  manifest: PublicTeamsManifest;
  teams: PublicTeam[];
}

export interface ReadPublicTeamsInput {
  engine: Engine;
  format_id: string;
  /** The directory that holds `<snapshot_hash>/`. */
  root: string;
  snapshot_hash: string;
  /** Today, `YYYY-MM-DD`: a source past its last day is refused. */
  today: string;
}

function readRow(value: unknown, position: number): PublicTeamRow {
  const raw = closed(value, ["data_class", "source_id", "item_id", "result", "holdout", "spreads", "paste"], position);
  if (raw.data_class !== "private" || typeof raw.holdout !== "boolean" || typeof raw.paste !== "string") fail("bad_value", position);
  const spreads = list(raw.spreads, position);
  if (!spreads.every((one) => (SPREAD_ORIGINS as readonly unknown[]).includes(one))) fail("bad_value", position);
  return {
    data_class: "private",
    source_id: text(raw.source_id, SOURCE_ID, position),
    item_id: text(raw.item_id, ITEM_ID, position),
    result: readResult(raw.result, position),
    holdout: raw.holdout as boolean,
    spreads: spreads as SpreadOrigin[],
    paste: raw.paste as string,
  };
}

function readManifest(value: unknown, today: string): PublicTeamsManifest {
  const raw = closed(value, ["format", "data_class", "format_id", "showdown_commit", "sources", "split", "completion", "teams", "teams_sha256"]);
  if (raw.format !== PUBLIC_TEAMS_FORMAT || raw.data_class !== "private") fail("bad_value");
  return {
    format: PUBLIC_TEAMS_FORMAT,
    data_class: "private",
    format_id: text(raw.format_id, /^[a-z0-9]+$/),
    showdown_commit: text(raw.showdown_commit, /^[0-9a-f]{40}$/),
    sources: readSources(raw.sources, today),
    split: readSplitRule(raw.split),
    completion: readCompletion(raw.completion),
    teams: whole(raw.teams, 1, 1_000_000),
    teams_sha256: text(raw.teams_sha256, HASH),
  };
}

const parsed = (json: string, position?: number): unknown => {
  try {
    return JSON.parse(json);
  } catch {
    return fail("unreadable", position);
  }
};

/** The snapshot `snapshot_hash`, verified; anything that does not fit is refused. */
export function readPublicTeams(input: ReadPublicTeamsInput): PublicTeams {
  const { engine, format_id, snapshot_hash } = input;
  text(snapshot_hash, HASH);
  const file = (name: string): string => {
    try {
      return readFileSync(join(input.root, snapshot_hash, name), "utf8");
    } catch {
      return fail("unreadable");
    }
  };
  const value = parsed(file(PUBLIC_TEAMS_MANIFEST));
  if (recordHash(value) !== snapshot_hash) fail("hash_mismatch");
  const manifest = readManifest(value, input.today);
  if (manifest.format_id !== format_id) fail("other_format");
  if (manifest.showdown_commit !== engine.commit) fail("other_engine");
  const body = file(PUBLIC_TEAMS_FILE);
  if (createHash("sha256").update(body).digest("hex") !== manifest.teams_sha256) fail("hash_mismatch");
  const rows = body.split("\n").slice(0, -1).map((line, i) => readRow(parsed(line, i + 1), i + 1));
  if (rows.length !== manifest.teams) fail("bad_value");
  const known = new Set(manifest.sources.map((s) => s.source_id));
  const format = resolveFormat(engine, format_id);
  const teams = rows.map((row, i) => {
    const at = i + 1;
    if (!known.has(row.source_id)) fail("unknown_source", at);
    let sets: PokemonSet[] = [];
    try {
      sets = importPaste(engine, row.paste);
    } catch {
      fail("team_invalid", at);
    }
    if (sets.some((set) => set.name !== "")) fail("nickname", at);
    if (!validateTeam(engine, format, sets).valid) fail("team_invalid", at);
    if (row.spreads.length !== sets.length) fail("bad_value", at);
    if (sets.some((set) => pointsOf(set) < manifest.completion.min_points)) fail("points_missing", at);
    return { row, sets, hash: teamHash(sets) };
  });
  if (new Set(teams.map((t) => canonicalTeamHash(t.sets))).size !== teams.length || new Set(rows.map((r) => `${r.source_id} ${r.item_id}`)).size !== rows.length) fail("repeated");
  const split = splitTeams(teams.map((t) => t.sets), manifest.split);
  teams.forEach((team, i) => {
    if (team.row.holdout !== split.holdout[i]) fail("split_differs", i + 1);
  });
  return { snapshot_hash, manifest, teams: teams.map((team, i) => ({ ...team, group: split.group[i] as number })) };
}

/** Teams for a pool, in the order of their hashes. */
export interface PublicPool {
  snapshot_hash: string;
  teams: readonly PokemonSet[][];
  hashes: readonly string[];
}

/** The teams of one side of the split without the excluded abilities. There is no way to ask for both: a held-out team never trains. */
export function publicPool(snapshot: PublicTeams, side: "training" | "holdout", excluded_abilities: readonly string[]): PublicPool {
  const kept = snapshot.teams
    .filter((team) => team.row.holdout === (side === "holdout") && !team.sets.some((set) => excluded_abilities.includes(set.ability)))
    .sort((a, b) => codeUnits(a.hash, b.hash));
  if (kept.length === 0) fail("empty");
  return { snapshot_hash: snapshot.snapshot_hash, teams: kept.map((team) => team.sets), hashes: kept.map((team) => team.hash) };
}

interface SideCounts {
  teams: number;
  /** Teams with at least one completed spread. */
  completed_teams: number;
  groups: number;
  largest_group: number;
}

/** What may be said about a snapshot: counts and hashes, never a team. */
export interface PublicTeamsReport {
  snapshot_hash: string;
  format_id: string;
  teams: number;
  sources: { source_id: string; teams: number; delete_after: string }[];
  /** Teams whose source gives a result. */
  with_result: number;
  /** Sets by where their Stat Points come from. */
  sets: Record<SpreadOrigin, number>;
  training: SideCounts;
  holdout: SideCounts;
  /**
   * What a test on the held-out teams says nothing about: the groups too large to be held out, and their share of all teams. It is named and not
   * mended: single teams taken out of such a group would have near-copies in training, so they would not be a test.
   */
  not_covered_by_holdout: { groups: number; teams: number; share_ppm: number };
}

export function reportOf(snapshot: PublicTeams): PublicTeamsReport {
  const { manifest, teams } = snapshot;
  const side = (holdout: boolean): SideCounts => {
    const mine = teams.filter((team) => team.row.holdout === holdout);
    const sizes = new Map<number, number>();
    for (const team of mine) sizes.set(team.group, (sizes.get(team.group) ?? 0) + 1);
    return { teams: mine.length, completed_teams: mine.filter((t) => t.row.spreads.some((s) => s !== "published")).length, groups: sizes.size, largest_group: Math.max(0, ...sizes.values()) };
  };
  const origins = teams.flatMap((team) => team.row.spreads);
  const sizes = new Map<number, number>();
  for (const team of teams) sizes.set(team.group, (sizes.get(team.group) ?? 0) + 1);
  const tooLarge = [...sizes.values()].filter((size) => size > mostHeldOut(teams.length, manifest.split));
  const uncovered = tooLarge.reduce((sum, size) => sum + size, 0);
  return {
    snapshot_hash: snapshot.snapshot_hash,
    format_id: manifest.format_id,
    teams: teams.length,
    sources: manifest.sources.map((s) => ({ source_id: s.source_id, teams: teams.filter((t) => t.row.source_id === s.source_id).length, delete_after: s.delete_after })),
    with_result: teams.filter((team) => team.row.result !== null).length,
    sets: Object.fromEntries(SPREAD_ORIGINS.map((origin) => [origin, origins.filter((one) => one === origin).length])) as Record<SpreadOrigin, number>,
    training: side(false),
    holdout: side(true),
    not_covered_by_holdout: { groups: tooLarge.length, teams: uncovered, share_ppm: Math.floor((uncovered * 1_000_000) / teams.length) },
  };
}

/** One line of canonical JSON. */
export const line = (value: unknown): string => `${jcs(value as never)}\n`;
