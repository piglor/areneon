// Makes a snapshot of public tournament teams (`public-teams.ts`) from an intake file: what a source gave, brought into one form by hand or by a
// source's own reader. The intake has no field for a player's name or a nickname.
//
// Many published teams have no Stat Points. The engine calls such a team legal and would play it as it is, far weaker than its player's. So a set
// below `min_points` is completed or its team is left out, never kept. The Stat Points come from the first of these that has any:
//   1. `same_item`:   published sets of the same species, nature and item;
//   2. `same_nature`: published sets of the same species and nature;
//   3. `usage`:       the usage table's spreads of the same species and nature, by their weight.
// In 1 and 2 only the sets that share the most moves are asked: the nature and the moves say what a Pokemon is for. A draw seeded by the team's
// source, id and slot decides between the rest. Only teams that train give their Stat Points: a held-out team never leaves a trace in training.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { canonicalTeamHash, type Engine, exportPaste, importPaste, type PokemonSet, recordHash, resolveFormat, type TeamVocabulary, type UsageWeightTable, validateTeam } from "@areneon/showdown-bridge";
import {
  closed, fail, ITEM_ID, line, list, plainKey, pointsOf, PUBLIC_TEAMS_FILE, PUBLIC_TEAMS_FORMAT, PUBLIC_TEAMS_MANIFEST, type PublicTeamRow, type PublicTeamsManifest, type PublicTeamSource, readCompletion, readResult,
  readSources, readSplitRule, SOURCE_ID, splitTeams, type SplitRule, type SpreadOrigin, text, whole,
} from "./public-teams.ts";

export const PUBLIC_TEAMS_INTAKE_FORMAT = "public-teams-intake/1";
const STATS = ["hp", "atk", "def", "spa", "spd", "spe"] as const;
type Points = PokemonSet["evs"];
/** A name of the game as a source writes it; whether it exists is the engine's to say. */
const NAME = /^[\p{L}\p{N}][\p{L}\p{N} .:'’%-]{0,39}$/u;

interface IntakeTeam {
  source_id: string;
  item_id: string;
  result: PublicTeamRow["result"];
  sets: PokemonSet[];
}

export interface PublicTeamsIntake {
  format_id: string;
  sources: PublicTeamSource[];
  split: SplitRule;
  completion: PublicTeamsManifest["completion"];
  teams: IntakeTeam[];
}

function readSet(value: unknown, at: number): PokemonSet {
  const raw = closed(value, ["species", "item", "ability", "nature", "gender", "moves", "stat_points"], at);
  const points = raw.stat_points === null ? null : closed(raw.stat_points, STATS, at);
  return {
    name: "",
    species: text(raw.species, NAME, at),
    item: raw.item === null ? "" : text(raw.item, NAME, at),
    ability: text(raw.ability, NAME, at),
    nature: text(raw.nature, NAME, at),
    gender: raw.gender === null ? "" : text(raw.gender, /^[MFN]$/, at),
    moves: list(raw.moves, at).map((move) => text(move, NAME, at)),
    evs: Object.fromEntries(STATS.map((stat) => [stat, points === null ? 0 : whole(points[stat], 0, 1000, at)])) as unknown as Points,
  } as PokemonSet;
}

/** The intake file's value, closed. `stat_points: null` says that the source gives none. */
export function readIntake(value: unknown, today: string): PublicTeamsIntake {
  const raw = closed(value, ["format", "data_class", "format_id", "sources", "split", "completion", "teams"]);
  if (raw.format !== PUBLIC_TEAMS_INTAKE_FORMAT || raw.data_class !== "private") fail("bad_value");
  const sources = readSources(raw.sources, today);
  const known = new Set(sources.map((s) => s.source_id));
  const teams = list(raw.teams).map((one, i) => {
    const at = i + 1;
    const team = closed(one, ["source_id", "item_id", "result", "sets"], at);
    const source_id = text(team.source_id, SOURCE_ID, at);
    if (!known.has(source_id)) fail("unknown_source", at);
    return { source_id, item_id: text(team.item_id, ITEM_ID, at), result: readResult(team.result, at), sets: list(team.sets, at).map((set) => readSet(set, at)) };
  });
  if (new Set(teams.map((t) => `${t.source_id} ${t.item_id}`)).size !== teams.length) fail("repeated");
  return { format_id: text(raw.format_id, /^[a-z0-9]+$/), sources, split: readSplitRule(raw.split), completion: readCompletion(raw.completion), teams };
}

/** Teams of the intake that are not in the snapshot, by cause. */
export interface LeftOut {
  /** The engine does not read the team or calls it illegal. */
  not_legal: number;
  /** The same team is there already; of two that differ only in that one lacks Stat Points, the published one stays. */
  repeated: number;
  /** A set has no Stat Points and nothing to complete them from. */
  no_spread: number;
}

export interface BuildPublicTeamsInput {
  engine: Engine;
  intake: PublicTeamsIntake;
  /** The usage table the intake names by hash, with the vocabulary it was read against (its Mega formes are entries of their own). */
  usage?: { table: Pick<UsageWeightTable, "species">; hash: string; vocabulary: Pick<TeamVocabulary, "roster"> };
}

export interface BuiltPublicTeams {
  snapshot_hash: string;
  manifest: string;
  teams: string;
  left_out: LeftOut;
}

const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
const byItem = (set: PokemonSet): string => [set.species, set.nature, set.item].join("|");
const byNature = (set: PokemonSet): string => [set.species, set.nature].join("|");

interface Weighed {
  points: Points;
  weight: number;
}

/** One of `from` by weight, by the hash of `key`. */
function drawn(from: readonly Weighed[], key: unknown): Points {
  const total = from.reduce((sum, one) => sum + one.weight, 0);
  let left = Number(BigInt(`0x${recordHash(key).slice(0, 16)}`) % BigInt(total));
  // the weights add up to more than `left`, so one of them always takes it
  return (from.find((one) => (left -= one.weight) < 0) as Weighed).points;
}

export function buildPublicTeams(input: BuildPublicTeamsInput): BuiltPublicTeams {
  const { engine, intake, usage } = input;
  const { min_points, seed } = intake.completion;
  if (intake.completion.usage_table_hash !== (usage?.hash ?? null)) fail("hash_mismatch");
  const format = resolveFormat(engine, intake.format_id);
  const left_out: LeftOut = { not_legal: 0, repeated: 0, no_spread: 0 };
  const missing = (set: PokemonSet): boolean => pointsOf(set) < min_points;
  /** The team as a battle starts with it, or null. */
  const judged = (paste: string): PokemonSet[] | null => {
    try {
      const sets = importPaste(engine, paste);
      return validateTeam(engine, format, sets).valid ? sets : null;
    } catch {
      return null;
    }
  };

  // Teams with all their Stat Points first, so that they are the ones that stay; then by source and id, so the intake's order changes nothing.
  const given = intake.teams
    .map((team) => ({ ...team, whole: !team.sets.some(missing), key: `${team.source_id} ${team.item_id}` }))
    .sort((a, b) => Number(b.whole) - Number(a.whole) || Number(a.key > b.key) - Number(a.key < b.key));
  const seen = new Set<string>();
  const plain = new Set<string>();
  const kept: ((typeof given)[number] & { played: PokemonSet[] })[] = [];
  for (const team of given) {
    const played = judged(exportPaste(engine, team.sets));
    if (played === null) {
      left_out.not_legal++;
      continue;
    }
    const without = plainKey(played);
    if (team.whole ? seen.has(canonicalTeamHash(played)) : plain.has(without)) {
      left_out.repeated++;
      continue;
    }
    seen.add(canonicalTeamHash(played));
    plain.add(without);
    kept.push({ ...team, played });
  }

  // Which teams train is needed before a spread is taken from one. A team without a source for its spread leaves, and the split is made again.
  for (;;) {
    if (kept.length === 0) fail("empty");
    const split = splitTeams(kept.map((team) => team.played), intake.split);
    const donors = kept.flatMap((team, i) => (split.holdout[i] === true ? [] : team.played.filter((set) => !missing(set))));
    const complete = (set: PokemonSet, key: string, slot: number): { points: Points; origin: SpreadOrigin } | null => {
      if (!missing(set)) return { points: set.evs, origin: "published" };
      const draw = ["public-team-spread/1", seed, key, slot];
      for (const [origin, same] of [["same_item", byItem], ["same_nature", byNature]] as const) {
        const found = donors.filter((donor) => same(donor) === same(set)).map((donor) => ({ points: donor.evs, weight: 1, shared: donor.moves.filter((move) => set.moves.includes(move)).length }));
        const most = Math.max(...found.map((one) => one.shared));
        if (found.length > 0) return { points: drawn(found.filter((one) => one.shared === most), draw), origin };
      }
      const forme = usage?.vocabulary.roster.find((entry) => entry.required_item === toId(set.item) && entry.id.startsWith(toId(set.species)))?.id ?? toId(set.species);
      const listed = (usage?.table.species.find((one) => one.id === forme)?.spreads.entries ?? [])
        .filter((one) => one.nature === toId(set.nature))
        .map((one) => ({ points: one.stat_points as Points, weight: one.ppm }))
        .filter((one) => !missing({ ...set, evs: one.points }));
      return listed.length === 0 ? null : { points: drawn(listed, draw), origin: "usage" };
    };
    const filled = kept.map((team) => team.played.map((set, slot) => complete(set, team.key, slot)));
    const without = filled.findIndex((sets) => sets.includes(null));
    if (without >= 0) {
      kept.splice(without, 1);
      left_out.no_spread++;
      continue;
    }
    const rows = kept.map((team, i): PublicTeamRow => {
      const spreads = filled[i] as { points: Points; origin: SpreadOrigin }[];
      const paste = exportPaste(engine, team.played.map((set, slot) => ({ ...set, name: "", evs: (spreads[slot] as { points: Points }).points })));
      return { data_class: "private", source_id: team.source_id, item_id: team.item_id, result: team.result, holdout: split.holdout[i] as boolean, spreads: spreads.map((one) => one.origin), paste };
    });
    const teams = rows.map(line).join("");
    const manifest: PublicTeamsManifest = {
      format: PUBLIC_TEAMS_FORMAT,
      data_class: "private",
      format_id: intake.format_id,
      showdown_commit: engine.commit,
      sources: intake.sources,
      split: intake.split,
      completion: intake.completion,
      teams: rows.length,
      teams_sha256: createHash("sha256").update(teams).digest("hex"),
    };
    return { snapshot_hash: recordHash(manifest), manifest: line(manifest), teams, left_out };
  }
}

/** Writes `<root>/<snapshot_hash>/`, for its owner only. A snapshot that is there is left as it is: its name is its content. The manifest is written last. */
export function writePublicTeams(root: string, built: BuiltPublicTeams): void {
  const dir = join(root, built.snapshot_hash);
  if (existsSync(join(dir, PUBLIC_TEAMS_MANIFEST))) return;
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  writeFileSync(join(dir, PUBLIC_TEAMS_FILE), built.teams, { mode: 0o600 });
  writeFileSync(join(dir, PUBLIC_TEAMS_MANIFEST), built.manifest, { mode: 0o600 });
}
