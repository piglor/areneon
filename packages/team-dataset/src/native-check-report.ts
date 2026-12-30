// Whether a campaign with a learned pair meets the floors its run's native engine is admitted on (`check_1` and `pair_tests` of the versioned
// native check rule): battles and steps by group, interaction classes in the pair's own steps, differences, audits, the sheet blocks the pair
// read, and the pair's own tests. The rule may allow one pair by name to miss one mark: the floor stays not met and the report says so. Fails closed: a floor whose figure is missing or could not be computed is NOT met, and says so with a
// `found` of null. Counts and fixed words only.
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import type { InteractionClasses } from "@areneon/differential/battle";
import { type CampaignBattle, type CampaignLine, type CampaignSource, comparedSteps, isUnplayable, pairBlocks } from "./native-campaign.ts";
import type { NativeCheckRule, PairExceptionRule } from "./native-check-rule.ts";

/** What the pair's test command measured (`--pair-tests`): figures, judged here, and the SHA-256 of each file they came from. Any part may be missing. */
export interface PairTests {
  format: "pair-tests/1";
  /** The policy id of the pair tested: it must be the campaign's. */
  policy_id: string;
  /** T1: whether the network health check raised an alarm for each network. */
  t1?: { preview_alarm: boolean; battle_alarm: boolean; report_sha256: string };
  t2?: { games: number; score_lower_bound_ppm: number; record_sha256: string };
  t3?: { steps_per_group: number; distance_ppm: number; scripted_distance_ppm: number; shards_sha256: string[] };
}

export class PairTestsError extends Error {
  override name = "PairTestsError";
}

type Kind = "boolean" | "count" | "share" | "hash" | "hashes";
const PARTS: Record<"t1" | "t2" | "t3", Record<string, Kind>> = {
  t1: { preview_alarm: "boolean", battle_alarm: "boolean", report_sha256: "hash" },
  t2: { games: "count", score_lower_bound_ppm: "share", record_sha256: "hash" },
  t3: { steps_per_group: "count", distance_ppm: "share", scripted_distance_ppm: "share", shards_sha256: "hashes" },
};

const isHash = (value: unknown): boolean => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
function figure(value: unknown, kind: Kind): boolean {
  if (kind === "boolean") return typeof value === "boolean";
  if (kind === "hash") return isHash(value);
  if (kind === "hashes") return Array.isArray(value) && value.length > 0 && value.every(isHash);
  return Number.isSafeInteger(value) && (value as number) >= 0 && (kind === "count" || (value as number) <= 1_000_000);
}

/** Read a pair's test results: known keys only, of this very pair. A part that is absent stays absent, and its floors are not met. */
export function readPairTests(raw: unknown, policy_id: string): PairTests {
  const r = raw as Record<string, unknown> | null;
  if (typeof r !== "object" || r === null || r.format !== "pair-tests/1" || Object.keys(r).some((k) => !["format", "policy_id", ...Object.keys(PARTS)].includes(k))) throw new PairTestsError("the pair's test results are not a pair-tests/1 document of known keys");
  if (r.policy_id !== policy_id) throw new PairTestsError("the pair's test results are of another pair than the campaign's");
  for (const [part, kinds] of Object.entries(PARTS)) {
    if (r[part] === undefined) continue;
    const p = r[part] as Record<string, unknown> | null;
    if (typeof p !== "object" || p === null || Object.keys(p).sort().join() !== Object.keys(kinds).sort().join() || !Object.entries(kinds).every(([key, kind]) => figure(p[key], kind))) throw new PairTestsError(`${part} of the pair's test results does not have exactly its figures`);
  }
  return r as unknown as PairTests;
}

/** The files a pair's tests were computed from, as far as the ledger step was given them. */
export interface PairTestFiles {
  t1?: string;
  t2?: string;
  t3?: readonly string[];
}

/** By test: its files are the ones it names, or nobody gave them, so that its figures rest on the results file alone: that is not enough for the full tier. */
export type PairTestSources = Record<"t1" | "t2" | "t3", "checked" | "not_given">;

/** Hold each given file to the hash the results name. A file that is another one, or of a test that was not measured, is refused; the message names the test, never the file. */
export function checkPairTestSources(tests: PairTests, files: PairTestFiles): PairTestSources {
  const named: Record<keyof PairTestSources, readonly string[] | undefined> = { t1: tests.t1 && [tests.t1.report_sha256], t2: tests.t2 && [tests.t2.record_sha256], t3: tests.t3?.shards_sha256 };
  const verdict = (part: keyof PairTestSources, given: readonly string[] | undefined): "checked" | "not_given" => {
    if (given === undefined) return "not_given";
    const hashes = given.map((file) => {
      try {
        return createHash("sha256").update(readFileSync(file)).digest("hex");
      } catch {
        throw new PairTestsError(`a file given for ${part} of the pair's tests cannot be read`);
      }
    });
    if (hashes.sort().join() !== [...(named[part] ?? [])].sort().join()) throw new PairTestsError(`${part} of the pair's test results was not computed from the files given for it`);
    return "checked";
  };
  return { t1: verdict("t1", files.t1 === undefined ? undefined : [files.t1]), t2: verdict("t2", files.t2 === undefined ? undefined : [files.t2]), t3: verdict("t3", files.t3) };
}

/** Battles and compared steps of one group. */
export interface GroupCount {
  battles: number;
  steps: number;
}

/** One floor: what the rule asks, what was found (null: missing) and whether it is met. */
export interface Floor {
  id: string;
  rule: "at_least" | "at_most" | "above" | "below" | "exactly";
  need: number;
  found: number | null;
  met: boolean;
}

/** The rule's exception where it was used: the pair, the mark it missed and by what decision it may play all the same. */
export interface PairException extends PairExceptionRule {
  needed_ppm: number;
}

export interface CheckOneReport {
  /** Every floor is met. A mark missed by exception is missed: this is then false. */
  met: boolean;
  /** Present when the one floor missed is the one the rule allows this very pair to miss. */
  exception?: PairException;
  floors: Floor[];
  /** By mix, the pair's battles apart by their sheets. */
  groups: Record<string, GroupCount>;
  /** Steps of each interaction class in the pair's battles alone. */
  pair_classes: Record<string, number>;
  /** Combinations of two entities acting in one step that only the pair reached, and their share of its own. Reported; decides nothing. */
  new_combinations: { pairs: number; share_ppm: number };
}

const HOLDS: Record<Floor["rule"], (x: number, need: number) => boolean> = { at_least: (x, n) => x >= n, at_most: (x, n) => x <= n, above: (x, n) => x > n, below: (x, n) => x < n, exactly: (x, n) => x === n };

function floor(id: string, rule: Floor["rule"], need: number, found: number | null | undefined): Floor {
  const n = typeof found === "number" && Number.isFinite(found) ? found : null;
  return { id, rule, need, found: n, met: n !== null && HOLDS[rule](n, need) };
}

/** The pair's own tests against the rule's marks; a figure that is missing is a mark not met. */
export function pairTestFloors(rule: NativeCheckRule, tests: PairTests | undefined): Floor[] {
  const t = rule.pair_tests;
  return [
    floor("t1_health_alarms", "at_most", 0, tests?.t1 === undefined ? null : Number(tests.t1.preview_alarm) + Number(tests.t1.battle_alarm)),
    floor("t2_games", "at_least", t.t2_games, tests?.t2?.games),
    floor("t2_score_lower_bound_ppm", "above", t.t2_score_lower_bound_above_ppm, tests?.t2?.score_lower_bound_ppm),
    floor("t3_steps_per_group", "at_least", t.t3_steps_per_group, tests?.t3?.steps_per_group),
    floor("t3_distance_ppm", "at_least", t.t3_min_distance_ppm, tests?.t3?.distance_ppm),
    floor("t3_scripted_distance_ppm", "below", t.t3_scripted_distance_below_ppm, tests?.t3?.scripted_distance_ppm),
  ];
}

/** The rule's exception, when the floors `missed` are the one it allows, of the very pair and the very figure it names. */
export function pairException(rule: NativeCheckRule, tests: PairTests, missed: readonly Floor[]): PairException | undefined {
  const { pair_exception: one } = rule;
  const [only, more] = missed;
  if (only?.id !== one.test || more !== undefined || only.found !== one.found_ppm || tests.policy_id !== one.policy_id) return undefined;
  return { ...one, needed_ppm: only.need };
}

/** What the ledger is told of the check: whether the pair's battles count for the full tier, and by which exception of which rule. */
export function checkOfLedger(check: Pick<CheckOneReport, "met" | "exception">, rule_sha256: string): { check_met: boolean; pair_exception?: PairException & { rule_sha256: string } } {
  if (check.exception === undefined) return { check_met: check.met };
  return { check_met: true, pair_exception: { ...check.exception, rule_sha256 } };
}

/** The combinations of two entities that acted in one compared step of a pair battle and in none of a scripted one. */
function newCombinations(pair: readonly CampaignBattle[], scripted: readonly CampaignBattle[]): CheckOneReport["new_combinations"] {
  const ids = new Map<string, number>();
  for (const b of [pair, scripted].flat()) for (const step of b.exercised) for (const id of step) if (!ids.has(id)) ids.set(id, ids.size);
  const n = ids.size;
  const count = (battles: readonly CampaignBattle[]): Uint32Array => {
    const seen = new Uint32Array(n * n);
    for (const b of battles) {
      for (const step of b.exercised.slice(0, comparedSteps(b))) {
        const at = step.map((id) => ids.get(id) as number).sort((x, y) => x - y);
        at.forEach((x, i) => {
          for (const y of at.slice(i + 1)) seen[x * n + y] = (seen[x * n + y] as number) + 1;
        });
      }
    }
    return seen;
  };
  const [mine, theirs] = [count(pair), count(scripted)];
  let [pairs, uses, all] = [0, 0, 0];
  mine.forEach((used, k) => {
    all += used;
    if (used > 0 && theirs[k] === 0) {
      pairs += 1;
      uses += used;
    }
  });
  return { pairs, share_ppm: all === 0 ? 0 : Math.floor((uses * 1_000_000) / all) };
}

/** Judge a campaign's fresh battles (the ledger's own, already cut to its count) by the rule; undefined for a corpus no learned pair played. */
export function checkOne(rule: NativeCheckRule, source: CampaignSource, lines: readonly CampaignLine[], classes: InteractionClasses, audits: readonly string[], tests: PairTests | undefined, sources: PairTestSources | undefined): CheckOneReport | undefined {
  const mix = source.actor_mix;
  if (mix?.pair === undefined) return undefined;
  const { check_1: need } = rule;
  const mixOf = (index: number): string => mix.mixes[index % mix.mixes.length] as string;
  const compared = lines.filter((b): b is CampaignBattle => !isUnplayable(b));
  const [pair, scripted] = [compared.filter((b) => mixOf(b.index) === "pair"), compared.filter((b) => mixOf(b.index) !== "pair")];
  const steps = (battles: readonly CampaignBattle[]): number => battles.reduce((n, b) => n + comparedSteps(b), 0);
  const groups: Record<string, GroupCount> = {};
  for (const b of compared) {
    const name = mixOf(b.index);
    const key = name !== "pair" ? name : mix.open_format !== undefined && b.format_id === mix.open_format ? "pair-open" : "pair-closed";
    const g = (groups[key] ??= { battles: 0, steps: 0 });
    g.battles += 1;
    g.steps += comparedSteps(b);
  }
  // Every class of the file, the ones no step showed included.
  const perClass = (battles: readonly CampaignBattle[]): Record<string, number> => {
    const out: Record<string, number> = Object.fromEntries(classes.classes.map((c) => [c.id, 0]));
    for (const b of battles) for (const step of b.classes.slice(0, comparedSteps(b))) for (const id of step) out[id] = (out[id] ?? 0) + 1;
    return out;
  };
  const pair_classes = perClass(pair);
  const rarest = (counts: Record<string, number>): number | null => (Object.keys(counts).length === 0 ? null : Math.min(...Object.values(counts)));
  const floors: Floor[] = [
    floor("battles", "at_least", need.min_battles, compared.length),
    floor("pair_battles", "at_least", need.min_pair_battles, pair.length),
    floor("pair_steps", "at_least", need.min_pair_steps, steps(pair)),
    floor("scripted_steps", "at_least", need.min_scripted_steps, steps(scripted)),
    floor("rarest_class_steps", "at_least", need.min_class_steps, rarest(perClass(compared))),
    floor("rarest_class_steps_of_the_pair", "at_least", need.min_pair_class_steps, rarest(pair_classes)),
    floor("differences", "at_most", need.max_differences, compared.filter((b) => b.difference !== null).length),
    floor("audits", "exactly", need.audits, audits.length),
  ];
  if (mix.pair.sheet_hash !== undefined) {
    // The draw makes exactly half of the pair's battles open; the ledger holds each battle to it. Shown here so that nobody has to infer it.
    const lost = lines.filter((b) => isUnplayable(b) && mixOf(b.index) === "pair").length;
    floors.push(floor("pair_open_battles", "at_least", Math.max(1, Math.floor((pair.length + lost) / 2) - lost), groups["pair-open"]?.battles ?? 0));
    const blocks = pairBlocks(rule, source, lines);
    const share = floor("refused_block_ppm", "at_most", rule.max_refused_block_ppm, blocks?.refused_ppm);
    floors.push({ ...share, met: blocks?.valid === true }); // decided on the integers; the share shown is rounded down
  }
  floors.push(...pairTestFloors(rule, tests));
  // The results file is not signed: a test counts here only when the files it names were given and are those files.
  for (const part of ["t1", "t2", "t3"] as const) floors.push(floor(`${part}_files_checked`, "exactly", 1, sources === undefined ? null : Number(sources[part] === "checked")));
  const missed = floors.filter((f) => !f.met);
  const exception = tests === undefined ? undefined : pairException(rule, tests, missed);
  return { met: missed.length === 0, ...(exception === undefined ? {} : { exception }), floors, groups, pair_classes, new_combinations: newCombinations(pair, scripted) };
}
