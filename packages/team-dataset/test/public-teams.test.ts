// The snapshot of public teams on synthetic ones: the committed development teams stand in for published teams, some without their Stat Points.
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { importPaste, jcs, type PokemonSet, recordHash } from "@areneon/showdown-bridge";
import { afterAll, describe, expect, it } from "vitest";
import { DATASETS_DIR } from "../src/fixtures.ts";
import { pointsOf, publicPool, PublicTeamRefusal, type PublicTeamRow, type PublicTeamsManifest, readPublicTeams, reportOf, splitTeams } from "../src/public-teams.ts";
import { type BuildPublicTeamsInput, buildPublicTeams, type BuiltPublicTeams, readIntake, writePublicTeams } from "../src/public-teams-build.ts";
import { engine, FORMAT, vocabulary } from "./support.ts";

const TODAY = "2026-12-27";
const root = mkdtempSync(join(tmpdir(), "public-teams-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));

const pastes = readFileSync(join(DATASETS_DIR(FORMAT), "fixtures-v1/teams-dev.jsonl"), "utf8").trim().split("\n").map((l) => (JSON.parse(l) as { paste: string }).paste);
/** Development teams whose sets all have 60 Stat Points or more: they play the published teams. */
const published = pastes.map((paste) => importPaste(engine, paste)).filter((team) => team.every((set) => pointsOf(set) >= 60)).slice(0, 12);
const source = (change: object = {}) => ({
  source_id: "sample", url: "https://example.invalid/teams", retrieved_on: "2026-12-26", delete_after: "2027-12-26", content_sha256: "a".repeat(64),
  terms: { url: "https://example.invalid/terms", sha256: "b".repeat(64) }, grant_ref: "a decision", ...change,
});
type RawSet = ReturnType<typeof rawSet>;
const rawSet = (set: PokemonSet, points = true) => ({
  species: set.species, item: set.item === "" ? null : set.item, ability: set.ability, nature: set.nature, gender: set.gender === "" ? null : set.gender, moves: [...set.moves],
  stat_points: points ? ({ ...set.evs } as Record<string, number>) : null,
});
const raw = (team: PokemonSet[], points = true): RawSet[] => team.map((set) => rawSet(set, points));
interface RawTeam {
  source_id: string;
  item_id: string;
  result: unknown;
  sets: unknown[];
}
const teamOf = (item_id: string, sets: unknown[], change: Partial<RawTeam> = {}): RawTeam => ({ source_id: "sample", item_id, result: null, sets, ...change });
const intakeOf = (teams: RawTeam[], change: object = {}) => ({
  format: "public-teams-intake/1", data_class: "private", format_id: FORMAT, sources: [source()],
  split: { shared_species: 5, holdout_ppm: 250_000, seed: "sample/split" }, completion: { seed: "sample/spreads", min_points: 60, usage_table_hash: null }, teams, ...change,
});
const build = (teams: RawTeam[], change: object = {}, usage?: BuildPublicTeamsInput["usage"]): BuiltPublicTeams =>
  buildPublicTeams({ engine, intake: readIntake(intakeOf(teams, change), TODAY), ...(usage === undefined ? {} : { usage }) });
const read = (built: BuiltPublicTeams, change: object = {}) => {
  writePublicTeams(root, built);
  return readPublicTeams({ engine, format_id: FORMAT, root, snapshot_hash: built.snapshot_hash, today: TODAY, ...change });
};
const rowsOf = (built: BuiltPublicTeams): PublicTeamRow[] => built.teams.trim().split("\n").map((l) => JSON.parse(l) as PublicTeamRow);
const code = (run: () => unknown): string => {
  try {
    run();
  } catch (error) {
    if (error instanceof PublicTeamRefusal) return error.code;
    throw error;
  }
  return "taken";
};
const all = published.map((team, i) => teamOf(`t${i}`, raw(team)));
const NO_HOLDOUT = { split: { shared_species: 5, holdout_ppm: 1, seed: "sample/split" } };

describe("a snapshot", () => {
  const built = build(all);
  const snapshot = read(built);

  it("has 12 teams to begin with", () => expect(published).toHaveLength(12));

  it("reads back every team with its own Stat Points", () => {
    expect(snapshot.teams).toHaveLength(12);
    expect(snapshot.teams.flatMap((t) => t.row.spreads).every((s) => s === "published")).toBe(true);
    const sum = (sets: PokemonSet[]) => JSON.stringify(sets.map((s) => s.evs));
    expect(snapshot.teams.map((t) => sum(t.sets)).sort()).toEqual(published.map(sum).sort());
    expect(built.left_out).toEqual({ not_legal: 0, repeated: 0, no_spread: 0 });
  });

  it("is the same whatever the order of the intake, and another with another seed", () => {
    expect(build([...all].reverse())).toEqual(built);
    expect(build(all, { split: { shared_species: 5, holdout_ppm: 250_000, seed: "another" } }).snapshot_hash).not.toBe(built.snapshot_hash);
  });

  it("is private in every file and readable for its owner only", () => {
    expect((JSON.parse(built.manifest) as PublicTeamsManifest).data_class).toBe("private");
    expect(rowsOf(built).every((row) => row.data_class === "private")).toBe(true);
    expect(statSync(join(root, built.snapshot_hash)).mode & 0o777).toBe(0o700);
    expect(statSync(join(root, built.snapshot_hash, "teams.jsonl")).mode & 0o777).toBe(0o600);
    writePublicTeams(root, { ...built, teams: "" }); // a snapshot that is there is not written again
    expect(read(built).teams).toHaveLength(12);
  });

  it("gives a pool of one side only, sorted by hash and without the excluded abilities", () => {
    const training = publicPool(snapshot, "training", []);
    const holdout = publicPool(snapshot, "holdout", []);
    expect(training.teams.length + holdout.teams.length).toBe(12);
    expect(holdout.teams.length).toBeGreaterThan(0);
    expect(holdout.teams.length).toBeLessThanOrEqual(3);
    expect(training.hashes.filter((hash) => holdout.hashes.includes(hash))).toEqual([]);
    expect(training.hashes).toEqual([...training.hashes].sort());
    const ability = (training.teams[0] as PokemonSet[])[0]?.ability as string;
    expect(publicPool(snapshot, "training", [ability]).teams.flat().map((s) => s.ability)).not.toContain(ability);
    expect(code(() => publicPool(snapshot, "training", training.teams.flat().map((s) => s.ability)))).toBe("empty");
  });

  it("reports counts and no team", () => {
    const report = reportOf(snapshot);
    expect(report).toMatchObject({ teams: 12, with_result: 0, sets: { published: 72, same_item: 0, same_nature: 0, usage: 0 }, sources: [{ source_id: "sample", teams: 12 }] });
    expect(report.training.teams + report.holdout.teams).toBe(12);
    const said = JSON.stringify(report);
    for (const set of published.flat()) for (const word of [set.species, set.ability, ...set.moves]) expect(said).not.toContain(word);
  });
});

describe("the split", () => {
  const variant = (team: PokemonSet[], other: PokemonSet): PokemonSet[] => [...team.slice(0, 5), other];
  const [a, b, c] = published as [PokemonSet[], PokemonSet[], PokemonSet[]];
  const fresh = [b, c].flat().filter((set) => !a.some((one) => one.species === set.species));
  const chain = [a, variant(a, fresh[0] as PokemonSet), variant(a, fresh[1] as PokemonSet)];

  it("holds a group out whole or not at all", () => {
    const teams = [...chain, ...published.slice(3)];
    const seen = new Set<boolean>();
    for (let seed = 0; seed < 30; seed++) {
      const { group, holdout } = splitTeams(teams, { shared_species: 5, holdout_ppm: 400_000, seed: `s${seed}` });
      expect(new Set(group.slice(0, 3)).size).toBe(1);
      expect(new Set(holdout.slice(0, 3)).size).toBe(1);
      expect(holdout.filter(Boolean).length).toBeLessThanOrEqual(4);
      seen.add(holdout[0] as boolean);
    }
    expect(seen).toEqual(new Set([true, false]));
  });

  it("joins teams that are linked by a third one, and only at the number of shared species", () => {
    const linked = [variant(a, fresh[0] as PokemonSet), [...a.slice(1), fresh[1] as PokemonSet], a];
    expect(new Set(splitTeams(linked, { shared_species: 5, holdout_ppm: 1, seed: "s" }).group).size).toBe(1);
    expect(new Set(splitTeams(linked, { shared_species: 6, holdout_ppm: 1, seed: "s" }).group).size).toBe(3);
  });

  it("names the share of the teams that the held-out ones say nothing about", () => {
    const some = [...chain, ...published.slice(3, 12)].map((team, i) => teamOf(`t${i}`, raw(team)));
    const at = (holdout_ppm: number) => reportOf(read(build(some, { split: { shared_species: 5, holdout_ppm, seed: "s" } })));
    // 12 teams: at 20% two may be held out, so the group of three never is; at 25% it may be, whether it is or not
    expect(at(200_000)).toMatchObject({ teams: 12, not_covered_by_holdout: { groups: 1, teams: 3, share_ppm: 250_000 } });
    expect(at(250_000).not_covered_by_holdout).toEqual({ groups: 0, teams: 0, share_ppm: 0 });
  });

  it("lets a group larger than the share train", () => {
    expect(splitTeams(chain, { shared_species: 5, holdout_ppm: 500_000, seed: "s" }).holdout).toEqual([false, false, false]);
  });
});

describe("a set without Stat Points", () => {
  const [a, b] = published as [PokemonSet[], PokemonSet[]];
  /** `a` with another last Pokemon and no Stat Points: its first five are completed from `a`. */
  const swap = (last: RawSet) => [...raw(a.slice(0, 5), false), last];
  const other = rawSet(b.find((set) => !a.some((one) => one.species === set.species || (one.item !== "" && one.item === set.item))) as PokemonSet);

  it("is completed from a published set of the same species, nature and item, and says so", () => {
    const built = build([teamOf("full", raw(a)), teamOf("bare", swap(other))], NO_HOLDOUT);
    const bare = rowsOf(built).find((row) => row.item_id === "bare") as PublicTeamRow;
    expect(bare.spreads).toEqual(["same_item", "same_item", "same_item", "same_item", "same_item", "published"]);
    const sets = importPaste(engine, bare.paste);
    expect(sets.slice(0, 5).map((set) => set.evs)).toEqual(a.slice(0, 5).map((set) => set.evs));
    expect(reportOf(read(built))).toMatchObject({ sets: { published: 7, same_item: 5 }, training: { teams: 2, completed_teams: 1 } });
  });

  it("is completed without the item when no set holds it", () => {
    const items = new Set([...a.map((set) => set.item), other.item]);
    const free = ["Leftovers", "Sitrus Berry", "Lum Berry"].find((item) => !items.has(item)) as string;
    const plainItem = a.findIndex((set, i) => i < 5 && !/ite( [XY])?$/.test(set.item));
    const sets = swap(other).map((set, i) => (i === plainItem ? { ...set, item: free } : set));
    const built = build([teamOf("full", raw(a)), teamOf("bare", sets)], NO_HOLDOUT);
    expect((rowsOf(built).find((row) => row.item_id === "bare") as PublicTeamRow).spreads[plainItem]).toBe("same_nature");
  });

  it("asks the sets that share the most moves", () => {
    const moved = (set: RawSet, points: Record<string, number>): RawSet => ({ ...set, moves: set.moves.slice(0, 1), stat_points: points });
    const first = rawSet(a[0] as PokemonSet);
    const flat = { hp: 32, atk: 2, def: 32, spa: 0, spd: 0, spe: 0 };
    for (let seed = 0; seed < 12; seed++) {
      const change = { ...NO_HOLDOUT, completion: { seed: `s${seed}`, min_points: 60, usage_table_hash: null } };
      const built = build([teamOf("full", raw(a)), teamOf("less", [moved(first, flat), ...raw(a.slice(1))]), teamOf("bare", swap(other))], change);
      const bare = rowsOf(built).find((row) => row.item_id === "bare") as PublicTeamRow;
      expect(importPaste(engine, bare.paste)[0]?.evs).toEqual((a[0] as PokemonSet).evs);
    }
  });

  it("never takes Stat Points of a held-out team", () => {
    // every pair of a full team and its bare twin is one group; the bare team of a held-out group finds no donor among the training teams
    const pairs = published.slice(0, 6).flatMap((team, i) => [teamOf(`full${i}`, raw(team)), teamOf(`bare${i}`, [...raw(team.slice(0, 5), false), rawSet((published[6 + i] as PokemonSet[]).find((set) => !team.some((one) => one.species === set.species || one.item === set.item)) as PokemonSet)])]);
    const built = build(pairs, { split: { shared_species: 5, holdout_ppm: 400_000, seed: "pairs" } });
    const rows = rowsOf(built);
    const donors = new Set(rows.filter((row) => !row.holdout).flatMap((row) => importPaste(engine, row.paste).filter((_, i) => row.spreads[i] === "published").map((set) => jcs([set.species, set.nature, set.evs] as never))));
    const completed = rows.flatMap((row) => importPaste(engine, row.paste).filter((_, i) => row.spreads[i] !== "published").map((set) => jcs([set.species, set.nature, set.evs] as never)));
    expect(rows.some((row) => row.holdout)).toBe(true);
    expect(built.left_out.no_spread).toBeGreaterThan(0);
    expect(completed.length).toBeGreaterThan(0);
    expect(completed.every((key) => donors.has(key))).toBe(true);
  });

  it("is completed from the usage table when no team has one, a Mega under its own entry, and never with too few points", () => {
    const bare = raw(a, false);
    const hash = "c".repeat(64);
    const good = { hp: 32, atk: 0, def: 32, spa: 0, spd: 2, spe: 0 };
    const id = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");
    const entry = (set: PokemonSet): string => vocabulary.roster.find((one) => one.required_item === id(set.item) && one.id.startsWith(id(set.species)))?.id ?? id(set.species);
    const table = (points: object) => ({ species: a.map((set) => ({ id: entry(set), spreads: { entries: [{ nature: id(set.nature), ppm: 5, stat_points: points }, { nature: "none", ppm: 9, stat_points: points }] } })) }) as never;
    const change = { ...NO_HOLDOUT, completion: { seed: "s", min_points: 60, usage_table_hash: hash } };
    const built = build([teamOf("bare", bare)], change, { table: table(good), hash, vocabulary });
    expect((rowsOf(built)[0] as PublicTeamRow).spreads).toEqual(Array(6).fill("usage"));
    expect(read(built).teams[0]?.sets.map((set) => set.evs)).toEqual(Array(6).fill(good));
    expect(code(() => build([teamOf("bare", bare)], change, { table: table({ ...good, hp: 1, def: 1 }), hash, vocabulary }))).toBe("empty");
    expect(code(() => build([teamOf("bare", bare)], change))).toBe("hash_mismatch");
  });

  it("puts its team out when there is nothing to complete it from, and never plays it as it is", () => {
    const built = build([teamOf("full", raw(a)), teamOf("bare", raw(b, false))], NO_HOLDOUT);
    expect(built.left_out.no_spread).toBe(1);
    expect(read(built).teams.every((team) => team.sets.every((set) => pointsOf(set) >= 60))).toBe(true);
  });
});

describe("the intake", () => {
  const [a, b] = published as [PokemonSet[], PokemonSet[]];

  it("leaves out what is not legal or there twice, and keeps the published one of two", () => {
    const unknown = raw(b).map((set, i) => (i === 0 ? { ...set, species: "Nobody" } : set));
    const few = raw(b).slice(0, 4);
    const built = build([teamOf("a-bare", raw(a, false)), teamOf("full", raw(a)), teamOf("same", raw([...a].reverse())), teamOf("unknown", unknown), teamOf("few", few)], NO_HOLDOUT);
    expect(built.left_out).toEqual({ not_legal: 2, repeated: 2, no_spread: 0 });
    expect(rowsOf(built).map((row) => row.item_id)).toEqual(["full"]);
  });

  it("keeps a result, and refuses one that cannot be", () => {
    expect(reportOf(read(build([teamOf("a", raw(a), { result: { placing: 3, players: 40 } })], NO_HOLDOUT))).with_result).toBe(1);
    expect(code(() => build([teamOf("a", raw(a), { result: { placing: 41, players: 40 } })]))).toBe("bad_value");
  });

  const first = raw(a)[0] as RawSet;
  it.each([
    ["a player's name", () => intakeOf([{ ...teamOf("a", raw(a)), player: "someone" } as RawTeam]), "not_closed"],
    ["a nickname", () => intakeOf([teamOf("a", [{ ...first, name: "someone" }])]), "not_closed"],
    ["a line break in a name", () => intakeOf([teamOf("a", [{ ...first, item: "Leftovers\nsomeone" }])]), "bad_value"],
    ["a list as a team", () => intakeOf([[] as never]), "not_closed"],
    ["moves that are no list", () => intakeOf([teamOf("a", [{ ...first, moves: "Protect" }])]), "bad_value"],
    ["negative Stat Points", () => intakeOf([teamOf("a", [{ ...first, stat_points: { ...first.stat_points, hp: -1 } }])]), "bad_value"],
    ["a source it does not list", () => intakeOf([teamOf("a", raw(a), { source_id: "other" })]), "unknown_source"],
    ["one id twice", () => intakeOf([teamOf("a", raw(a)), teamOf("a", raw(b))]), "repeated"],
    ["one source twice", () => intakeOf(all, { sources: [source(), source()] }), "repeated"],
    ["a source past its day", () => intakeOf(all, { sources: [source({ delete_after: "2026-12-26" })] }), "expired"],
    ["a source without a decision", () => intakeOf(all, { sources: [source({ grant_ref: "" })] }), "bad_value"],
    ["another class", () => ({ ...intakeOf(all), data_class: "synthetic" }), "bad_value"],
  ])("refuses %s", (_name, value, expected) => {
    expect(code(() => readIntake(value(), TODAY))).toBe(expected);
  });

  it("takes a source without terms, a set without an item and a given gender", () => {
    const none = { ...(raw(a)[0] as RawSet), item: null, gender: "M" };
    const intake = readIntake(intakeOf([teamOf("a", [none])], { sources: [source({ terms: null })] }), TODAY);
    expect(intake.sources[0]?.terms).toBeNull();
    expect(intake.teams[0]?.sets[0]).toMatchObject({ item: "", gender: "M" });
  });
});

describe("a snapshot that was changed is refused", () => {
  const built = build(all);
  const manifest = JSON.parse(built.manifest) as PublicTeamsManifest;
  let runs = 0;
  /** The snapshot with other rows or another manifest, under the hashes that fit them. */
  const changed = (rows: unknown[], change: object = {}): string => {
    const dir = join(root, `changed-${runs++}`);
    const teams = rows.map((row) => (typeof row === "string" ? row : jcs(row as never)) + "\n").join("");
    const value = { ...manifest, teams: rows.length, teams_sha256: createHash("sha256").update(teams).digest("hex"), ...change };
    const hash = recordHash(value);
    mkdirSync(join(dir, hash), { recursive: true });
    writeFileSync(join(dir, hash, "teams.jsonl"), teams);
    writeFileSync(join(dir, hash, "manifest.json"), JSON.stringify(value));
    return code(() => readPublicTeams({ engine, format_id: FORMAT, root: dir, snapshot_hash: hash, today: TODAY }));
  };
  const rows = rowsOf(built);
  const row = rows[0] as PublicTeamRow;
  const rest = rows.slice(1);

  it("takes the unchanged one", () => expect(changed(rows)).toBe("taken"));

  it.each([
    ["a held-out flag", [{ ...row, holdout: !row.holdout }, ...rest], {}, "split_differs"],
    ["a set without Stat Points", [{ ...row, paste: row.paste.replace(/EVs:.*\n/, "") }, ...rest], {}, "points_missing"],
    ["a nickname", [{ ...row, paste: row.paste.replace(/^(\S[^@\n]*?)( \([MF]\))?( @|\s*\n)/, "Someone ($1)$2$3") }, ...rest], {}, "nickname"],
    ["an unread line in a paste", [{ ...row, paste: `${row.paste}\n\nsomeone wrote this` }, ...rest], {}, "team_invalid"],
    ["an illegal team", [{ ...row, paste: row.paste.split("\n\n")[0] }, ...rest], {}, "team_invalid"],
    ["too few origins", [{ ...row, spreads: [] }, ...rest], {}, "bad_value"],
    ["an unknown origin", [{ ...row, spreads: Array(6).fill("guessed") }, ...rest], {}, "bad_value"],
    ["another class", [{ ...row, data_class: "synthetic" }, ...rest], {}, "bad_value"],
    ["another source", [{ ...row, source_id: "other" }, ...rest], {}, "unknown_source"],
    ["a team twice", [...rows, { ...row, item_id: "again" }], {}, "repeated"],
    ["a line that is no JSON", ["{", ...rest], {}, "unreadable"],
    ["another number of teams", rows, { teams: 11 }, "bad_value"],
    ["other teams", rows, { teams_sha256: "0".repeat(64) }, "hash_mismatch"],
    ["another format", rows, { format_id: "gen9other" }, "other_format"],
    ["another engine", rows, { showdown_commit: "0".repeat(40) }, "other_engine"],
    ["a public manifest", rows, { data_class: "synthetic" }, "bad_value"],
  ])("%s", (_name, given, change, expected) => {
    expect(changed(given, change)).toBe(expected);
  });

  it("one that is not there, one under another name, and one past its last day", () => {
    const ask = (snapshot_hash: string, today = TODAY) => code(() => readPublicTeams({ engine, format_id: FORMAT, root, snapshot_hash, today }));
    writePublicTeams(root, built);
    expect(ask("0".repeat(64))).toBe("unreadable");
    expect(ask("../x")).toBe("bad_value");
    mkdirSync(join(root, "1".repeat(64)));
    writeFileSync(join(root, "1".repeat(64), "manifest.json"), built.manifest);
    expect(ask("1".repeat(64))).toBe("hash_mismatch");
    expect(ask(built.snapshot_hash, "2027-12-27")).toBe("expired");
  });

  it("says a rule and a number, never a team", () => {
    expect(new PublicTeamRefusal("team_invalid", 4).message).toBe("public-teams: a team is not legal in the format (number 4)");
  });
});
