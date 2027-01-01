// The owner's check and snapshot command, on synthetic stand-in teams only.
import { spawnSync } from "node:child_process";
import { chmodSync, cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { canonicalTeamHash, importPaste, type OwnerSession } from "@areneon/showdown-bridge";
import { afterEach, describe, expect, it, vi } from "vitest";
import { expectNoLeak, findLeaks, makeCanaryWorld, observe, worldIsPrivate } from "../../showdown-bridge/test/support/private-canary.ts";
import { readActiveRecords } from "../src/active-records.ts";
import { checkOwnTeams, OWN_TEAM_PROBLEMS, reportLines } from "../src/own-team-check.ts";
import { type OwnTeamsPorts, runOwnTeams } from "../src/own-teams-command.ts";
import { at, engine, format, FORMAT_ID, pastes, realDuckdb, ROOT, scratchRoot, standIn } from "./snapshot-support.ts";

vi.setConfig({ testTimeout: 120_000 });

const fixture = (name: string): string => readFileSync(join(ROOT, "fixtures", "teams", FORMAT_ID, name), "utf8");
const check = (...texts: string[]) => checkOwnTeams(engine, format, texts.map((text, i) => ({ name: String(i), text })));
const problemsOf = (text: string) => check(text).files[0];
const A = at(pastes, 0);
const B = at(pastes, 1);
/** Replace a line of one Pokemon. */
const edit = (paste: string, from: RegExp, to: string): string => {
  const out = paste.replace(from, to);
  if (out === paste) throw new Error("the edit changed nothing");
  return out;
};

const owner: OwnerSession = { env: {}, isTerminal: { stdin: true, stdout: true, stderr: true }, openTerminal: () => ({ write: () => undefined, close: () => undefined }) };
const tool = standIn();

function world(texts: readonly string[]): { dir: string; run: (args: string[], over?: Partial<OwnTeamsPorts>) => Promise<{ code: number; out: string }>; put: (list: readonly string[]) => void; snapshots: () => string[] } {
  const dir = join(mkdtempSync(join(scratchRoot, "own-")), "private-data");
  mkdirSync(dir, { mode: 0o700 });
  const put = (list: readonly string[]): void => {
    rmSync(join(dir, "teams"), { recursive: true, force: true });
    mkdirSync(join(dir, "teams"), { mode: 0o700 });
    list.forEach((text, i) => writeFileSync(join(dir, "teams", `${String(i + 1).padStart(3, "0")}.txt`), text));
  };
  put(texts);
  return {
    dir,
    put,
    snapshots: () => (existsSync(join(dir, "snapshots")) ? readdirSync(join(dir, "snapshots")).sort() : []),
    run: async (args, over = {}) => {
      const lines: string[] = [];
      const code = await runOwnTeams(args, { loadEngine: () => engine, defaultPrivateDir: dir, print: (line) => lines.push(line), session: owner, duckdb: tool, ...over });
      return { code, out: lines.join("\n") };
    },
  };
}
const records = (dir: string, snapshotHash: string) => readActiveRecords({ engine, formatId: FORMAT_ID, snapshotsDir: join(dir, "snapshots"), snapshotHash });
const commitmentIn = (out: string): string => at(/Pool commitment: ([0-9a-f]{64})/.exec(out), 1);
const hashIn = (out: string): string => at(/Snapshot hash: ([0-9a-f]{64})/.exec(out), 1);

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("the check of one file", () => {
  it("finds nothing wrong with a legal, finished team", () => {
    expect(problemsOf(A)).toEqual([]);
    expect(problemsOf(`#! tags=mine\n${A}`)).toEqual([]);
  });

  it.each([
    ["illegal-five-pokemon.txt", [{ code: "team_size" }]],
    ["illegal-item-clause.txt", [{ code: "same_item" }]],
    ["illegal-species-clause.txt", [{ code: "same_species" }]],
    ["illegal-not-in-roster.txt", [{ code: "pokemon", pokemon: 4 }]],
    ["illegal-restricted-legendary.txt", [{ code: "pokemon", pokemon: 4 }]],
    ["illegal-stat-points-over-32.txt", [{ code: "points", pokemon: 1 }]],
    ["illegal-stat-points-over-total.txt", [{ code: "points", pokemon: 1 }]],
    ["illegal-zero-stat-points.txt", [{ code: "points", pokemon: 3 }]],
    ["illegal-unlearnable-move.txt", [{ code: "moves", pokemon: 5 }]],
  ])("%s: names the rule and the Pokemon", (name, wanted) => {
    expect((problemsOf(fixture(name)) ?? []).filter((p) => p.code !== "points_missing")).toEqual(wanted);
  });

  it("names the nickname, the item and the ability when that part alone is wrong", () => {
    const nameless = /^([^@\n(]*?)( @ )/;
    expect(problemsOf(edit(A, nameless, "ANicknameThatIsMuchTooLong ($1)$2"))).toEqual([{ code: "nickname", pokemon: 1 }]);
    // The second Pokemon: the first is a Mega forme, which needs its own item and ability.
    const second = (from: RegExp, to: string): string => A.split("\n\n").map((block, i) => (i === 1 ? edit(block, from, to) : block)).join("\n\n");
    expect(problemsOf(second(/ @ [^\n]*?(\s*\n)/, " @ Griseous Orb$1"))).toEqual([{ code: "item", pokemon: 2 }]);
    expect(problemsOf(second(/Ability: [^\n]*?(\s*\n)/, "Ability: Wonder Guard$1"))).toEqual([{ code: "ability", pokemon: 2 }]);
  });

  it("counts unspent Stat Points as unfinished", () => {
    expect(problemsOf(edit(A, /EVs: [^\n]*?(\s*\n)/, "EVs: 32 HP / 31 Atk$1"))).toEqual([{ code: "points_missing", pokemon: 1 }]);
    expect(problemsOf(edit(A, /EVs: [^\n]*?(\s*\n)/, "EVs: 32 HP / 32 Atk$1"))).toEqual([]);
  });

  it("says which line cannot be read", () => {
    expect(problemsOf(`=== [${FORMAT_ID}] mine ===\n\n${A}`)).toEqual([{ code: "title_line", line: 1 }]);
    expect(problemsOf(edit(A, /EVs:/, "SPs:"))).toEqual([{ code: "points_label", line: 4 }]);
    expect(problemsOf(edit(A, /Ability: /, "Abillity: "))).toEqual([{ code: "line_not_read", line: 2 }]);
    expect(problemsOf(`# my note\n${A}`)).toEqual([{ code: "header", line: 1 }]);
    expect(problemsOf(`${A}\r\n# my note`)).toEqual([{ code: "comment", line: `${A}\n`.split("\n").length }]);
    expect(problemsOf("")).toEqual([{ code: "not_a_team" }]);
  });

  it("falls back to a general answer when the engine's reason is none of the known ones", () => {
    const strict = { ...engine, sim: { ...engine.sim, TeamValidator: { get: () => ({ validateTeam: () => ["Something new."], validateSet: () => null }) } } } as unknown as typeof engine;
    expect(checkOwnTeams(strict, format, [{ name: "a", text: A }]).files).toEqual([[{ code: "other_rule" }]]);
  });
});

describe("docs/own-teams.md", () => {
  it("names an example file the check can read, and shows sentences the check prints", () => {
    const text = readFileSync(join(ROOT, "docs", "own-teams.md"), "utf8");
    const example = readFileSync(join(ROOT, at(/`(fixtures\/teams\/[^`]+)`/.exec(text), 1)), "utf8");
    expect((problemsOf(example) ?? []).filter((p) => p.code !== "points_missing")).toEqual([]);
    for (const code of ["moves", "points_label"] as const) expect(text).toContain(`${OWN_TEAM_PROBLEMS[code]}.`);
  });
});

describe("the check of all files", () => {
  it("finds a repeated team and near copies, and counts line-ups", () => {
    const other = A.split("\n\n");
    const swapped = [...other.slice(0, 5), at(B.split("\n\n"), 0)].join("\n\n");
    const reordered = [...other.slice(1), at(other, 0)].map((block) => block.trimEnd()).join("\n\n");
    const report = check(A, B, swapped, `${reordered}\n`);
    expect(report.files).toEqual([[], [], [], [{ code: "repeated", file: 1 }]]);
    expect(report).toMatchObject({ ready: 3, alike: [[1, 3]], line_ups: 2 });
    const text = reportLines(report).join("\n");
    expect(text).toContain("Checked 4 files: 3 ready, 1 to fix.");
    expect(text).toContain("File 4: the same team is already in an earlier file (file 1).");
    expect(text).toContain("Files 1, 3 are alike");
    expect(text).toContain("Different line-ups among the ready teams: 2.");
  });

  it("writes the Pokemon and the line into the sentence", () => {
    expect(reportLines({ files: [[{ code: "item", pokemon: 3 }, { code: "line_not_read", line: 9 }]], ready: 0, alike: [], line_ups: 0 }).slice(0, 3)).toEqual([
      "Checked 1 file: 0 ready, 1 to fix.",
      `  File 1, Pokemon 3: ${OWN_TEAM_PROBLEMS.item}.`,
      `  File 1, line 9: ${OWN_TEAM_PROBLEMS.line_not_read}.`,
    ]);
    expect(reportLines({ files: [], ready: 0, alike: [], line_ups: 0 })).toHaveLength(2);
  });
});

describe("the command", () => {
  it("checks and exits 0 only when every file is ready; it writes nothing", async () => {
    const w = world([A, `\uFEFF${B}`]);
    expect(await w.run(["check"])).toMatchObject({ code: 0, out: expect.stringContaining("2 ready, 0 to fix") });
    w.put([A, fixture("illegal-item-clause.txt")]);
    expect((await w.run(["check"])).code).toBe(1);
    expect(readdirSync(w.dir)).toEqual(["teams"]);
  });

  it("makes a snapshot the pool can read, and nothing when a file is not ready", async () => {
    const w = world([A, fixture("illegal-item-clause.txt")]);
    expect(await w.run(["snapshot"])).toMatchObject({ code: 1, out: expect.stringContaining("No snapshot was made") });
    expect(w.snapshots()).toEqual([]);
    w.put(pastes.slice(0, 6));
    const { code, out } = await w.run(["snapshot"]);
    expect(code).toBe(0);
    expect(w.snapshots()).toEqual([hashIn(out)]);
    // The same teams give the same commitment: the salt is made once.
    expect(commitmentIn((await w.run(["snapshot"])).out)).toBe(commitmentIn(out));
    expect(readdirSync(join(w.dir, "work"))).toEqual([]);
    const made = await records(w.dir, hashIn(out));
    expect(made).toHaveLength(6);
    const held = made.filter((r) => r.holdout).length;
    expect(out).toContain(`Teams in it: 6. For training: ${6 - held}. Kept back for testing: ${held}.`);
  });

  const real = realDuckdb();
  it.skipIf(real === undefined)("makes and goes on from a snapshot with the real DuckDB tool", async () => {
    const w = world(pastes.slice(0, 3));
    const duckdb = real as NonNullable<typeof real>;
    const first = await w.run(["snapshot"], { duckdb });
    expect(await records(w.dir, hashIn(first.out))).toHaveLength(3);
    w.put(pastes.slice(0, 5));
    const second = await w.run(["snapshot"], { duckdb });
    expect(second.out).toContain("2 new, 0 changed");
    expect(await records(w.dir, hashIn(second.out))).toHaveLength(5);
  });

  it("goes on from the last snapshot: ids and sides stay, also for a team that was taken out and is back", async () => {
    const w = world(pastes.slice(0, 4));
    const first = hashIn((await w.run(["snapshot"])).out);
    const before = await records(w.dir, first);
    const again = await w.run(["snapshot"]);
    expect(again.out).toContain("Nothing has changed");
    expect(hashIn(again.out)).toBe(first);

    w.put(pastes.slice(1, 5)); // the first team has no file any more, a fifth is new
    const kept = await w.run(["snapshot"]);
    expect(kept.out).toContain("1 new, 0 changed or back again, 0 taken out");
    expect(kept.out).toContain("1 teams of the last snapshot have no file here any more");
    expect(await records(w.dir, hashIn(kept.out))).toHaveLength(5);

    const out = await w.run(["snapshot", "--retire-missing"]);
    expect(out.out).toContain("0 new, 0 changed or back again, 1 taken out");
    expect(await records(w.dir, hashIn(out.out))).toHaveLength(4);

    w.put([`#! tags=back\n${A}`, ...pastes.slice(1, 5)]);
    const back = await w.run(["snapshot"]);
    expect(back.out).toContain("0 new, 1 changed or back again, 0 taken out");
    const after = await records(w.dir, hashIn(back.out));
    expect(w.snapshots()).toHaveLength(4);
    for (const record of before) expect(after.find((r) => r.canonical_team_hash === record.canonical_team_hash)).toMatchObject({ team_id: record.team_id, holdout: record.holdout });

    // The same without a tag line.
    w.put(pastes.slice(1, 5));
    await w.run(["snapshot", "--retire-missing"]);
    w.put(pastes.slice(0, 5));
    expect((await w.run(["snapshot"])).out).toContain("0 new, 1 changed or back again");
  });

  /** `n` teams of one line-up: only the Stat Points of a Pokemon differ. */
  const alike = (paste: string, n: number): string[] => Array.from({ length: n }, (_, i) => edit(paste, /EVs: [^\n]*?(\s*\n)/, `EVs: ${i + 1} HP / ${31 - i} Atk / 2 Def / 32 Spe$1`));

  it("keeps near copies together: a large group trains whole, and teams of their own are kept back", async () => {
    const w = world([...alike(A, 20), ...pastes.slice(1, 11)]);
    const { code, out } = await w.run(["snapshot"]);
    expect(code).toBe(0);
    const made = await records(w.dir, hashIn(out));
    expect(out).toContain("Teams in it: 30. For training: 24. Kept back for testing: 6. Too much like a test team to train on: 0.");
    expect(out).toContain("Groups of teams that are alike: 11. The largest has 20 teams. Too large to be kept back: 1.");
    const mine = new Set(alike(A, 20).map((paste) => canonicalTeamHash(importPaste(engine, paste))));
    expect(made.filter((r) => mine.has(r.canonical_team_hash) && r.holdout)).toEqual([]);
    expect(made.filter((r) => r.holdout)).toHaveLength(6);
  });

  it("lets new teams follow a team that is held out, and never changes the side of an old one", async () => {
    const w = world(pastes.slice(0, 20));
    const first = await records(w.dir, hashIn((await w.run(["snapshot"])).out));
    const held = at(first.filter((r) => r.holdout), 0);
    w.put([...pastes.slice(0, 20), ...alike(held.paste, 3)]);
    const second = await records(w.dir, hashIn((await w.run(["snapshot"])).out));
    for (const record of first) expect(second).toContainEqual(record);
    const added = second.filter((r) => !first.some((one) => one.team_id === r.team_id));
    expect(added.map((r) => r.holdout)).toEqual([true, true, true]);
  });

  it("refuses an agent session and a pipe before it reads anything", async () => {
    const w = world([A]);
    const loadEngine = vi.fn(() => engine);
    for (const command of ["check", "snapshot"]) {
      for (const session of [{ ...owner, env: { CLAUDECODE: "1" } }, { ...owner, env: { AI_AGENT: "x" } }, { ...owner, isTerminal: { stdin: true, stdout: false, stderr: true } }]) {
        const { code, out } = await w.run([command], { session, loadEngine });
        expect(code).toBe(1);
        expect(out).toMatch(/^refusing: /);
      }
    }
    expect(loadEngine).not.toHaveBeenCalled();
    expect(readdirSync(w.dir)).toEqual(["teams"]);
  });

  it("the script itself refuses an agent session, whatever the flags", () => {
    const script = join(ROOT, "packages", "private-team-store", "scripts", "own-teams.ts");
    const w = world([A]);
    const result = spawnSync(process.execPath, [script, "check", "--private-dir", w.dir], { encoding: "utf8", env: { PATH: process.env["PATH"], CLAUDECODE: "1" } });
    expect(result).toMatchObject({ status: 1, stdout: "refusing: an agent session is running this; use your own terminal\n" });
  });

  it("refuses wrong use, a missing folder, a link that leads out and an open folder", async () => {
    const w = world([A]);
    for (const args of [[], ["other"], ["check", "--retire-missing"], ["check", "--private-dir"], ["snapshot", "--force"]]) expect(await w.run(args)).toMatchObject({ code: 2, out: expect.stringContaining("usage") });
    expect((await w.run(["check", "--private-dir", join(w.dir, "absent")])).out).toContain("cannot be read");
    chmodSync(w.dir, 0o755);
    expect((await w.run(["snapshot"])).out).toContain("mode 0700");
    chmodSync(w.dir, 0o700);
    writeFileSync(join(dirname(w.dir), "CanaryName.txt"), A);
    symlinkSync(join(dirname(w.dir), "CanaryName.txt"), join(w.dir, "teams", "CanaryName.txt"));
    const { code, out } = await w.run(["check"]);
    expect(code).toBe(1);
    expect(out).toContain("private-data/teams");
    expect(out).not.toContain("CanaryName");
  });

  it("refuses without the DuckDB tool, and a tool that is not the pinned one", async () => {
    const w = world([A]);
    const { duckdb: _unused, ...ports }: OwnTeamsPorts = { loadEngine: () => engine, defaultPrivateDir: w.dir, print: (line) => lines.push(line), session: owner, duckdb: tool };
    const lines: string[] = [];
    vi.stubEnv("DUCKDB_BIN", "");
    vi.stubEnv("PATH", "");
    expect(await runOwnTeams(["snapshot"], ports)).toBe(1);
    expect(lines.at(-1)).toContain("DuckDB tool was not found");
    expect(w.snapshots()).toEqual([]);
  });

  it("refuses a broken earlier snapshot and two latest ones", async () => {
    const w = world(pastes.slice(0, 2));
    const first = hashIn((await w.run(["snapshot"])).out);
    const other = world(pastes.slice(2, 4));
    const second = hashIn((await other.run(["snapshot"])).out);
    cpSync(join(other.dir, "snapshots", second), join(w.dir, "snapshots", second), { recursive: true });
    w.put(pastes.slice(0, 3));
    expect((await w.run(["snapshot"])).out).toContain("more than one latest snapshot");
    rmSync(join(w.dir, "snapshots", second), { recursive: true });
    rmSync(join(w.dir, "snapshots", first, "shards"), { recursive: true });
    expect((await w.run(["snapshot"])).out).toContain("fails its check");
    writeFileSync(join(w.dir, "snapshots", first, "manifest.json"), "not JSON");
    expect((await w.run(["snapshot"])).out).toContain("fails its check");
    expect(w.snapshots()).toEqual([first]);
    // Without any whole snapshot in the folder it starts anew.
    rmSync(join(w.dir, "snapshots", first), { recursive: true });
    expect((await w.run(["snapshot"])).code).toBe(0);
  });

  it("stops when an earlier team is no longer allowed, until it is taken out", async () => {
    const w = world(pastes.slice(0, 2));
    await w.run(["snapshot"]);
    w.put([B]);
    // An engine that refuses the first team now: the rules changed after the first snapshot.
    const lead = at(/^[^@\n]*?(?= @ )/.exec(A), 0);
    const real = engine.sim.TeamValidator;
    const later = { ...engine, sim: { ...engine.sim, TeamValidator: { get: (id: string) => ({ validateTeam: (team: { species: string }[]) => (team[0]?.species === lead ? ["No longer."] : real.get(id).validateTeam(team as never)), validateSet: () => null }) } } } as unknown as typeof engine;
    expect((await w.run(["snapshot"], { loadEngine: () => later })).out).toContain("run again with --retire-missing");
    expect((await w.run(["snapshot", "--retire-missing"], { loadEngine: () => later })).code).toBe(0);
  });

  it("leaks nothing of a team: not when it works, not when it refuses, not when something unexpected breaks", async () => {
    const canary = makeCanaryWorld(engine, 4, { legal: true });
    try {
      expect(worldIsPrivate(canary)).toBe(true);
      const dir = dirname(canary.root);
      const ports = { loadEngine: () => engine, defaultPrivateDir: dir, print: (line: string) => process.stdout.write(`${line}\n`), session: owner, duckdb: tool };
      const seen = await observe(canary, () => runOwnTeams(["snapshot"], ports));
      expect(seen.stdout).toContain("Teams in it: 4.");
      expectNoLeak(canary, seen);

      const first = join(canary.teamsDir, at(canary.teams, 0).name);
      writeFileSync(first, at(canary.teams, 0).paste.replace("Ability: ", "Abillity: "));
      writeFileSync(join(canary.teamsDir, "zz.txt"), at(canary.teams, 1).paste);
      const refused = await observe(canary, () => runOwnTeams(["check"], ports));
      expect(refused.stdout).toContain("2 to fix");
      expectNoLeak(canary, refused);

      const paste = at(canary.teams, 0).paste;
      const broken = await observe(canary, () => runOwnTeams(["check"], { ...ports, loadEngine: () => { throw new Error(paste); } }));
      expect(broken.stdout).toContain("its text is withheld");
      expectNoLeak(canary, broken);

      // The harness does see a leak: the same text printed is found.
      expect(findLeaks(canary, await observe(canary, () => process.stdout.write(paste))).length).toBeGreaterThan(0);
    } finally {
      canary.cleanup();
    }
  });
});
