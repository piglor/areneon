// The hand-named cases of the vendored fork's declared-state layer: made again here they are the fork's committed files, byte for byte.
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { REPO_ROOT } from "../src/fixtures.ts";
import { harnessConfigs } from "../src/differential-mechanics.ts";
import { NAMED_CASES, type NamedCases, namedCaseLines } from "../src/native-named-cases.ts";
import { engine } from "./support.ts";

const configs = harnessConfigs(engine);
const directory = mkdtempSync(join(tmpdir(), "named-cases-"));
afterAll(() => rmSync(directory, { recursive: true, force: true }));
const run = (...args: string[]) => spawnSync(process.execPath, [join(REPO_ROOT, "packages/team-dataset/scripts/native-probe-cases.ts"), ...args], { encoding: "utf8" });

describe("the hand-named cases of the native probe", () => {
  // The files' hashes at this pin of Showdown. A new pin that answers a case otherwise needs the file made again in the fork.
  it.each([
    ["blocked-moves", 13, "fb0e02defa1bdb6a657ed8ef9080908cfdccb0c52fd094f2a730ed4889d74b17"],
    ["declared-ability", 29, "4740f4a9340bcb736d307ca02bcb44cc596fa7c8c6c557ac972ab3a9fe89c4a4"],
  ] as [NamedCases, number, string][])("%s: the pinned engine still gives the recorded answers", (which, cases, hash) => {
    const text = namedCaseLines({ engine, config: configs.oracle, snapshot: configs.snapshot }, which);
    const ids = text.trimEnd().split("\n").map((line) => (JSON.parse(line) as { id: string }).id);
    expect(new Set(ids).size).toBe(cases);
    expect(createHash("sha256").update(text).digest("hex")).toBe(hash);
    // Beside the checked-out fork, where it is.
    const committed = join(REPO_ROOT, "vendor/ninjask/tests/fixtures/declared", NAMED_CASES[which]);
    if (existsSync(committed)) expect(readFileSync(committed, "utf8")).toBe(text);
  }, 60_000);

  it("are written by the script without a build of the fork, and an unknown set is refused", () => {
    const out = join(directory, "cases.jsonl");
    const done = run("--named", "blocked-moves", "--out", out);
    expect(done.status, done.stderr).toBe(0);
    expect(JSON.parse(done.stdout)).toEqual({ named: "blocked-moves", cases: 13, showdown_commit: engine.commit });
    expect(readFileSync(out, "utf8").split("\n")).toHaveLength(14);
    expect(run("--named", "toString", "--out", out).status).toBe(2);
  }, 60_000);
});
