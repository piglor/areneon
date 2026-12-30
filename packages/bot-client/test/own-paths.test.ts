import { chmodSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { assertOwnPaths, assertOwnRun } from "../src/own-paths.ts";

let dir: string;
let inside: Record<string, string>;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "own-paths-"));
  const kept = join(dir, "private-data", "bot-teams");
  mkdirSync(kept, { recursive: true });
  mkdirSync(join(dir, "teams"));
  writeFileSync(join(kept, "made-up.txt"), "made up");
  writeFileSync(join(dir, "teams", "made-up.txt"), "made up");
  symlinkSync(join(kept, "made-up.txt"), join(dir, "file-link.txt"));
  symlinkSync(kept, join(dir, "folder-link"));
  symlinkSync(join(dir, "folder-link"), join(dir, "link-to-link"));
  symlinkSync(join(kept, "later.txt"), join(dir, "dangling.txt"));
  symlinkSync("private-data", join(dir, "relative-link"));
  // The folder's own name leads out of it, so only the path as written has the part.
  symlinkSync(join(dir, "teams"), join(dir, "private-data", "outside"));
  inside = {
    file: join(kept, "made-up.txt"),
    folder: join(dir, "private-data"),
    relative: relative(process.cwd(), join(kept, "made-up.txt")),
    dots: `${dir}/teams/../private-data/bot-teams/made-up.txt`,
    "a file link": join(dir, "file-link.txt"),
    "a folder link": join(dir, "folder-link", "made-up.txt"),
    "a link to a link": join(dir, "link-to-link", "made-up.txt"),
    "a relative link": join(dir, "relative-link", "bot-teams", "made-up.txt"),
    "a file that is not there": join(dir, "folder-link", "no", "such.txt"),
    "a link to a file that is not there": join(dir, "dangling.txt"),
    "a link and then its parent": `${dir}/folder-link/../bot-teams/made-up.txt`,
    "another spelling, the same folder on a drive that ignores case": join(dir, "Private-DATA", "bot-teams", "made-up.txt"),
    "a link that leads out": join(dir, "private-data", "outside", "made-up.txt"),
  };
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("assertOwnPaths", () => {
  it("refuses every way below a private-data folder outside the person's own session, by a rule that names the option only", () => {
    for (const [way, path] of Object.entries(inside)) {
      expect(() => assertOwnPaths({ team: path }, false), way).toThrow(/^--team leads into private-data\/, which is for your own terminal only$/);
      expect(() => assertOwnPaths({ team: path }, true), way).not.toThrow();
    }
  });

  it("lets other paths and options that are not given through", () => {
    const paths = { team: join(dir, "teams", "made-up.txt"), "run-dir": undefined, folder: join(dir, "private-data-2", "x"), out: "/no-such-folder/x" };
    expect(() => assertOwnPaths(paths, false)).not.toThrow();
  });

  it("lets a folder through whose name only holds the word", () => {
    expect(() => assertOwnPaths({ team: join(dir, "my-private-data-notes", "x.txt") }, false)).not.toThrow();
  });

  it("refuses a link that leads round in a circle", () => {
    symlinkSync(join(dir, "circle-b"), join(dir, "circle-a"));
    symlinkSync(join(dir, "circle-a"), join(dir, "circle-b"));
    expect(() => assertOwnPaths({ team: join(dir, "circle-a") }, false)).toThrow("--team is a link that cannot be followed");
  });
});

describe("assertOwnRun", () => {
  /** A made-up run with `add` done to it. */
  const run = (name: string, add: (folder: string) => void = () => {}): string => {
    const folder = join(dir, "runs", name);
    mkdirSync(join(folder, "generations", "g000001"), { recursive: true });
    writeFileSync(join(folder, "run-config.json"), "{}");
    add(join(folder, "generations", "g000001"));
    return folder;
  };
  const refused = "--run-dir holds something that leads into private-data/, which is for your own terminal only";

  it("refuses a run with anything inside that leads into a private-data folder, outside the person's own session", () => {
    const kept = join(dir, "private-data", "bot-teams");
    const runs = {
      "file-link": run("file-link", (at) => symlinkSync(join(kept, "made-up.txt"), join(at, "games.json"))),
      "folder-link": run("folder-link", (at) => symlinkSync(join("..", "..", "..", "..", "Private-Data"), join(at, "games"))),
      "own-folder": run("own-folder", (at) => mkdirSync(join(at, "PRIVATE-data"))),
    };
    for (const [way, folder] of Object.entries(runs)) {
      expect(() => assertOwnRun("run-dir", folder, false), way).toThrow(new Error(refused));
      expect(() => assertOwnRun("run-dir", folder, true), way).not.toThrow();
    }
    // The run itself through a link.
    symlinkSync(runs["file-link"], join(dir, "run-link"));
    expect(() => assertOwnRun("run-dir", join(dir, "run-link"), false)).toThrow(new Error(refused));
  });

  it("lets a run through whose links lead elsewhere, and does not search a folder that is no run", () => {
    expect(() => assertOwnRun("run-dir", run("plain", (at) => symlinkSync(join(dir, "teams"), join(at, "elsewhere"))), false)).not.toThrow();
    expect(() => assertOwnRun("run-dir", undefined, false)).not.toThrow();
    expect(() => assertOwnRun("run-dir", dir, false)).not.toThrow();
  });

  it("looks through both folders that a link and then its parent can mean", () => {
    // `hop/../twin` is a/twin as text and b/twin for the system.
    for (const side of ["a", "b"]) mkdirSync(join(dir, side, "twin"), { recursive: true });
    mkdirSync(join(dir, "b", "sub"));
    symlinkSync(join(dir, "b", "sub"), join(dir, "a", "hop"));
    for (const side of ["a", "b"]) writeFileSync(join(dir, side, "twin", "run-config.json"), "{}");
    const either = `${dir}/a/hop/../twin`;
    expect(() => assertOwnRun("run-dir", either, false)).not.toThrow();
    for (const side of ["a", "b"]) {
      const link = join(dir, side, "twin", "checkpoints");
      symlinkSync(join(dir, "private-data", "bot-teams"), link);
      expect(() => assertOwnRun("run-dir", either, false), side).toThrow(new Error(refused));
      unlinkSync(link);
    }
  });

  it("does not search a folder that a link in the run leads to, not even the run itself", () => {
    const outside = join(dir, "outside");
    mkdirSync(outside);
    symlinkSync(join(dir, "private-data", "bot-teams"), join(outside, "deeper"));
    const linked = run("linked", (at) => {
      symlinkSync(outside, join(at, "outside"));
      symlinkSync(join(dir, "runs", "linked"), join(at, "itself"));
    });
    expect(() => assertOwnRun("run-dir", linked, false)).not.toThrow();
  });

  it("refuses a run it cannot look through, or with a link that leads round in a circle", () => {
    const closed = run("closed", (at) => chmodSync(at, 0o000));
    try {
      // The superuser reads every folder.
      if (process.getuid?.() !== 0) expect(() => assertOwnRun("run-dir", closed, false)).toThrow(new Error("--run-dir cannot be looked through for links into private-data/"));
    } finally {
      chmodSync(join(closed, "generations", "g000001"), 0o700);
    }
    const circle = run("circle", (at) => symlinkSync("loop", join(at, "loop")));
    expect(() => assertOwnRun("run-dir", circle, false)).toThrow(new Error("--run-dir holds a link that cannot be followed"));
    expect(() => assertOwnRun("run-dir", join(circle, "generations", "g000001", "loop"), false)).toThrow(new Error("--run-dir is a link that cannot be followed"));
  });
});
