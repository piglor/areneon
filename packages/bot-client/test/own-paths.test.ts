import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, relative } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { assertOwnPaths } from "../src/own-paths.ts";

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

  it("refuses a link that leads round in a circle", () => {
    symlinkSync(join(dir, "circle-b"), join(dir, "circle-a"));
    symlinkSync(join(dir, "circle-a"), join(dir, "circle-b"));
    expect(() => assertOwnPaths({ team: join(dir, "circle-a") }, false)).toThrow("--team is a link that cannot be followed");
  });
});
