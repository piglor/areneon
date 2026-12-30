import { mkdirSync, symlinkSync, utimesSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { newestRun } from "../src/newest-run.ts";
import { tempDir } from "./local-battle.ts";

const F = "gen9x";

describe("newestRun", () => {
  it("takes the run of the format that finished a generation last, a linked one too", () => {
    const { dir, remove } = tempDir("runs");
    try {
      const make = (at: string, format: string, generations: Record<string, number | null>) => {
        mkdirSync(join(at, "generations"), { recursive: true });
        writeFileSync(join(at, "run-config.json"), JSON.stringify({ format_id: format }));
        for (const [name, when] of Object.entries(generations)) {
          mkdirSync(join(at, "generations", name));
          if (when === null) continue; // still being made
          writeFileSync(join(at, "generations", name, "manifest.json"), "{}");
          utimesSync(join(at, "generations", name, "manifest.json"), when, when);
        }
      };
      const root = join(dir, ".tmp", "runs");
      expect(newestRun(dir, F, false)).toBeUndefined();
      mkdirSync(root, { recursive: true });
      expect(newestRun(dir, F, false)).toBeUndefined();
      make(join(root, "a"), F, { g000000: 10, g000001: 500, g000002: null });
      make(join(root, "b"), F, { g000000: 400 });
      make(join(root, "other-format"), "gen9y", { g000000: 900 });
      make(join(root, "unfinished"), F, { g000000: null });
      mkdirSync(join(root, "no-run"));
      expect(newestRun(dir, F, false)).toBe(join(root, "a"));
      make(join(dir, "elsewhere"), F, { g000000: 600 });
      symlinkSync(join(dir, "elsewhere"), join(root, "linked"));
      expect(newestRun(dir, F, false)).toBe(join(root, "linked"));
      // A private run is found only when asked for, and then nothing else is.
      expect(newestRun(dir, F, true)).toBeUndefined();
      const own = join(dir, "private-data", "runs", "own");
      make(own, F, { g000000: 990 });
      expect(newestRun(dir, F, false)).toBe(join(root, "linked"));
      expect(newestRun(dir, F, true)).toBe(own);
    } finally {
      remove();
    }
  });
});
