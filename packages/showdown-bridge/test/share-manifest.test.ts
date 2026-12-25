import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { readShareManifest, type ShareManifest, ShareManifestError, shareManifestBytes, shareManifestHash } from "../src/index.ts";
import { SAMPLE_HASHES, SAMPLES_DIR } from "../src/samples.ts";

const DIR = "v1/share-manifest";
const load = (kind: string, name: string): ShareManifest => JSON.parse(readFileSync(join(SAMPLES_DIR, DIR, kind, `${name}.json`), "utf8")) as ShareManifest;
const names = (kind: string): string[] => readdirSync(join(SAMPLES_DIR, DIR, kind)).map((f) => f.slice(0, -5)).sort();

const SORTED = "a list of games must be sorted";
const ONCE = "a game is listed twice";
const ENVIRONMENT = "graph_config_hash and r_inv are given for native play and only then";
const AUDIT = "an audit compares no more decisions than there are and finds no more differences than it compares";
const SHADOW = "the shadow replays games that were played to an end, and only those can differ";
// The first refusal each reader-invalid sample draws; the Python twin's test holds the same words.
const MESSAGES: Record<string, string> = {
  "audit-finds-more-than-it-compares": AUDIT,
  "audits-compare-more-than-there-is": AUDIT,
  "extra-audit-finds-more-than-it-compares": AUDIT,
  "file-is-directory": "a path cannot be both a file and a directory",
  "game-both-played-and-skipped": ONCE,
  "game-listed-twice": ONCE,
  "games-unsorted": SORTED,
  "instruction-sets-unsorted": "instruction_sets must be sorted, each once",
  "native-without-r-inv": ENVIRONMENT,
  "no-games-part": "a share holds at least one part of kind games",
  "pair-of-the-same-generation": "the pair that played must be of an earlier generation",
  "parts-unsorted": "files must be sorted by path, each once",
  "path-parent-segment": "paths must be safe relative paths",
  "paths-differ-by-case": "paths must differ ignoring case",
  "shadow-difference-in-a-game-not-replayed": SHADOW,
  "shadow-game-both-replayed-and-not": ONCE,
  "shadow-games-unsorted": SORTED,
  "shadow-of-a-forfeited-game": SHADOW,
  "showdown-with-a-graph": ENVIRONMENT,
};

describe("the ShareManifest reader", () => {
  it("reads every valid sample, hands back a copy and hashes it as the corpus says", async () => {
    const hashes = JSON.parse(readFileSync(join(SAMPLES_DIR, SAMPLE_HASHES), "utf8")) as Record<string, string>;
    expect(names("valid")).toEqual(["native", "native-with-an-extra-audit", "native-with-the-torch-capability", "showdown-on-a-cpu"]);
    for (const name of names("valid")) {
      const raw = load("valid", name);
      const manifest = readShareManifest(raw);
      expect(manifest).toEqual(raw);
      expect(manifest).not.toBe(raw);
      expect(await shareManifestHash(manifest)).toBe(hashes[`${DIR}/valid/${name}.json`]);
      expect(JSON.parse(new TextDecoder().decode(shareManifestBytes(manifest)))).toEqual(raw);
    }
  });

  it("refuses every invalid sample at the schema", () => {
    for (const name of names("invalid")) expect(() => readShareManifest(load("invalid", name)), name).toThrow("invalid ShareManifest");
  });

  it("holds a message for every reader-invalid sample and refuses it with those words, quoting no path", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(MESSAGES).sort());
    for (const name of names("reader-invalid")) {
      expect(() => readShareManifest(load("reader-invalid", name)), name).toThrow(ShareManifestError);
      expect(() => readShareManifest(load("reader-invalid", name)), name).toThrow(MESSAGES[name] as string);
      expect(() => readShareManifest(load("reader-invalid", name)), name).not.toThrow(/\.json/);
    }
  });
});
