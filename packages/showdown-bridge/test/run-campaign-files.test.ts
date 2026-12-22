import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { assertCampaignEvidence, campaignCanGoOn, isUnlistedCampaignFile, readRunCampaignFiles, RunCampaignFilesError, runCampaignFilesBytes } from "../src/index.ts";
import { SAMPLES_DIR } from "../src/samples.ts";

const dir = (kind: string): string => join(SAMPLES_DIR, `v1/run-campaign-files/${kind}`);
const load = (kind: string, name: string): unknown => JSON.parse(readFileSync(join(dir(kind), `${name}.json`), "utf8"));
const names = (kind: string): string[] => readdirSync(dir(kind)).map((f) => f.slice(0, -5)).sort();

// What the reader says of each sample the schema lets through.
const MESSAGES: Record<string, string> = {
  "dataset-twice": "dataset hashes must be sorted, each once",
  "datasets-unsorted": "dataset hashes must be sorted, each once",
  "file-is-a-directory": "a path cannot be both a file and a directory",
  "file-twice": "files must be sorted by path, each once",
  "files-unsorted": "files must be sorted by path, each once",
  "lists-a-log": "are not listed",
  "lists-itself": "are not listed",
  "lists-the-lock": "are not listed",
  "path-absolute": "paths must be safe relative paths",
  "path-parent-segment": "paths must be safe relative paths",
  "paths-differ-by-case": "paths must differ ignoring case",
};

describe("the RunCampaignFiles reader", () => {
  it("reads every valid sample, hands back a copy and writes canonical bytes", () => {
    for (const name of names("valid")) {
      const raw = load("valid", name);
      const list = readRunCampaignFiles(raw);
      expect(list).toEqual(raw);
      expect(list).not.toBe(raw);
      expect(JSON.parse(new TextDecoder().decode(runCampaignFilesBytes(list)))).toEqual(raw);
    }
  });

  it("refuses every invalid sample by the schema", () => {
    for (const name of names("invalid")) expect(() => readRunCampaignFiles(load("invalid", name)), name).toThrow(/invalid RunCampaignFiles/);
  });

  it("refuses what the schema cannot say, without quoting a path", () => {
    expect(names("reader-invalid")).toEqual(Object.keys(MESSAGES));
    for (const [name, message] of Object.entries(MESSAGES)) {
      const read = (): unknown => readRunCampaignFiles(load("reader-invalid", name));
      expect(read, name).toThrow(RunCampaignFilesError);
      expect(read, name).toThrow(message);
      expect(read, name).not.toThrow(/campaign\.json|shards|play/);
    }
  });

  it("takes only a campaign that passed as evidence, and knows which can go on", () => {
    const states = names("valid").map((name) => readRunCampaignFiles(load("valid", name)));
    expect(new Set(states.map((list) => list.state)).size).toBe(7);
    for (const list of states) {
      if (list.state === "passed") expect(() => assertCampaignEvidence(list)).not.toThrow();
      else expect(() => assertCampaignEvidence(list), list.state).toThrow("only a campaign that passed");
      expect(campaignCanGoOn(list), list.state).toBe(["hours_used", "stopped"].includes(list.state));
    }
    expect(() => assertCampaignEvidence({} as never)).toThrow(RunCampaignFilesError);
  });

  it("knows what may be in the folder without being listed", () => {
    for (const path of ["files.json", ".lock", "logs", "logs/a.log"]) expect(isUnlistedCampaignFile(path), path).toBe(true);
    for (const path of ["campaign.json", "logs.json", "shards/files.json", "x.lock"]) expect(isUnlistedCampaignFile(path), path).toBe(false);
  });
});
