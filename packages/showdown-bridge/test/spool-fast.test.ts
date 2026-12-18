// The spool a session driver hands from the writers to the stream: one body per Episode that the stream hashes and writes whole.
// A wrong header, another Episode's or run's spool, a truncated file and a file of the old format are refused; the stream bytes
// and `stream_sha256` are those of the lines `jcs` prints, spooled or not.
import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { PrivateTeamSpec } from "@areneon/schema/types/v1/private-team-spec.ts";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { type Json, jcs } from "../src/canonical-json.ts";
import { goldenBattle, syntheticTeam } from "../src/golden.ts";
import { type Episode, episodeFromRecord, episodeHash, loadEngine, nodeSha256, readSpool, spoolExamples, stampTeam, TrainingLoaderError, writeStoredTrainingStream } from "../src/index.ts";
import { examplesOf, readSpoolBody } from "../src/training-loader.ts";
import { ACTIVE_FORMAT } from "../src/active-regulation.ts";
import { teamFixtures } from "../src/team-fixtures.ts";

const teamFx = teamFixtures(ACTIVE_FORMAT);

const KNOWN = teamFx.syntheticHashes(loadEngine(), syntheticTeam());
const team = stampTeam(syntheticTeam() as PrivateTeamSpec["team"], KNOWN);
const POLICY = "first-legal";
const setup = { known_synthetic: KNOWN, behaviour_policy_id: POLICY };
let episode: Episode;
let hash: string;
let dir: string;
beforeAll(async () => {
  const record = await goldenBattle(loadEngine());
  episode = await episodeFromRecord(record, "p1", { team, opponent_team: team, known_synthetic: KNOWN, behaviour_policy_id: POLICY, collection: { kind: "league", run_id: "league-1", seed: record.seed, opponent_policy_id: POLICY } });
  hash = await episodeHash(episode, nodeSha256);
  dir = mkdtempSync(join(tmpdir(), "areneon-spool-fast-"));
  writeFileSync(join(dir, `${hash}.json`), `${jcs(episode as unknown as Json)}\n`);
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const spoolInto = async (name: string): Promise<{ spool: string; file: string }> => {
  const spool = join(dir, name);
  mkdirSync(spool);
  await spoolExamples({ episode, observations: undefined }, hash, setup, {}, join(spool, `${hash}.jsonl`));
  return { spool, file: join(spool, `${hash}.jsonl`) };
};
const input = { evaluation_manifests: [], known_synthetic: KNOWN, behaviour_policy_id: POLICY };
const stream = (spool: string | undefined, name: string, limits: { chunk_chars?: number; max_string_chars?: number } = {}) =>
  writeStoredTrainingStream({ ...input, episodes: [{ hash, path: join(dir, `${hash}.json`) }], ...(spool === undefined ? {} : { spool }) }, { path: join(dir, name), ...limits });

describe("the spool body", () => {
  it("holds the jcs line of every example, in order, and its header counts them", async () => {
    const { file, spool } = await spoolInto("body");
    const reference = (await examplesOf(episode, hash, undefined, undefined)).map((example) => `${jcs(example as unknown as Json)}\n`);
    const body = readSpoolBody(file, hash);
    expect(body?.text).toBe(reference.join(""));
    expect(body?.lines).toBe(reference.length);
    expect(readSpool(file, hash)).toEqual(reference);
    expect(readSpoolBody(join(spool, "missing.jsonl"), hash)).toBeUndefined();
  });

  it("gives the stream the bytes and the hash of the jcs lines, spooled or not, whole or line by line", async () => {
    const { spool } = await spoolInto("same");
    const reference = (await examplesOf(episode, hash, undefined, undefined)).map((example) => `${jcs(example as unknown as Json)}\n`).join("");
    const plain = await stream(undefined, "plain.jsonl");
    expect(readFileSync(join(dir, "plain.jsonl"), "utf8")).toBe(reference);
    expect(plain.stream_sha256).toBe(createHash("sha256").update(reference, "utf8").digest("hex"));
    for (const [name, limits] of [["whole.jsonl", {}], ["lines.jsonl", { chunk_chars: 64, max_string_chars: reference.length }]] as const) {
      const spooled = await stream(spool, name, limits);
      expect(spooled).toEqual(plain);
      expect(readFileSync(join(dir, name), "utf8")).toBe(reference);
    }
  });

  it("is refused when it is truncated, has a line added or a line cut, or is of the old format", async () => {
    const { file, spool } = await spoolInto("refused");
    const text = readFileSync(file, "utf8");
    const header = text.slice(0, text.indexOf("\n"));
    const bad = [
      text.slice(0, -7),
      text.slice(0, text.indexOf("\n", text.indexOf("\n") + 1) + 1),
      `${text}{"extra":1}\n`,
      `${header.replace("training-spool/2", "training-spool/1")}\n${text.slice(header.length + 1)}`,
      `${header}\n`,
    ];
    for (const content of bad) {
      writeFileSync(file, content);
      expect(() => readSpoolBody(file, hash)).toThrow(TrainingLoaderError);
      await expect(stream(spool, "refused.jsonl")).rejects.toThrow(/spooled Episode/);
    }
  });
});
