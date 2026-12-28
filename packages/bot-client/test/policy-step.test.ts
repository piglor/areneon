import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import {
  ACTIVE_FORMAT, activeFormatSample, decodeRequest, exportPaste, importPaste, loadEngine, loadRulesSnapshot, pairFeatureSetup, type PlaySettings, policyActor, type PolicyClient,
  type PolicyQueryInput, readTrainingRunConfig, resolveFormat, stampTeam, type StampedTeam, validateTeam, withTurnChoice,
} from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { openPolicyStep, PolicyStepError, PolicyStepLateError, policyStep, type PolicyStepSampling, type StepClient, unknownPokemon } from "../src/index.ts";
import { fixtureTeam, tempDir } from "./local-battle.ts";
import { recordedQuestions } from "./support/recorded-questions.ts";

// The policy step's own rules, with a stub in the worker's place: what is asked, what comes back, and what happens to late work.

const engine = loadEngine();
const snapshot = loadRulesSnapshot(engine.commit);
const questions = recordedQuestions();
const question = (i: number) => questions[i] as (typeof questions)[number];

interface Stub {
  client: StepClient;
  queries: PolicyQueryInput[];
  calls: string[];
  release: (() => void)[];
}

/** Gives candidate 2 the largest share and draws candidate 1. `hold` keeps each answer until `release`. */
function stub(options: { hold?: boolean; fail?: Error; begin?: () => Promise<void> } = {}): Stub {
  const queries: PolicyQueryInput[] = [];
  const calls: string[] = [];
  const release: (() => void)[] = [];
  const client: StepClient = {
    evaluate: async (battle, query) => {
      calls.push(`evaluate ${battle}`);
      queries.push(query as unknown as PolicyQueryInput);
      if (options.hold === true) await new Promise<void>((done) => release.push(done));
      if (options.fail !== undefined) throw options.fail;
      const prior_ppm = query.candidates.map((_, i) => (i === 2 ? 500_000 : 10)) as [number, ...number[]];
      return { identity: query.identity, prior_ppm, value_ppm: 612_345, ...(query.sampling.pick === undefined ? {} : { choice: query.candidates[1]?.choice as string }) };
    },
    beginGame: async () => {
      calls.push("beginGame");
      await options.begin?.();
    },
    close: async () => void calls.push("close"),
  };
  return { client, queries, calls, release };
}

const stepOn = (made: Stub, sampling: PolicyStepSampling = "sample", play?: PlaySettings) =>
  policyStep({ engine, snapshot, format: ACTIVE_FORMAT, pair: { client: made.client }, policy_id: "policy:stub", sampling, session_key: "00ff", ...(play === undefined ? {} : { play }) });
const ask = (i: number, battle = "b1", budget_ms = 20_000) => ({ battle, ...question(i), budget_ms });

describe("policyStep", () => {
  it("gives the request's identity, every candidate with its share, the value and the drawn move", async () => {
    const made = stub();
    const result = await stepOn(made, "sample", { temperature_ppm: 500_000 }).decide(ask(0));
    const [query] = made.queries as [PolicyQueryInput];
    expect(query.sampling).toMatchObject({ kind: "evaluate", pick: { temperature_ppm: 500_000 } });
    expect(result.identity).toEqual(query.identity);
    expect(result.identity.request_seq).toBe(1);
    expect(result.candidates.map(({ choice, pending }) => ({ choice, pending }))).toEqual(query.candidates);
    expect(result.candidates[2]?.share_ppm).toBe(500_000);
    expect(result.value_ppm).toBe(612_345);
    expect(result.choice).toBe(result.candidates[1]?.choice);
  });

  it("draws under the run's own play settings, and with none at temperature 1", async () => {
    const truncation = { kind: "threshold", min_ppm: 20_000 } as const;
    const [cut, bare] = [stub(), stub()];
    await stepOn(cut, "sample", { truncation }).decide(ask(0));
    await stepOn(bare).decide(ask(0));
    expect(cut.queries[0]?.sampling).toEqual({ kind: "evaluate", pick: { u: expect.any(Number) as number, truncation } });
    expect(bare.queries[0]?.sampling).toEqual({ kind: "evaluate", pick: { u: expect.any(Number) as number } });
  });

  it("takes the likeliest candidate with argmax, and draws nothing", async () => {
    const made = stub();
    const result = await stepOn(made, "argmax", { temperature_ppm: 500_000 }).decide(ask(0));
    expect(made.queries[0]?.sampling).toEqual({ kind: "evaluate" });
    expect(result.choice).toBe(result.candidates[2]?.choice);
  });

  it("starts a game per battle and keeps the worker between them", async () => {
    const made = stub();
    const step = stepOn(made);
    for (const [i, battle] of [[0, "b1"], [1, "b1"], [0, "b2"]] as const) await step.decide(ask(i, battle));
    expect(made.calls).toEqual(["beginGame", "evaluate b1", "evaluate b1", "beginGame", "evaluate b2"]);
    // The same request in another battle draws another number.
    const draws = made.queries.map((q) => (q.sampling as unknown as { pick: { u: number } }).pick.u);
    expect(new Set(draws).size).toBe(3);
    await step.close();
    expect(made.calls.at(-1)).toBe("close");
  });

  it("is late after its budget; the next decision waits for the worker, and one that waited too long is never sent", async () => {
    const made = stub({ hold: true });
    const step = stepOn(made);
    await expect(step.decide(ask(0, "b1", 200))).rejects.toThrow(PolicyStepLateError);
    await expect(step.decide(ask(1, "b1", 50))).rejects.toThrow(/did not decide within 50 ms/);
    const third = step.decide(ask(2));
    expect(made.queries).toHaveLength(1);
    made.release[0]?.();
    await expect.poll(() => made.queries.length).toBe(2);
    made.release[1]?.();
    expect((await third).identity.request_seq).toBe(made.queries[1]?.identity.request_seq);
    expect(made.queries[1]?.identity.request_seq).not.toBe(made.queries[0]?.identity.request_seq);
  });

  it("passes the worker's failure on, and asks again for the next request", async () => {
    const made = stub({ fail: new Error("the worker is gone") });
    const step = stepOn(made);
    await expect(step.decide(ask(0))).rejects.toThrow("the worker is gone");
    await expect(step.decide(ask(1))).rejects.toThrow("the worker is gone");
    expect(made.queries).toHaveLength(2);
  });

  it("fails every decision of a battle whose worker did not start, and tries again for the next battle", async () => {
    let starts = 0;
    const made = stub({ begin: async () => { if ((starts += 1) === 1) throw new Error("no start"); } });
    const step = stepOn(made);
    await expect(step.decide(ask(0))).rejects.toThrow("no start");
    await expect(step.decide(ask(1))).rejects.toThrow("no start");
    expect((await step.decide(ask(0, "b2"))).value_ppm).toBe(612_345);
  });

  it("refuses a channel that does not end at a request, and a team that is not the one in the battle", async () => {
    const step = stepOn(stub());
    const { channel } = question(1);
    await expect(step.decide({ ...ask(1), channel: { ...channel, lines: channel.lines.slice(0, -1) } as typeof channel })).rejects.toThrow(PolicyStepError);
    await expect(stepOn(stub()).decide({ ...ask(0), team: fixtureTeam("legal-synthetic.txt").reverse() })).rejects.toThrow();
  });
});

describe("openPolicyStep says in plain words what is missing", () => {
  const open = (runDir: string, more: { python?: string; generation?: number } = {}) =>
    openPolicyStep({ engine, snapshot, format: ACTIVE_FORMAT, runDir, python: process.execPath, sampling: "sample", session_key: "00", ...more });

  it("names the missing environment, run, format or generation", async () => {
    const { dir, remove } = tempDir("step");
    try {
      await expect(open(dir, { python: join(dir, "none") })).rejects.toThrow(/run "make setup" first/);
      await expect(open(dir)).rejects.toThrow(/is not a training run/);
      writeFileSync(join(dir, "run-config.json"), JSON.stringify({ format_id: "gen9other" }));
      await expect(open(dir)).rejects.toThrow(`the network was trained for gen9other, and the battle is ${ACTIVE_FORMAT}`);
      writeFileSync(join(dir, "run-config.json"), JSON.stringify({ format_id: ACTIVE_FORMAT }));
      await expect(open(dir)).rejects.toThrow(/no finished generation/);
      // The newest finished one is taken: 3 has no manifest yet.
      for (const g of ["g000001", "g000002", "g000003"]) mkdirSync(join(dir, "generations", g), { recursive: true });
      for (const g of ["g000001", "g000002"]) writeFileSync(join(dir, "generations", g, "manifest.json"), "{}");
      await expect(open(dir)).rejects.toThrow(/generation 2 cannot be used/);
      await expect(open(dir, { generation: 1 })).rejects.toThrow(/generation 1 cannot be used/);
    } finally {
      remove();
    }
  });
});

describe("the team the network reads", () => {
  /** The candidate-feature setup of a run that reads `probe-damage/1`: its hash is the one this checkout computes. */
  const setupOf = () => {
    const path = new URL("../../../fixtures/contracts/v1/training-run-config/valid/tiny.json", import.meta.url);
    const withHash = (feature_set_hash: string) => {
      const raw = activeFormatSample(JSON.parse(readFileSync(path, "utf8")) as { model: { encoder: Record<string, unknown> } });
      raw.model.encoder.options = { candidate_features: { feature_set: "probe-damage/1", feature_set_hash } };
      return pairFeatureSetup(engine, readTrainingRunConfig(raw));
    };
    try {
      return withHash("0".repeat(64));
    } catch (error) {
      return withHash(/computes as ([0-9a-f]{64})/.exec((error as Error).message)?.[1] as string);
    }
  };

  it("is the one the format plays: a team file without levels gives the rows of a training seat", async () => {
    const setup = setupOf() as NonNullable<ReturnType<typeof setupOf>>;
    const format = resolveFormat(engine, ACTIVE_FORMAT, snapshot);
    const paste = exportPaste(engine, question(0).team);
    const pasted = () => importPaste(engine, paste.replace(/^Level: 50 *\n/gm, ""));
    expect(pasted().map((set) => set.level)).not.toContain(50);
    // A training pool's team: judged by the validator, which fills in what the file leaves out.
    const played = pasted();
    expect(validateTeam(engine, format, played).valid).toBe(true);
    expect(played.every((set) => set.level === 50)).toBe(true);

    const made = stub();
    const featureSet = setup.statement;
    const step = policyStep({ engine, snapshot, format: ACTIVE_FORMAT, pair: { client: Object.assign(made.client, { featureSet }), features: setup.configs }, policy_id: "policy:stub", sampling: "sample", session_key: "00ff" });
    const asked: PolicyQueryInput[] = [];
    const client: PolicyClient = { featureSet, ask: async (_, query) => (asked.push(query), { choice: query.candidates[1]?.choice as string }) as Awaited<ReturnType<PolicyClient["ask"]>> };
    const seat = policyActor({
      client, battle: "b1", player: "p1", manifest: format.manifest, channel_class: "synthetic", seed: "00ff", game: 1, policy_id: "policy:stub", sampling: "sample", engine,
      team: stampTeam(played as StampedTeam["team"], new Set()), features: { configs: setup.configs },
    });
    const given = pasted();
    for (const [i, { channel }] of questions.entries()) {
      const { lines } = channel;
      const request = withTurnChoice(decodeRequest((lines.at(-1) as string).slice("|request|".length)), lines, undefined);
      await seat({ ...request, request_seq: lines.filter((line) => line.startsWith("|request|")).length }, { player: "p1", channel: lines });
      await step.decide({ ...ask(i), team: given });
      expect(made.queries[i]?.candidate_features).toBeDefined();
      expect(made.queries[i]?.candidate_features).toEqual(asked[i]?.candidate_features);
      expect(made.queries[i]?.observation).toEqual(asked[i]?.observation);
    }
    // The caller's own copy is left as it was.
    expect(given).toEqual(pasted());
  });

  it("is refused in plain words when the format does not allow it", async () => {
    const team = question(0).team.map((set) => ({ ...set, item: "Leftovers" }));
    await expect(stepOn(stub()).decide({ ...ask(0), team })).rejects.toThrow(`the team is not allowed in ${ACTIVE_FORMAT}: `);
  });
});

describe("unknownPokemon", () => {
  const team = fixtureTeam("legal-synthetic.txt");
  const withFirst = (species: string) => team.map((set, i) => (i === 0 ? { ...set, species } : set));

  it("knows the fixture team and the formes that only look different", () => {
    expect(unknownPokemon(engine, ACTIVE_FORMAT, team)).toEqual([]);
    expect(unknownPokemon(engine, ACTIVE_FORMAT, withFirst("Florges-Blue"))).toEqual([]);
  });

  it("names a Pokémon the network has no row for", () => {
    expect(unknownPokemon(engine, ACTIVE_FORMAT, withFirst("Notamon"))).toEqual(["Notamon"]);
  });
});
