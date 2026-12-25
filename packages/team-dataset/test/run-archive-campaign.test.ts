import { existsSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { InMemoryObjectStore, ObjectStore } from "@areneon/object-store";
import { jcs, type Json } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BUCKET, ENV_TOKEN } from "../../object-store/test/support.ts";
import { PAIR_ACTOR_FORFEIT, QUEUED_SWITCH_OFFERED, UNPLAYABLE_ENGINE_ERROR } from "../src/native-campaign.ts";
import { assertPairHealthReport, readPairCampaignState } from "../src/pair-campaign-files.ts";
import { evaluationKey, evaluationsPrefix, openRun, RunArchiveError, sha256Of, walk } from "../src/run-archive.ts";
import { takeClaim } from "../src/run-archive-claim.ts";
import { runArchiveCli } from "../src/run-archive-cli.ts";
import { runArchiveDeleteCli } from "../src/run-archive-delete.ts";
import { WatchLog } from "../src/run-archive-watch.ts";
import type { CampaignPorts } from "../src/run-archive-campaign.ts";
import { pushEvaluation, storedEvaluations } from "../src/run-archive-evaluation.ts";
import { storeUntil } from "../src/run-archive-pause.ts";
import { pullRun } from "../src/run-archive-pull.ts";
import { lockFile, pushCommitted } from "../src/run-archive-push.ts";
import { CONFIG_HASH, DATASET_HASH, evaluate, makeRun, newStore, put, removeDir, RUN_KEY, scratchDir, tinyConfig, watchState } from "./run-archive-support.ts";

type Rec = Record<string, unknown>;
const changed = (value: Rec, change: Rec): Rec => ({ ...value, ...change });
const TEAMS = ["1", "2", "3"].map((digit) => digit.repeat(64));
const ports: CampaignPorts = {
  teams: () => new Set(TEAMS),
  readers: { "campaign.json": readPairCampaignState, "pair-tests.health.json": assertPairHealthReport },
};
const IDENTITY: Rec = {
  lineage_id: tinyConfig().lineage_id, run_config_hash: CONFIG_HASH, generation: 0, member: null, checkpoints: { preview: "a".repeat(64), battle: "b".repeat(64) },
  encoder_version: `enc1:${"c".repeat(64)}`, features_hash: null, play: { temperature_ppm: 1_000_000 }, policy_id: `policy:${"d".repeat(64)}`, mode: "sample", sheet_hash: "e".repeat(64),
};
const SOURCE: Rec = {
  fork_commit: "f".repeat(40), pool_hash: "4".repeat(64), format_id: tinyConfig().format_id, max_turns: 100, shown_species: "5".repeat(64), refused: { teams: 1, entities: [{ entity: "item:mirrorherb", teams: 1 }] },
  actor_mix: { mixes: ["uniform-all", "pair"], pair: IDENTITY, open_format: "openformat", pair_tests_sha256: "6".repeat(64) },
};
const BATTLE: Rec = {
  source: SOURCE, index: 0, battle_id: "fresh/pair/0", format_id: "openformat", seed: "sodium,3e42", team_hashes: { p1: TEAMS[0], p2: TEAMS[1] }, steps: 2, base: ["ability:blaze", "species:charizard"],
  exercised: [[], ["move:protect"]], classes: [["residual_order"], []], difference: null, blocks: { requests: 9, refused: 0 }, ms: { record: 5, natural: 1, forced: 1 },
};
const UNPLAYABLE: Rec = { source: SOURCE, index: 1, unplayable: { phase: "record", engine_error: "choices-done-after-request", turn: 3, request_seq: 7 } };
const PAIR_TESTS: Rec = {
  format: "pair-tests/1", policy_id: IDENTITY.policy_id, t1: { preview_alarm: false, battle_alarm: false, report_sha256: "7".repeat(64) }, t2: { games: 400, score_lower_bound_ppm: 600_000, record_sha256: "8".repeat(64) },
  t3: { steps_per_group: 9, distance_ppm: 5, scripted_distance_ppm: 9, shards_sha256: ["9".repeat(64)] },
};

const STATE: Rec = {
  format: "pair-campaign/1", settings: { policy_id: IDENTITY.policy_id, fork_commit: SOURCE.fork_commit, dataset_hash: DATASET_HASH, rule_sha256: "0".repeat(64), native_sha256: "1".repeat(64), processes: 6 }, used_ms: 9, sampled: true, test_end: 40,
  state: "passed", cause: null, battle: null, tests: { t1: PAIR_TESTS.t1 },
};
/** `campaign.json` as the command leaves it at each end. */
const ended = (state: string): Rec =>
  changed(STATE, { state, ...({ difference: { battle: 7 }, unplayable: { battle: 7 }, tests_failed: { cause: "t1" }, rule_not_met: { cause: "too_few" }, stopped: { cause: "signal" } } as Record<string, Rec>)[state] });
const ROLE: Rec = { decisions: 9, state_spread: 0.5, start_spread: null, start_skipped: false, swap_left_out: 0, value_sd: 0.1, opponent_swap: { total_variation: 0.2, logit_share: 0.3 }, own_swap: null, alarms: [] };
const HEALTH: Rec = { generation: 0, seed: 1, warm_started: false, status: "ok", roles: { preview: ROLE, battle: ROLE } };

let root: string;
let dir: string;
let at: string;
let store: InMemoryObjectStore;
beforeEach(() => {
  root = scratchDir();
  dir = makeRun(root, 1);
  at = `${dir}.campaign`;
  store = newStore();
});
afterEach(() => removeDir(root));

const lines = (...rows: Rec[]): string => rows.map((row) => `${JSON.stringify(row)}\n`).join("");
/** Write the list last, as the command does. */
function finish(change: Rec = {}): void {
  rmSync(join(at, "files.json"), { force: true });
  const paths = walk(at, ".").map((path) => path.slice(2)).filter((path) => path !== ".lock" && !path.startsWith("logs/")).sort();
  const files = paths.map((path) => ({ path, size: readFileSync(join(at, path)).byteLength, sha256: sha256Of(readFileSync(join(at, path))) }));
  put(at, "files.json", jcs({ schema_version: 1, data_class: "synthetic", run_key: RUN_KEY, run_config_hash: CONFIG_HASH, generation: 0, state: "passed", dataset_hashes: [DATASET_HASH], files, ...change } as unknown as Json));
}
/** A finished campaign; `files` replaces or adds. */
function campaign(files: Record<string, string> = {}, change: Rec = {}): void {
  removeDir(at);
  evaluate(join(root, "other"), "progress", 0);
  const record = readFileSync(join(root, "other.progress/g000000/progress.json"), "utf8");
  const whole = {
    "campaign.json": JSON.stringify(ended((change.state as string | undefined) ?? "passed")), "pair-tests.health.json": JSON.stringify(HEALTH), "pair-identity.json": JSON.stringify(IDENTITY), "pair-tests.json": JSON.stringify(PAIR_TESTS), "progress/g000000/progress.json": record,
    "shards/shard-0.jsonl": lines(BATTLE, UNPLAYABLE), "tests/shard-0.jsonl": lines({ ...BATTLE, team_hashes: { p1: TEAMS[2], p2: TEAMS[2] } }), "logs/play.log": "/home/ada", ".lock": "", ...files,
  };
  for (const [path, content] of Object.entries(whole)) put(at, path, content);
  finish(change);
}
const push = async (use = ports): Promise<number> => pushEvaluation(store, await openRun(dir), "campaign", [], 1000, use);
const code = async (use = ports): Promise<string> => {
  try {
    await push(use);
  } catch (error) {
    if (error instanceof RunArchiveError) return error.code;
    throw error;
  }
  return "none";
};

describe("storing the battle campaign of a run's pair", () => {
  it("stores what its list names and the list, not the logs, and a pull brings it back", async () => {
    campaign();
    expect(await push()).toBe(0);
    expect(await push()).toBe(0);
    const [stored] = await storedEvaluations(store, RUN_KEY);
    expect(stored?.files.map((file) => file.path)).toEqual(["campaign.json", "files.json", "pair-identity.json", "pair-tests.health.json", "pair-tests.json", "progress/g000000/progress.json", "shards/shard-0.jsonl", "tests/shard-0.jsonl"].map((path) => `campaign/${path}`));
    expect(await store.head(evaluationKey(RUN_KEY, "campaign", 0))).not.toBeNull();
    await pushCommitted(store, await openRun(dir));
    const out = join(root, "home");
    await pullRun({ store, runKey: RUN_KEY, out, provenance: () => undefined, sheetConfig: () => "", slim: true });
    for (const { path } of stored?.files ?? []) expect(readFileSync(`${out}.${path}`), path).toEqual(readFileSync(`${dir}.${path}`));
    expect(existsSync(`${out}.campaign/logs`)).toBe(false);
  });

  it("refuses one that is going on, is not finished, or is not what its list says", async () => {
    campaign();
    const unlock = lockFile(join(at, ".lock")) as () => void;
    expect(await code()).toBe("evaluation_running");
    unlock();
    const list = readFileSync(join(at, "files.json"), "utf8");
    rmSync(join(at, "files.json"));
    expect(await code()).toBe("evaluation_unfinished");
    for (const text of ["{", `${list}\n`, list.replace('"size":', '"size":1')]) {
      put(at, "files.json", text);
      expect(await code(), text.slice(0, 5)).toBe("evaluation_changed");
    }
    put(at, "files.json", list);
    for (const [path, words] of [["notes.txt", "a file its list does not name"], ["shards/shard-9.jsonl.part", "cut short"], ["shards/.shard-9.jsonl", "cut short"], ["campaign.json.TMP", "cut short"]] as const) {
      put(at, path, "x");
      const message = await push().then(() => "", (error: Error) => error.message);
      expect(message, path).toContain(words);
      expect(message, path).not.toMatch(/notes|shard-9/); // the kind of problem, never the file
      expect(await code(), path).toBe("evaluation_changed");
      rmSync(join(at, path));
    }
    rmSync(join(at, "tests/shard-0.jsonl"));
    await expect(push()).rejects.toThrow("is gone, or is not the one its list names");
    campaign();
    writeFileSync(join(at, "campaign.json"), JSON.stringify(changed(STATE, { used_ms: 10 })));
    expect(await code()).toBe("evaluation_changed");
    expect(store.writes).toEqual([]);
  });

  it.each(["tests/shard-0.jsonl", "files.json"])("gives no index to a campaign whose %s changed between the check and the upload", async (path) => {
    campaign();
    const before = readFileSync(join(at, path));
    const racing = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: (key: string, body: Uint8Array) => (writeFileSync(join(at, path), Buffer.concat([before, before])), store.putIfAbsent(key, body)),
    });
    const outcome = await pushEvaluation(racing, await openRun(dir), "campaign", [], 1000, ports).then(() => "stored", (error: Error) => error.message);
    // The list is held in memory from its one reading, so only a listed file can differ.
    expect(outcome).toContain(path === "files.json" ? "stored" : "changed while it was being stored");
    const [stored] = await storedEvaluations(store, RUN_KEY);
    if (path === "files.json") expect(stored?.files.find((file) => file.path === "campaign/files.json")?.sha256).toBe(sha256Of(before));
    else expect(stored).toBeUndefined();
  });

  it("is deleted from the bucket only when all of it is at home", async () => {
    put(`${dir}.watch`, "watch.json", watchState());
    campaign({}, { state: "difference" });
    const run = await openRun(dir);
    const watch = await WatchLog.open(store, run);
    await watch.push();
    await pushCommitted(store, run, { watch: 0 });
    await push();
    const home = join(root, "home");
    await pullRun({ store, runKey: RUN_KEY, out: home, provenance: () => undefined, sheetConfig: () => "" });
    const said: string[] = [];
    const gone: string[] = [];
    const cli = (...more: string[]): Promise<number> =>
      runArchiveDeleteCli(["--run-dir", home, "--bucket", BUCKET, ...more], { env: ENV_TOKEN, openStore: () => store, openRemover: () => ({ remove: (key) => Promise.resolve(gone.push(key) > 0) }), out: (line) => said.push(line), err: (line) => said.push(line) });
    for (const path of ["shards/shard-0.jsonl", "campaign.json", "files.json"]) {
      const file = join(`${home}.campaign`, path);
      const bytes = readFileSync(file);
      for (const change of [() => rmSync(file), () => writeFileSync(file, bytes.subarray(1))]) {
        change();
        said.length = 0;
        expect(await cli(), path).toBe(1);
        expect((JSON.parse(said[0] as string) as { refusals: object[] }).refusals, path).toEqual([{ code: "evaluation_changed" }]);
        expect(await cli("--delete"), path).toBe(1);
      }
      writeFileSync(file, bytes);
    }
    expect(gone).toEqual([]);
    expect(await cli("--delete")).toBe(0);
    expect(gone.sort()).toEqual(store.keys());
  });

  it.each(["difference", "unplayable", "tests_failed", "rule_not_met"])("stores a campaign that ended with %s, and nothing may change after it", async (state) => {
    campaign({}, { state });
    rmSync(join(at, "pair-tests.json")); // a test that was not passed leaves no results
    finish({ state });
    expect(await push()).toBe(0);
    const [stored] = await storedEvaluations(store, RUN_KEY);
    expect(stored?.state).toBe(state);
    put(at, "shards/shard-0.jsonl", lines(BATTLE, UNPLAYABLE, BATTLE));
    put(at, "campaign.json", JSON.stringify(ended("passed")));
    finish({ state: "passed" });
    expect(await code()).toBe("evaluation_changed");
  });

  it("stores the health report of a pair that failed its first test, alarms and all, and a campaign that was stopped before it had one", async () => {
    const alarmed = changed(HEALTH, { status: "alarm", roles: { preview: ROLE, battle: changed(ROLE, { alarms: ["state_spread", "non_finite"] }) } });
    campaign({ "pair-tests.health.json": JSON.stringify(alarmed) }, { state: "tests_failed" });
    expect(await push()).toBe(0);
    store = newStore();
    campaign({}, { state: "stopped" });
    for (const path of ["pair-tests.json", "pair-tests.health.json", "progress", "shards"]) removeDir(join(at, path));
    put(at, "campaign.json", JSON.stringify(changed(ended("stopped"), { cause: "not_agreed", test_end: 0, tests: {} })));
    finish({ state: "stopped" });
    expect(await push()).toBe(0);
    expect((await storedEvaluations(store, RUN_KEY))[0]?.files.map((file) => file.path)).toEqual(["campaign.json", "files.json", "pair-identity.json", "tests/shard-0.jsonl"].map((path) => `campaign/${path}`));
  });

  it("refuses a list that says another end than the campaign itself", async () => {
    for (const state of ["difference", "unplayable", "tests_failed", "rule_not_met", "hours_used", "stopped"]) {
      campaign({ "campaign.json": JSON.stringify(ended(state)) }, { state: "passed" });
      expect(await code(), state).toBe("evaluation_private");
    }
    expect(store.writes).toEqual([]);
  });

  it.each(["hours_used", "stopped"])("stores a campaign that ended with %s as far as it is, and again when it went on", async (state) => {
    campaign({}, { state });
    expect(await push()).toBe(0);
    put(at, "shards/shard-0.jsonl", lines(BATTLE, UNPLAYABLE, BATTLE));
    put(at, "shards/shard-1.jsonl", lines(BATTLE));
    put(at, "campaign.json", JSON.stringify(changed(ended("passed"), { used_ms: 99 })));
    rmSync(join(at, "files.json"));
    expect(await code()).toBe("evaluation_unfinished"); // it goes on
    for (const [path, content] of [["shards/shard-0.jsonl", lines(UNPLAYABLE, BATTLE)], ["pair-identity.json", `${JSON.stringify(IDENTITY)}\n`]] as const) {
      const before = readFileSync(join(at, path), "utf8");
      put(at, path, content); // not what was stored, and more
      finish();
      expect(await code(), path).toBe("evaluation_changed");
      put(at, path, before);
    }
    const tests = readFileSync(join(at, "tests/shard-0.jsonl"), "utf8");
    removeDir(join(at, "tests"));
    finish();
    expect(await code()).toBe("evaluation_changed"); // battles that were stored are gone
    put(at, "tests/shard-0.jsonl", tests);
    finish();
    expect(await push()).toBe(1);
    expect((await storedEvaluations(store, RUN_KEY))[0]?.state).toBe("passed");
  });

  const mix = SOURCE.actor_mix as Rec;
  const shard = (row: Rec): Record<string, string> => ({ "shards/shard-0.jsonl": lines(row) });
  const unplayable = (change: Rec): Record<string, string> => shard(changed(UNPLAYABLE, { unplayable: changed(UNPLAYABLE.unplayable as Rec, change) }));
  it.each<[string, Record<string, string>, Rec?]>([
    ["a battle with a team that is not of the dataset", shard(changed(BATTLE, { team_hashes: { p1: TEAMS[0], p2: "0".repeat(64) } }))],
    ["a battle without its teams' hashes", shard(changed(BATTLE, { team_hashes: { p1: TEAMS[0] } }))],
    ["a battle with a field nobody knows", shard(changed(BATTLE, { teams: "Charizard @ Life Orb" }))],
    ["a team where an entity belongs", shard(changed(BATTLE, { base: ["Charizard @ Life Orb\nAbility: Blaze"] }))],
    ["a team in a difference", shard(changed(BATTLE, { difference: { mode: "natural", kind: "state", step: 1, seat: null, where: "Charizard @ Life Orb" } }))],
    ["a battle of another pair", shard(changed(BATTLE, { source: changed(SOURCE, { actor_mix: changed(mix, { pair: changed(IDENTITY, { policy_id: `policy:${"0".repeat(64)}` }) }) }) }))],
    ["a battle of a corpus without a pair", shard(changed(BATTLE, { source: changed(SOURCE, { actor_mix: undefined }) }))],
    ["a battle of another format", shard(changed(BATTLE, { source: changed(SOURCE, { format_id: "otherformat" }) }))],
    ["a battle in a format its corpus does not name", shard(changed(BATTLE, { format_id: "otherformat" }))],
    ["a team where the word of the draws belongs", shard(changed(BATTLE, { source: changed(SOURCE, { actor_mix: changed(mix, { draws: "Charizard @ Life Orb" }) }) }))],
    ["a corpus with a field nobody knows", shard(changed(BATTLE, { source: changed(SOURCE, { note: "x" }) }))],
    ["two corpora in one shard", { "shards/shard-0.jsonl": lines(BATTLE, changed(BATTLE, { source: changed(SOURCE, { max_turns: 50 }) })) }],
    ["a line cut short", { "shards/shard-0.jsonl": lines(BATTLE).trimEnd() }],
    ["a line that is no battle", { "shards/shard-0.jsonl": "[]\n" }],
    ["an unplayable battle with words of its own", unplayable({ engine_error: "Charizard could not move" })],
    ["an unplayable battle with a field nobody knows", unplayable({ team: "x" })],
    ["a forfeit with words of its own", unplayable({ engine_error: "pair-actor-forfeit", forfeit: { player: "p1", request_seq: 1, cause: "crash", detail: "Charizard" } })],
    ["another run's pair", { "pair-identity.json": JSON.stringify(changed(IDENTITY, { run_config_hash: "0".repeat(64) })) }],
    ["a member of a population", { "pair-identity.json": JSON.stringify(changed(IDENTITY, { member: "m0" })) }],
    ["test results of another pair", { "pair-tests.json": JSON.stringify(changed(PAIR_TESTS, { policy_id: "x" })) }],
    ["test results with a field nobody knows", { "pair-tests.json": JSON.stringify(changed(PAIR_TESTS, { t1: { ...(PAIR_TESTS.t1 as Rec), note: "x" } })) }],
    ["a settings file its reader refuses", { "campaign.json": JSON.stringify(changed(STATE, { team: "x" })) }],
    ["a health report with an alarm's words", { "pair-tests.health.json": JSON.stringify(changed(HEALTH, { roles: { preview: ROLE, battle: changed(ROLE, { alarms: ["Charizard"] }) } })) }],
    ["a file nobody has a reader for", { "notes.json": "{}" }],
    ["a file whose name is a property of every object", { "constructor": "{}" }],
    ["an evaluation file that is none", { "progress/g000000/teams.txt": "x" }],
    ["an evaluation of the private class", { "progress/g000000/progress.json": '{"data_class":"private"}' }],
    ["the list of another run", {}, { run_key: "another-run" }],
    ["the list of another dataset", {}, { dataset_hashes: ["0".repeat(64)] }],
    ["the list of another generation", {}, { generation: 1 }],
  ])("takes %s for private: nothing is stored", async (_, files, change) => {
    campaign(files, change);
    expect(await code()).toBe("evaluation_private");
    expect(store.writes).toEqual([]);
    campaign(); // the control
    expect(await code()).toBe("none");
  });

  it("refuses every campaign when the run's dataset cannot be proven synthetic, and never says why in its reader's words", async () => {
    campaign();
    const failing: CampaignPorts = { ...ports, teams: () => { throw new Error("team 7 is Charizard"); } };
    expect(await code(failing)).toBe("evaluation_private");
    await expect(push(failing)).rejects.not.toThrow(/Charizard/);
    expect(await code({ ...ports, teams: () => new Set() })).toBe("evaluation_private");
    expect(store.writes).toEqual([]);
  });

  it("stores nothing that names a home directory", async () => {
    const open: CampaignPorts = { ...ports, readers: { ...ports.readers, "campaign.json": () => ({ state: "passed" }) } };
    campaign({ "campaign.json": '{"out":"\\u002fhome/ada"}' });
    expect(await code(open)).toBe("record_personal");
    expect(store.writes).toEqual([]);
  });

  describe("release", () => {
    let said: string[];
    let teams: Set<string>;
    const unwanted = (): never => {
      throw new Error("not used here");
    };
    const cli = (command: string, ...more: string[]): Promise<number> => {
      said = [];
      return runArchiveCli([command, "--run-dir", dir, "--bucket", BUCKET, ...more], {
        env: ENV_TOKEN, openStore: () => store, deleteIsDenied: () => Promise.resolve(true), provenance: unwanted, sheetConfig: unwanted, alive: () => false, sleep: unwanted, syntheticDataset: unwanted,
        syntheticTeams: (config) => (config.team_dataset?.dataset_hash === DATASET_HASH ? teams : new Set()), out: (line) => said.push(line), err: (line) => said.push(line),
      });
    };
    const NOT_STORED = "so lost with this machine: the evaluation results in campaign (run archive refused: an evaluation is not proven";
    beforeEach(() => {
      put(`${dir}.watch`, "watch.json", watchState());
      teams = new Set(TEAMS);
    });

    it("stores a campaign itself, takes one that failed, and refuses while it cannot be proven synthetic", async () => {
      campaign({}, { state: "difference" });
      teams = new Set();
      expect(await cli("release")).toBe(1);
      expect(said.join("\n")).toContain(NOT_STORED);
      expect(await cli("release", "--give-up-campaign")).toBe(1); // it is not unfinished: that flag is not for this
      teams = new Set(TEAMS);
      expect(await cli("release")).toBe(0);
      expect(said.at(-1)).toContain('"losses":[]}');
      expect((await storedEvaluations(store, RUN_KEY))[0]?.state).toBe("difference");
      expect(await cli("push-evaluations")).toBe(0);
      expect(said.at(-1)).toContain('"evaluations":{"campaign":0}');
    });

    it.each(["hours_used", "stopped"])("gives up a campaign that ended with %s only by its own flag, and stores what there is", async (state) => {
      campaign({}, { state });
      for (const flags of [[], ["--anyway"]]) {
        expect(await cli("release", ...flags)).toBe(1);
        expect(said.at(-1)).toContain("campaign_unfinished");
      }
      expect((await storedEvaluations(store, RUN_KEY))[0]?.state).toBe(state);
      expect(await cli("release", "--give-up-campaign")).toBe(0);
      expect(said.at(-1)).toContain('"losses":[],"campaign_given_up":true');
    });

    it("needs both flags when what there is could not be stored either", async () => {
      campaign({}, { state: "stopped" });
      teams = new Set();
      expect(await cli("release", "--give-up-campaign")).toBe(1);
      expect(said.join("\n")).toContain(NOT_STORED);
      expect(await cli("release", "--anyway")).toBe(1);
      expect(await cli("release", "--anyway", "--give-up-campaign")).toBe(0);
    });

    it("gives up one that was cut off without its list only by the flag, and says that nothing of it is stored", async () => {
      campaign();
      rmSync(join(at, "files.json"));
      expect(await cli("release", "--anyway")).toBe(1);
      expect(said.at(-1)).toContain("nothing of it is stored");
      expect(await cli("release", "--give-up-campaign")).toBe(0);
      expect(await storedEvaluations(store, RUN_KEY)).toEqual([]);
    });

    it("never lets the machine go while a campaign is playing, whatever the flags", async () => {
      campaign({}, { state: "stopped" });
      const unlock = lockFile(join(at, ".lock")) as () => void;
      expect(await cli("release", "--anyway", "--give-up-campaign")).toBe(1);
      expect(said.at(-1)).toContain("evaluation_running");
      expect(store.writes).toEqual([]);
      unlock();
      expect(await cli("push", "--give-up-campaign")).toBe(2);
    });
  });

  it("knows the campaign's fixed words, and accepts the optional parts of a line in every form", async () => {
    expect([UNPLAYABLE_ENGINE_ERROR, PAIR_ACTOR_FORFEIT, QUEUED_SWITCH_OFFERED]).toEqual(["choices-done-after-request", "pair-actor-forfeit", "queued-switch-offered"]);
    const forfeited = changed(UNPLAYABLE, { unplayable: { phase: "record", engine_error: PAIR_ACTOR_FORFEIT, forfeit: { player: "p2", request_seq: 4, cause: "crash", detail: "no candidate features: no_block" } } });
    const different = changed(BATTLE, { difference: { mode: "forced", kind: "refusal", step: 1, seat: "p1", where: "the backend refused the step" } });
    const { format_id: _format, blocks: _blocks, ...plain } = BATTLE;
    const bare = changed(plain, { source: { fork_commit: SOURCE.fork_commit, pool_hash: SOURCE.pool_hash, format_id: SOURCE.format_id, max_turns: 100, actor_mix: { mixes: ["pair"], pair: IDENTITY } } });
    const offered = changed(UNPLAYABLE, { unplayable: { phase: "record", engine_error: QUEUED_SWITCH_OFFERED } });
    campaign({ "shards/shard-0.jsonl": lines(BATTLE, forfeited, offered, different), "shards/shard-1.jsonl": lines(bare), "shards/shard-3.jsonl": lines(changed(BATTLE, { source: changed(SOURCE, { actor_mix: changed(SOURCE.actor_mix as Rec, { draws: "pair-campaign" }) }) })), "shards/shard-2.jsonl": "", "pair-tests.json": JSON.stringify({ format: "pair-tests/1", policy_id: IDENTITY.policy_id }) });
    expect(await code()).toBe("none");
  });
});

describe("following a campaign that is ended every hour and goes on after a pause of 300 seconds", () => {
  const list = (): string => join(at, "files.json");
  /** As if the campaign had ended so many seconds ago. */
  const endedAgo = (seconds: number): void => utimesSync(list(), Date.now() / 1000 - seconds, Date.now() / 1000 - seconds);
  const stored = async (): Promise<number> => (await store.list(evaluationsPrefix(RUN_KEY))).length;
  let said: string[];
  beforeEach(async () => {
    vi.useFakeTimers({ toFake: ["Date", "setTimeout", "clearTimeout"] });
    said = [];
    campaign({}, { state: "stopped" });
    await takeClaim(store, await openRun(dir));
  });
  afterEach(() => void vi.useRealTimers());

  /** Look once for each function, called after the look; then end. */
  async function follow(rounds: readonly (() => unknown)[], use: InMemoryObjectStore = store): Promise<void> {
    let round = 0;
    const sleep = async (): Promise<void> => {
      await rounds[round]?.();
      round += 1;
      if (round === rounds.length) throw new Error("enough");
    };
    const unwanted = (): never => {
      throw new Error("not used here");
    };
    await runArchiveCli(["push-evaluations", "--run-dir", dir, "--bucket", BUCKET, "--follow"], {
      env: ENV_TOKEN, openStore: () => use, deleteIsDenied: () => Promise.resolve(true), provenance: unwanted, sheetConfig: unwanted, alive: () => false, sleep, syntheticDataset: unwanted,
      syntheticTeams: () => new Set(TEAMS), out: (line) => said.push(line), err: (line) => said.push(line),
    });
    expect(round).toBe(rounds.length);
  }

  it("cuts an upload off while the pause still lasts, gives the campaign its lock back, and tries again in the next pause", async () => {
    let hangs = true;
    let tried = 0;
    const slow = Object.assign(Object.create(store) as InMemoryObjectStore, {
      list: (prefix: string) => store.list(prefix),
      get: (key: string) => store.get(key),
      putIfAbsent: (key: string, body: Uint8Array): Promise<void> => {
        tried += 1;
        if (!hangs) return store.putIfAbsent(key, body);
        void Promise.resolve().then(() => vi.advanceTimersByTime(120_000)); // the network takes its time
        return new Promise(() => undefined);
      },
    });
    endedAgo(140);
    const free = (): void => {
      const unlock = lockFile(join(at, ".lock"));
      expect(unlock).not.toBeNull();
      unlock?.();
    };
    await follow([
      () => undefined, // seen
      () => (expect(tried).toBe(1), free(), expect(said.join()).toContain("was cut off, so that the campaign can go on")),
      () => (expect(tried).toBe(1), (hangs = false)), // too late in this pause to begin again
      () => (expect(tried).toBe(1), campaign({ "shards/shard-1.jsonl": lines(BATTLE) }, { state: "stopped" }), endedAgo(1)), // an hour later
      () => undefined, // seen
      async () => expect(await stored()).toBe(1),
    ], slow);
    expect(said.at(-2)).toContain("the evaluation results in campaign are in the bucket");
  });

  it("does not begin late in the pause, but does when the pause is over and nobody went on", async () => {
    endedAgo(200);
    await follow([
      () => undefined,
      async () => expect(await stored()).toBe(0),
      async () => (expect(await stored()).toBe(0), vi.advanceTimersByTime(170_000)),
      async () => expect(await stored()).toBe(1),
    ]);
  });

  it("asks the store for nothing once the time is over, and passes everything on before", async () => {
    const calls = (use: ObjectStore): Promise<unknown>[] => {
      const key = evaluationKey(RUN_KEY, "campaign", 0);
      return [use.putIfAbsent(key, Buffer.from("x")), use.get(key), use.head(key), use.list(evaluationsPrefix(RUN_KEY)), use.overwriteCurrent(Buffer.from("x"))];
    };
    const asked: string[] = [];
    const answers = (name: string) => (): Promise<string> => (asked.push(name), Promise.resolve(name));
    const all = ["putIfAbsent", "get", "head", "list", "overwriteCurrent"];
    const counting = Object.fromEntries(all.map((name) => [name, answers(name)])) as unknown as ObjectStore;
    expect(await Promise.all(calls(storeUntil(counting, Date.now() + 1000)))).toEqual(all);
    asked.length = 0;
    for (const { status } of await Promise.allSettled(calls(storeUntil(counting, Date.now())))) expect(status).toBe("rejected");
    expect(asked).toEqual([]);
  });

  it("gives a campaign that will not go on by itself all the time it needs", async () => {
    campaign({}, { state: "passed" });
    endedAgo(200);
    await follow([() => undefined, async () => expect(await stored()).toBe(1)]);
  });
});
