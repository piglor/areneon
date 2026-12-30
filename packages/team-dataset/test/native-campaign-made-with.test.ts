// What a new battle ledger was made with: one hash over the reviewed list of comparing sources, and the engine builds that played its
// parts. The step that makes a ledger and the check of a new one refuse another source or build; an old ledger is read as before.
import { appendFileSync, cpSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { admissionLines, readAdmissionLines, readBackendAdmission, routingForm, routingFormLines } from "@areneon/differential";
import { loadEngine, showdownBattleBackend } from "@areneon/showdown-bridge";
import { beforeAll, describe, expect, it } from "vitest";
import { AUDIT_FILES, type CampaignBattle } from "../src/native-campaign.ts";
import { readShard, runCampaign } from "../src/native-campaign-cli.ts";
import { runLedgerAsset } from "../src/native-campaign-ledger-asset-cli.ts";
import { buildHash, checkMadeWith, LEDGER_SOURCES_FILE, ledgerSourceFiles, ledgerSourcesHash, reviewedBuilds } from "../src/native-campaign-made-with.ts";
import { commitFork } from "./support/fork-repo.ts";
import { localImports } from "./support/local-imports.ts";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const tmp = (): string => mkdtempSync(join(tmpdir(), "made-with-"));
const [OWN, OTHER] = ["a".repeat(64), "b".repeat(64)];

const ACTORS = "chooses actions or games: both engines get the same recorded choices, seeds and teams, whoever chose them";
const OWN_MODEL = "used by a run's check with its own model, which makes no ledger";
/** Files a listed file loads that cannot change what a ledger says, each with its reason. Anything else a listed file loads is on the list. */
const NOT_ON_THE_LIST: Record<string, string> = {
  "packages/schema/contracts/v1/backend-admission.schema.json": "the shape of the ledger itself: every reader checks a ledger against its own copy",
  "packages/showdown-bridge/src/active-regulation.ts": "names the format: every line names it too, and the listed files are those of that format",
  "packages/showdown-bridge/src/engine-data.ts": "the path of the engine data the network's worker reads, so it only bears on the choices",
  "packages/showdown-bridge/src/ninjask-pin.ts": "the engine's commit: every line names it",
  "packages/showdown-bridge/src/profile.ts": "measures time",
  "packages/native-engine-bridge/src/standing.ts": "gives the native share the step prints; the ledger does not hold it",
  "packages/team-dataset/src/native-build-record.ts": "refuses a build before it plays; the build itself is hashed",
  "packages/showdown-bridge/src/belief-features.ts": ACTORS,
  "packages/showdown-bridge/src/league-seed.ts": ACTORS,
  "packages/showdown-bridge/src/policy-actor.ts": ACTORS,
  "packages/showdown-bridge/src/random-legal.ts": ACTORS,
  "packages/showdown-bridge/src/team-sheet-binding.ts": ACTORS,
  "packages/team-dataset/src/belief-features.ts": ACTORS,
  "packages/team-dataset/src/frozen-pair.ts": ACTORS,
  "packages/team-dataset/src/native-engine-arm-cli.ts": ACTORS,
  "packages/team-dataset/src/reducer-sweep.ts": ACTORS,
  "packages/showdown-bridge/src/golden.ts": ACTORS,
  "packages/showdown-bridge/src/random-corpus.ts": ACTORS,
  "packages/showdown-bridge/src/scripted-corpus.ts": ACTORS,
  "packages/showdown-bridge/src/search-fidelity-corpus.ts": ACTORS,
  "packages/differential/src/native-check-result.ts": OWN_MODEL,
  "packages/team-dataset/src/native-check-two.ts": OWN_MODEL,
  "packages/team-dataset/src/pair-campaign-files.ts": "checks the saved files' hashes and that the campaign passed; what the lines say is counted from the lines",
};

/** What the listed files load that is neither listed nor named above, as "file <- the listed file". */
function unlisted(listed: readonly string[]): string[] {
  const known = new Set([...listed, ...Object.keys(NOT_ON_THE_LIST)]);
  return listed.filter((f) => f.endsWith(".ts")).flatMap((f) => localImports(ROOT, f).filter((to) => !known.has(to)).map((to) => `${to} <- ${f}`));
}

describe("the hash over the comparing sources", () => {
  it("is over every file a listed file loads, but for those named with a reason", () => {
    const listed = ledgerSourceFiles(ROOT);
    expect(unlisted(listed)).toEqual([]);
    const loaded = new Set(listed.filter((f) => f.endsWith(".ts")).flatMap((f) => localImports(ROOT, f)));
    expect(Object.keys(NOT_ON_THE_LIST).filter((f) => !loaded.has(f) || listed.includes(f)), "a reason nothing needs any more").toEqual([]);
  });
  it("notices a file taken off the list, imported directly or through a package's index", () => {
    const without = (file: string): string[] => unlisted(ledgerSourceFiles(ROOT).filter((f) => f !== file));
    expect(without("packages/showdown-bridge/src/canonical-json.ts")).toContain("packages/showdown-bridge/src/canonical-json.ts <- packages/showdown-bridge/src/request-identity.ts");
    expect(without("packages/showdown-bridge/src/battle-replay.ts")).toEqual(["packages/showdown-bridge/src/battle-replay.ts <- packages/team-dataset/src/differential-battle.ts"]);
    expect(without("packages/schema/contracts/v1/battle-trace.schema.json")).toContain("packages/schema/contracts/v1/battle-trace.schema.json <- packages/differential/src/battle-trace.ts");
  });
  it("lists files that exist, sorted and once, and the list itself", () => {
    const files = ledgerSourceFiles(ROOT);
    expect(files).toEqual([...new Set(files)].sort());
    expect(files).toContain(LEDGER_SOURCES_FILE);
    expect(files.join()).not.toContain("{format}");
    for (const file of ["packages/differential/src/battle-compare.ts", "packages/native-engine-bridge/python/battle_server.py", "packages/team-dataset/src/native-campaign.ts"]) expect(files).toContain(file);
  });
  it("changes with one byte of any of them, and with nothing else", () => {
    const copy = tmp();
    const files = ledgerSourceFiles(ROOT);
    for (const file of files) {
      mkdirSync(dirname(join(copy, file)), { recursive: true });
      cpSync(join(ROOT, file), join(copy, file));
    }
    const whole = ledgerSourcesHash(copy);
    expect(whole).toBe(ledgerSourcesHash(ROOT));
    writeFileSync(join(copy, "beside.ts"), "not listed");
    expect(ledgerSourcesHash(copy)).toBe(whole);
    for (const file of files) {
      appendFileSync(join(copy, file), "\n");
      expect(ledgerSourcesHash(copy), file).not.toBe(whole);
      cpSync(join(ROOT, file), join(copy, file));
    }
  });
});

describe("the hash of an engine build", () => {
  const build = (): { module: string; data: string } => {
    const dir = tmp();
    const [module, data] = [join(dir, "python"), join(dir, "data")];
    mkdirSync(join(module, "__pycache__"), { recursive: true });
    mkdirSync(join(data, "format"), { recursive: true });
    writeFileSync(join(module, "ninjask.so"), "the module");
    writeFileSync(join(data, "format", "x.json"), "{}");
    return { module, data };
  };
  it("is the same wherever the build lies and whatever a start left behind, and another after one byte", () => {
    const [a, b] = [build(), build()];
    expect(buildHash(a)).toBe(buildHash(b));
    writeFileSync(join(b.module, "__pycache__", "x.pyc"), "left behind");
    expect(buildHash(b)).toBe(buildHash(a));
    appendFileSync(join(b.module, "ninjask.so"), "!");
    expect(buildHash(b)).not.toBe(buildHash(a));
    const c = build();
    appendFileSync(join(c.data, "format", "x.json"), " ");
    expect(buildHash(c)).not.toBe(buildHash(a));
    expect(() => buildHash({ module: join(tmp(), "none"), data: a.data })).toThrow("not installed");
  });
});

describe("the check of what a ledger was made with", () => {
  const made = { sources_sha256: OWN, builds: [OWN, OTHER] as [string, ...string[]] };
  it("says which of the two differs", () => {
    expect(() => checkMadeWith(made, { sources_sha256: OWN, builds: [OTHER, OWN] })).not.toThrow();
    expect(() => checkMadeWith(made, { sources_sha256: OTHER, builds: [OWN, OTHER] })).toThrow("comparing code");
    expect(() => checkMadeWith(made, { sources_sha256: OWN, builds: [OWN] })).toThrow("engine build");
    expect(() => checkMadeWith(undefined, { sources_sha256: OWN, builds: [OWN] })).toThrow("does not name");
  });
  it("reads the reviewed builds of one engine commit", () => {
    const root = tmp();
    mkdirSync(join(root, "config/differential"), { recursive: true });
    const write = (builds: unknown) => writeFileSync(join(root, "config/differential/native-builds.v1.json"), JSON.stringify({ schema_version: 1, builds }));
    const [fork, elsewhere] = ["1".repeat(40), "2".repeat(40)];
    write([{ fork_commit: fork, build_sha256: OWN }, { fork_commit: elsewhere, build_sha256: OTHER }]);
    expect(reviewedBuilds(root, fork)).toEqual([OWN]);
    for (const wrong of [undefined, [{ fork_commit: fork }], [{ fork_commit: "x", build_sha256: OWN }], [{ fork_commit: fork, build_sha256: OWN, note: 1 }]]) {
      write(wrong);
      expect(() => reviewedBuilds(root, fork)).toThrow("native-builds");
    }
    expect(reviewedBuilds(ROOT, fork)).toEqual([]);
  });
});

describe("the steps of a campaign", () => {
  const engine = loadEngine();
  const stand = () => Object.assign(showdownBattleBackend(engine), { close: () => undefined });
  const seams = (over: Record<string, unknown> = {}) => ({ native: stand as never, regression_limit: 1, build_sha256: OWN, ...over });
  const d = tmp();
  const fork = tmp();
  let base: string[];
  let shard: (out: string, over?: Record<string, unknown>, ...more: string[]) => Promise<unknown>;
  let ledger: (shards: string, over?: Record<string, unknown>, ...more: string[]) => Promise<unknown>;
  const edited = (name: string, edit: (b: CampaignBattle) => void): string => {
    const lines = readShard(join(d, "s.jsonl")) as CampaignBattle[];
    edit(lines[1] as CampaignBattle);
    writeFileSync(join(d, name), lines.map((b) => `${JSON.stringify(b)}\n`).join(""));
    return name;
  };
  beforeAll(async () => {
    for (const file of Object.values(AUDIT_FILES)) {
      mkdirSync(dirname(join(fork, file)), { recursive: true });
      writeFileSync(join(fork, file), `artifact ${file}`);
    }
    base = ["--fork-commit", commitFork(fork), "--max-turns", "15"];
    shard = (out, over, ...more) => runCampaign(["shard", ...base, "--shard", "0/1", "--battles", "2", "--out", join(d, out), ...more], ROOT, undefined, seams(over));
    ledger = (shards, over, ...more) => runCampaign(["ledger", ...base, "--shards", join(d, shards), "--battles", "2", "--out", join(d, "l.jsonl"), "--report", join(d, "r.json"), "--fork-dir", fork, ...more], ROOT, undefined, seams(over));
    await shard("s.jsonl");
  }, 300_000);

  it("a shard's lines name both, and the ledger and its report take them over", async () => {
    for (const b of readShard(join(d, "s.jsonl")) as CampaignBattle[]) {
      expect(b.source.sources_sha256).toBe(ledgerSourcesHash(ROOT));
      expect(b.build_sha256).toBe(OWN);
    }
    const made_with = { sources_sha256: ledgerSourcesHash(ROOT), builds: [OWN] };
    expect(await ledger("s.jsonl")).toMatchObject({ made_with });
    expect(readAdmissionLines(readFileSync(join(d, "l.jsonl"), "utf8"), { showdown_commit: engine.commit }).made_with).toEqual(made_with);
  }, 300_000);
  it("the ledger step refuses a part of other comparing code, or of none it names, and says so", async () => {
    await expect(ledger(edited("other.jsonl", (b) => (b.source.sources_sha256 = OTHER)))).rejects.toThrow("comparing code");
    await expect(ledger(edited("none.jsonl", (b) => delete b.source.sources_sha256))).rejects.toThrow("comparing code");
  }, 300_000);
  it("the ledger step refuses a part of another engine build, unless that build is a reviewed one", async () => {
    const other = edited("build.jsonl", (b) => (b.build_sha256 = OTHER));
    await expect(ledger(other)).rejects.toThrow("engine build");
    await expect(ledger(edited("nobuild.jsonl", (b) => delete b.build_sha256))).rejects.toThrow("engine build");
    expect(await ledger(other, { reviewed_builds: [OTHER] })).toMatchObject({ made_with: { builds: [OWN, OTHER] } });
    // the step's own build plays the regression battles, so it is a part's build too
    expect(await ledger(other, { reviewed_builds: [OTHER], build_sha256: OTHER.replace("b", "c") }).catch((e: Error) => e.message)).toContain("engine build");
    expect(await ledger("s.jsonl", { reviewed_builds: [OWN], build_sha256: OTHER }, "--regression")).toMatchObject({ made_with: { builds: [OWN, OTHER] } });
  }, 300_000);
  it("a shard does not go on with lines of other comparing code", async () => {
    const other = edited("resume.jsonl", (b) => (b.source.sources_sha256 = OTHER));
    await expect(shard(other)).rejects.toThrow("comparing code");
  }, 300_000);
});

describe("the check of a new ledger", () => {
  const PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa";
  const sample = (name: string) => readBackendAdmission(JSON.parse(readFileSync(new URL(`../../../fixtures/contracts/v1/backend-admission/valid/${name}.json`, import.meta.url), "utf8")), { showdown_commit: PIN });
  const d = tmp();
  const formOf = (made_with: unknown): string => {
    const ledger = readBackendAdmission({ ...sample("battle-step-provisional"), ...(made_with === undefined ? {} : { made_with }) }, { showdown_commit: PIN });
    writeFileSync(join(d, "form.jsonl"), routingFormLines(routingForm(ledger)));
    writeFileSync(join(d, "ledger.jsonl"), admissionLines(ledger));
    return join(d, "form.jsonl");
  };
  const check = (form: string, reviewed_builds: string[] = [OWN]) => runLedgerAsset(["check-new", "--form", form], { showdown_commit: PIN, reviewed_builds });
  it("takes a ledger of this checkout's comparing code and reviewed builds, and refuses each of the others with its reason", async () => {
    const good = { sources_sha256: ledgerSourcesHash(ROOT), builds: [OWN] };
    expect(await check(formOf(good))).toMatchObject({ ok: true, made_with: good });
    await expect(check(formOf({ ...good, sources_sha256: OTHER }))).rejects.toThrow("comparing code");
    await expect(check(formOf({ ...good, builds: [OTHER] }))).rejects.toThrow("engine build");
    await expect(check(formOf(undefined))).rejects.toThrow("does not name");
    // without the seam: the committed list, which has no build of the sample's engine
    await expect(runLedgerAsset(["check-new", "--form", formOf(good)], { showdown_commit: PIN })).rejects.toThrow("engine build");
  });
  it("leaves the other commands as they were: an old ledger still passes them", async () => {
    const form = formOf(undefined);
    expect(await runLedgerAsset(["check", "--ledger", join(d, "ledger.jsonl"), "--form", form], { showdown_commit: PIN })).toMatchObject({ ok: true });
  });
});
