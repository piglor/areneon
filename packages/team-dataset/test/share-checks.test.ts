import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { gamesOfShare, readShareManifest, type ShareManifest, type ShareOrder, shareOrderHash } from "@areneon/showdown-bridge";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { checkOrder, checkShare, type OwnOrder, sameShare, type ShareRule, ShareRefusedError } from "../src/share-checks.ts";

const GAMES = 2000;
const SHARES = 4;
const SHARE = 1;
/** Half the games of every share are played natively: 1,000 of them, so the shadow replays max(5%, 64) = 64. */
const NATIVE = Array.from({ length: GAMES / 2 }, (_, i) => 2 * i + ((i >> 1) % 2));
const SHADOW = NATIVE.slice(0, 64);
const digit = (d: string, n = 64): string => d.repeat(n);

const own = (): OwnOrder => ({
  run_key: "tiny-run",
  run_config_hash: digit("a"),
  generation: 7,
  attempt: 2,
  pair: { of_generation: 6, battle: digit("b"), preview: digit("c") },
  plan_hash: digit("d"),
  games: GAMES,
  code_commit: digit("1", 40),
  play: { kind: "native", backend_commit: digit("2", 40), admission_hash: digit("e"), native_games: NATIVE },
});

type NativeOrder = ShareOrder & { play: Extract<ShareOrder["play"], { kind: "native" }> };
const order = (): NativeOrder => {
  const { play: _play, ...fields } = own();
  return {
    schema_version: 1,
    data_class: "synthetic",
    ...fields,
    shares: SHARES,
    play: { kind: "native", backend_commit: digit("2", 40), admission_hash: digit("e"), audit: { kind: "sampled", stride: 13 }, shadow_games: [...SHADOW] },
  };
};

const environment = (): ShareManifest["environment"] => ({
  processor: { model: "Example CPU", instruction_sets: ["avx2", "fma"] },
  device: { kind: "cuda", gpu_name: "Example GPU", sm_count: 60, compute_capability: "8.9", driver_version: "13.0", cuda_runtime_version: "12.8", cublas_version: "12.8.4", cudnn_version: "91002" },
  torch_version: "2.9.0+cu128",
  torch_compile: false,
  float32_matmul_precision: "highest",
  matmul_allow_tf32: false,
  cudnn_allow_tf32: false,
  graph_config_hash: digit("5"),
  r_inv: { queries: 256, report_sha256: digit("6") },
});

const FILES: Record<string, { kind: "games" | "report"; format: string; text: string }> = {
  "episodes/a.json": { kind: "games", format: "episode/1", text: '{"data_class":"synthetic","team":{"data_class":"synthetic"}}\n' },
  "games.jsonl": { kind: "games", format: "game-rows/1", text: '{"game":1,"outcome":"played"}\n{"game":5,"outcome":"played"}\n' },
  "report.json": { kind: "report", format: "share-report/1", text: '{"wall_ms":12}\n' },
  "spool/a.jsonl": { kind: "games", format: "training-spool/2", text: '{"format":"training-spool/2"}\n{"observation":{"data_class":"synthetic"}}\n' },
};

const sha = (text: string): string => createHash("sha256").update(text).digest("hex");
const listed = (path: string, file: (typeof FILES)[string]): ShareManifest["parts"][number] => ({ kind: file.kind, format: file.format, path, size: Buffer.byteLength(file.text), sha256: sha(file.text) });

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "share-"));
  for (const [path, file] of Object.entries(FILES)) put(path, file.text);
});
afterEach(() => rmSync(dir, { recursive: true, force: true }));
function put(path: string, text: string): void {
  mkdirSync(dirname(join(dir, path)), { recursive: true });
  writeFileSync(join(dir, path), text);
}

type NativeManifest = ShareManifest & { play: Extract<ShareManifest["play"], { kind: "native" }> };
async function manifest(of: ShareOrder = order()): Promise<NativeManifest> {
  const played = gamesOfShare(of, SHARE);
  return {
    schema_version: 1,
    data_class: "synthetic",
    run_key: of.run_key,
    generation: of.generation,
    attempt: of.attempt,
    share: SHARE,
    order_hash: await shareOrderHash(of),
    pair: { ...of.pair },
    games: { played: played.filter((game) => game !== 1997 && game !== 1993), forfeited: [1993], skipped: [1997] },
    parts: Object.entries(FILES).map(([path, file]) => listed(path, file)) as ShareManifest["parts"],
    environment: environment(),
    play: { kind: "native", audit: { eligible: 900, checked: 70, mismatched: 0 }, shadow: { replayed: SHADOW.filter((game) => game % SHARES === SHARE), reference_limit: [], differing: [], steps: 300 } },
  };
}

const check = (value: unknown, change: Partial<Parameters<typeof checkShare>[1]> = {}): Promise<ShareManifest> =>
  checkShare(value, { order: order(), own: own(), share: SHARE, environment: environment(), dir, ...change });

async function refused(rule: ShareRule, run: () => unknown): Promise<void> {
  const error: unknown = await Promise.resolve().then(run).then(() => undefined, (e: unknown) => e);
  expect(error).toBeInstanceOf(ShareRefusedError);
  expect((error as ShareRefusedError).rule).toBe(rule);
  expect((error as Error).message).not.toMatch(/\.json|[0-9a-f]{40}/);
}

describe("an order checked by the machine that follows it", () => {
  it("is accepted when the machine computes the same", () => {
    expect(() => checkOrder(order(), own())).not.toThrow();
    const { play: _play, ...rest } = own();
    expect(() => checkOrder({ ...order(), play: { kind: "showdown" } }, { ...rest, play: { kind: "showdown" } })).not.toThrow();
  });

  const other: [ShareRule, (o: NativeOrder) => void][] = [
    ["other-run", (o) => (o.run_key = "other-run")],
    ["other-run", (o) => (o.run_config_hash = digit("9"))],
    ["other-attempt", (o) => (o.generation = 8)],
    ["other-attempt", (o) => (o.attempt = 1)],
    ["other-checkpoint", (o) => (o.pair.battle = digit("9"))],
    ["other-checkpoint", (o) => (o.pair.preview = digit("9"))],
    ["other-checkpoint", (o) => (o.pair.of_generation = 5)],
    ["other-plan", (o) => (o.plan_hash = digit("9"))],
    ["other-plan", (o) => (o.games = GAMES + 1)],
    ["other-code", (o) => (o.code_commit = digit("9", 40))],
    ["other-backend", (o) => (o.play.backend_commit = digit("9", 40))],
    ["other-backend", (o) => (o.play = { kind: "showdown" } as never)],
    ["other-ledger", (o) => (o.play.admission_hash = digit("9"))],
    ["shadow-game-not-native", (o) => o.play.shadow_games.push(1)],
    ["shadow-sample-too-small", (o) => (o.play.shadow_games = [])],
    ["shadow-sample-too-small", (o) => o.play.shadow_games.pop()],
  ];
  it.each(other)("is refused as %s (%#)", async (rule, change) => {
    const changed = order();
    change(changed);
    await refused(rule, () => checkOrder(changed, own()));
    // The learner's machine refuses it too, before it looks at the share.
    await refused(rule, async () => check(await manifest(), { order: changed }));
  });

  it("holds the sample to 5% of a large plan and to every game of a small one", async () => {
    const plan = (native: number, sample: number): [ShareOrder, OwnOrder] => {
      const games = Array.from({ length: native }, (_, i) => i);
      const mine = { ...own(), games: native };
      return [
        { ...order(), games: native, play: { ...order().play, shadow_games: games.slice(0, sample) } },
        { ...mine, play: { ...mine.play, native_games: games } as OwnOrder["play"] },
      ];
    };
    for (const [native, least] of [[2000, 100], [2001, 101], [10, 10]] as const) {
      expect(() => checkOrder(...plan(native, least))).not.toThrow();
      await refused("shadow-sample-too-small", () => checkOrder(...plan(native, least - 1)));
    }
    const none = { ...own(), play: { ...own().play, native_games: [] } as OwnOrder["play"] };
    expect(() => checkOrder({ ...order(), play: { ...order().play, shadow_games: [] } }, none)).not.toThrow();
  });
});

describe("a share checked against its order", () => {
  it("is accepted and handed back", async () => {
    const good = await manifest();
    expect(await check(good)).toEqual(good);
  });

  const other: [ShareRule, (m: NativeManifest) => void][] = [
    ["other-run", (m) => (m.run_key = "other-run")],
    ["other-attempt", (m) => (m.attempt = 1)],
    ["other-attempt", (m) => (m.generation = 8)],
    ["other-checkpoint", (m) => (m.pair.battle = digit("9"))],
    ["other-order", (m) => (m.order_hash = digit("9"))],
    ["other-share", (m) => (m.share = 2)],
    ["other-processor", (m) => (m.environment.processor.model = "Another CPU")],
    ["other-processor", (m) => m.environment.processor.instruction_sets.push("sse4_2")],
    ["other-environment", (m) => ((m.environment.device as { gpu_name: string }).gpu_name = "Another GPU")],
    ["other-environment", (m) => (m.environment.torch_version = "2.9.1+cu128")],
    ["other-environment", (m) => (m.environment.graph_config_hash = digit("9"))],
    ["game-missing", (m) => m.games.played.pop()],
    ["game-foreign", (m) => (m.games.played[0] = 0)],
    ["shadow-not-as-ordered", (m) => m.play.shadow.replayed.pop()],
    ["shadow-not-as-ordered", (m) => m.play.shadow.replayed.push(m.games.played.at(-1) as number)],
    ["audit-difference", (m) => (m.play.audit.mismatched = 1)],
    ["extra-audit-difference", (m) => (m.play.extra_audit = { checked: 5, mismatched: 1 })],
    ["shadow-difference", (m) => (m.play.shadow.differing = [m.play.shadow.replayed[0] as number])],
    ["unknown-format", (m) => ((m.parts[0] as { format: string }).format = "episode/2")],
  ];
  it.each(other)("is refused as %s (%#)", async (rule, change) => {
    const changed = await manifest();
    change(changed);
    expect(() => readShareManifest(changed)).not.toThrow(); // well formed: the check refuses it, not the reader
    await refused(rule, () => check(changed));
  });

  it("is refused by the reader when a game is repeated or a record calls itself something else", async () => {
    const twice = await manifest();
    twice.games.played[1] = 1;
    await expect(check(twice)).rejects.toThrow("a game is listed twice");
    await expect(check({ ...(await manifest()), data_class: "private-run" })).rejects.toThrow("invalid ShareManifest");
  });

  it("is refused when another engine played it", async () => {
    const showdown = await manifest();
    const { graph_config_hash: _graph, r_inv: _inv, ...cpu } = environment();
    await refused("other-backend", () => check({ ...showdown, environment: cpu, play: { kind: "showdown" } }));
  });

  it("must have audited every decision when the order says full", async () => {
    const full = order();
    full.play.audit = { kind: "full" };
    const short = await manifest(full);
    await refused("audit-incomplete", () => check(short, { order: full }));
    short.play.audit.checked = short.play.audit.eligible;
    expect(await check(short, { order: full })).toEqual(short);
  });

  it("must have audited something of a sampled game that was played natively", async () => {
    const good = await manifest();
    good.play.audit.checked = 0;
    await refused("audit-incomplete", () => check(good));
    // Not when the share played no such game: a sampled game that was skipped has no decision to compare.
    const sampled = new Set(good.games.played.filter((game) => game % 13 === 0 && NATIVE.includes(game)));
    good.games = { played: good.games.played.filter((game) => !sampled.has(game)), forfeited: [], skipped: [...sampled, 1993, 1997].sort((a, b) => a - b) };
    good.play.shadow.replayed = good.play.shadow.replayed.filter((game) => !sampled.has(game));
    expect(await check(good)).toEqual(good);
  });

  it("may leave out a shadow game that was forfeited, and name one Showdown cannot replay", async () => {
    const [first, second, ...rest] = SHADOW.filter((game) => game % SHARES === SHARE) as [number, number, ...number[]];
    const good = await manifest();
    good.games.played = good.games.played.filter((game) => game !== first);
    good.games.forfeited = [first, 1993];
    good.play.shadow.replayed = rest;
    good.play.shadow.reference_limit = [second];
    expect(await check(good)).toEqual(good);
  });

  it("is accepted from Showdown play, which has no audit or shadow", async () => {
    const { graph_config_hash: _graph, r_inv: _inv, ...cpu } = environment();
    const mine: OwnOrder = { ...own(), play: { kind: "showdown" } };
    const ordered: ShareOrder = { ...order(), play: { kind: "showdown" } };
    const good: ShareManifest = { ...(await manifest(ordered)), environment: cpu, play: { kind: "showdown" } };
    expect(await check(good, { order: ordered, own: mine, environment: cpu })).toEqual(good);
    expect(sameShare(good, structuredClone(good))).toBe(true);
  });
});

describe("the files of a share", () => {
  it("are refused when a byte flipped, one is missing, one is extra or one is a link", async () => {
    const good = await manifest();
    const text = (FILES["episodes/a.json"] as { text: string }).text;
    put("episodes/a.json", text.replace("team", "tean"));
    await refused("file-differs", () => check(good));
    put("episodes/a.json", `${text}\n`);
    await refused("file-differs", () => check(good));
    rmSync(join(dir, "episodes/a.json"));
    await refused("file-missing", () => check(good));
    symlinkSync(join(dir, "report.json"), join(dir, "episodes/a.json"));
    await refused("file-extra", () => check(good));
    rmSync(join(dir, "episodes/a.json"));
    put("episodes/a.json", text);
    put("episodes/b.json", text);
    await refused("file-extra", () => check(good));
  });

  it("are refused when a record is not synthetic or not labelled, wherever it stands", async () => {
    const swap = async (path: string, text: string): Promise<ShareManifest> => {
      put(path, text);
      const changed = await manifest();
      changed.parts = changed.parts.map((part) => (part.path === path ? listed(path, { ...(FILES[path] as (typeof FILES)[string]), text }) : part)) as ShareManifest["parts"];
      return changed;
    };
    const other = ["pri", "vate"].join("");
    const cases: [string, string][] = [
      ["episodes/a.json", `{"data_class":"${other}"}\n`],
      ["episodes/a.json", `{"data_class":"synthetic","team":{"data_class":"${other}"}}\n`],
      ["episodes/a.json", '{"team":{"data_class":"synthetic"}}\n'],
      ["episodes/a.json", "not json\n"],
      ["games.jsonl", `{"game":1,"notes":[{"data_class":"${other}"}]}\n`],
      ["spool/a.jsonl", `{"format":"training-spool/2"}\n{"observation":{"data_class":"synthetic"}}\n{"observation":{"data_class":"${other}"}}\n`],
      ["spool/a.jsonl", '{"format":"training-spool/2"}\n{"observation":{}}\n'],
      ["spool/a.jsonl", '{"observation":{}}\n{"observation":{"data_class":"synthetic"}}\n'], // no header: its first example is not let through
      ["spool/a.jsonl", '{"format":"training-spool/2"}\n{"choice":"move 1"}\n'],
    ];
    for (const [path, text] of cases) {
      const changed = await swap(path, text);
      await refused("record-not-synthetic", () => check(changed));
      put(path, (FILES[path] as { text: string }).text);
    }
  });
});

describe("two copies of one share", () => {
  it("agree when a fresh process audits everything and reports the rest apart, though the order says sampled:13", async () => {
    const delivered = await manifest();
    const replayed = await manifest();
    replayed.play.extra_audit = { checked: replayed.play.audit.eligible - replayed.play.audit.checked, mismatched: 0 };
    replayed.environment.r_inv = { queries: 256, report_sha256: digit("7") };
    const report = replayed.parts.find((part) => part.kind === "report") as ShareManifest["parts"][number];
    put("report.json", '{"wall_ms":99999}\n');
    Object.assign(report, listed("report.json", { ...(FILES["report.json"] as (typeof FILES)[string]), text: '{"wall_ms":99999}\n' }));
    expect(await check(replayed)).toEqual(replayed);
    put("report.json", (FILES["report.json"] as { text: string }).text);
    expect(await check(delivered)).toEqual(delivered);
    expect(sameShare(delivered, replayed)).toBe(true);
    // Negative control: the same audit counted as if the order had asked for it makes the two good copies differ.
    replayed.play.audit.checked = replayed.play.audit.eligible;
    delete replayed.play.extra_audit;
    expect(sameShare(delivered, replayed)).toBe(false);
  });

  it("do not agree when a game's bytes, a game list or a verdict differs", async () => {
    const good = await manifest();
    const changes: ((m: NativeManifest) => void)[] = [
      (m) => ((m.parts[0] as { sha256: string }).sha256 = digit("9")),
      (m) => m.parts.pop(),
      (m) => (m.games = { ...m.games, played: m.games.played.slice(1), skipped: [m.games.played[0] as number, ...m.games.skipped] }),
      (m) => (m.play.shadow.steps += 1),
      (m) => (m.environment.processor.model = "Another CPU"),
    ];
    for (const change of changes) {
      const other = structuredClone(good);
      change(other);
      expect(sameShare(good, other)).toBe(false);
    }
  });

  it("read the committed corpus samples as shares of their own", () => {
    const sample = (name: string): ShareManifest => JSON.parse(readFileSync(new URL(`../../../fixtures/contracts/v1/share-manifest/valid/${name}.json`, import.meta.url), "utf8")) as ShareManifest;
    expect(sameShare(sample("native"), sample("native-with-an-extra-audit"))).toBe(true);
    expect(sameShare(sample("native"), sample("showdown-on-a-cpu"))).toBe(false);
  });
});
