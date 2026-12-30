// A generation put together from shares is the generation one process plays, byte for byte, and a share that failed decides by its rule how the run goes on.
// The native engine is a stand-in (the pinned Showdown); every share is played by a backend of its own.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { type GameEvidence, newStanding, runShadow, type ShadowReport, type Standing } from "@areneon/native-engine-bridge";
import { jcs, type Json, type PlayedEntry, type PolicyClient, type ShareFailure, type ShareManifest, type ShareOrder } from "@areneon/showdown-bridge";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { classes, echo, entitiesOf, traceNamed } from "../../native-engine-bridge/test/shadow-support.ts";
import { type NativeAuditInput, playNativeGeneration, type NativeGenerationAborted, type NativeGenerationInput } from "../src/native-generation.ts";
import type { NativeBackend } from "../src/native-host.ts";
import type { RescoreWorker } from "../src/native-rescore.ts";
import { priorsDir, writePriors } from "../src/native-rescore-priors.ts";
import { type NativeShare, type NativeShareInput, playNativeShare, playShowdownShare, replayShadowGames, shareFailure } from "../src/native-share.ts";
import { type Gathered, gatheredShadow, nextFollowUp, replayMissing, type ShareSource } from "../src/share-gather.ts";
import { issueShare, type ShareIssue, type IssueStore } from "../src/share-issues.ts";
import { nativeShareManifest, playEnvironment } from "../src/share-manifest-writer.ts";
import { client, code_commit, common, digest, even, featured, ledger, pair, root, ROUTED, standIn, TEAM } from "./native-share-support.ts";

type StandIn = Parameters<typeof standIn>[0];
const environment = playEnvironment(JSON.parse(readFileSync(root("fixtures/native-loop/inference-env-in-process.json"), "utf8")));
const SAMPLED: NativeAuditInput = { mode: "sampled", stride: 4, digest };
const FULL: NativeAuditInput = { mode: "full", digest };
let dir: string;
let made = 0;
beforeAll(() => {
  dir = mkdtempSync(join(tmpdir(), "areneon-share-gather-"));
});
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const fresh = (name: string): string => {
  const path = join(dir, `${name}-${made++}`);
  mkdirSync(path);
  return path;
};

/** The fake policy's probabilities: weights 1, 2, 3... over the candidates, in ppm. */
const priorOf = (n: number): number[] => {
  const ppm = Array.from({ length: n }, (_, i) => Math.floor(((i + 1) * 2_000_000) / (n * (n + 1))));
  ppm[0] = (ppm[0] as number) + 1_000_000 - ppm.reduce((a, b) => a + b, 0);
  return ppm;
};
/** A policy worker that keeps what it answered with, and a backend that leaves it where a wave host does. */
function withPriors(base: PolicyClient, backend: NativeBackend, to: string): { worker: PolicyClient; backend: NativeBackend } {
  const kept: { game: number; player: "p1" | "p2"; request_seq: number; prior_ppm: number[] }[] = [];
  const ask = base.ask.bind(base);
  const worker = Object.assign(base, {
    ask: (battle: string, query: Parameters<PolicyClient["ask"]>[1]) => {
      const { player } = query.observation as unknown as { player: "p1" | "p2" };
      const { request_seq } = query.identity;
      kept.push({ game: Number(battle.split("-")[1]), player, request_seq, prior_ppm: priorOf(query.candidates.length) });
      return ask(battle, query);
    },
  });
  return {
    worker,
    backend: {
      ...backend,
      async *play(entries, tools, ctx) {
        yield* backend.play(entries, tools, ctx);
        const mine = new Set(entries.map(({ game }) => game));
        writePriors(to, "host-0", kept.filter(({ game }) => mine.has(game)));
      },
    },
  };
}
/** The batch-1 worker answers as the play did; it keeps the requests it was asked. */
const batch1 = (asked: string[]) => (): RescoreWorker =>
  ({
    start: () => Promise.resolve(),
    close: () => Promise.resolve(),
    ask: () => Promise.reject(new Error("a second forward")),
    evaluate: (_battle: string, query: Parameters<PolicyClient["ask"]>[1]) => {
      asked.push(query.identity.request_hash);
      return client().ask("x", query).then(({ choice }) => ({ identity: query.identity, prior_ppm: priorOf(query.candidates.length), value_ppm: 0, choice }));
    },
  }) as unknown as RescoreWorker;

interface Machines {
  shares: number;
  /** The shares' order of arrival. */
  reverse?: boolean;
  /** How a share's engine misbehaves, and its worker. */
  engine?: (at: { attempt: number; share: number }) => StandIn;
  worker?: () => PolicyClient;
  options?: Partial<NativeGenerationInput["options"]>;
  /** Failures nobody's share told. */
  told?: (attempt: number, order: ShareOrder) => Promise<Partial<ShareFailure>[]>;
  /** Whether a failed share is played once more by a machine without the fault. */
  second_copy?: boolean;
  /** What happens to a finished share before it is handed over. */
  tamper?: (at: { attempt: number; share: number; dir: string; manifest: ShareManifest }) => ShareManifest | undefined;
  /** Share 1 is given out so many times to a machine that vanishes with everything on it. */
  losses?: { times: number; records: IssueStore };
  priors?: boolean;
  /** Games in which the engine offers a wrong list; the records go to `records_in`, or to a directory of the share's machine. */
  wrong_list?: readonly number[];
  records_in?: string;
  seat?: (side: string) => boolean;
}
interface Seen {
  orders: ShareOrder[];
  stored: ShareFailure[];
}

/** Plays every share in this process, each on a backend of its own, as machines would. */
function machines(name: string, standing: () => Standing, m: Machines): ShareSource & Seen {
  const home = fresh(name);
  const orders: ShareOrder[] = [];
  const stored: ShareFailure[] = [];
  const inputOf = (order: ShareOrder, share: number, to: string, change?: StandIn): NativeShareInput => {
    const priors_dir = `${to}-priors`;
    const kept = new Set<string>();
    const wrong_list = m.wrong_list === undefined ? {} : { wrong_list: { games: m.wrong_list, dir: m.records_in ?? `${to}-kept`, kept: (file: string) => void kept.add(file) } };
    const base = common(standIn({ ...change, ...wrong_list }));
    const made = m.priors === true ? withPriors((m.worker ?? client)(), base.backend, priors_dir) : { worker: (m.worker ?? client)(), backend: base.backend };
    return {
      ...base, standing: standing(), backend: made.backend, options: { ...base.options, ...m.options, client: made.worker }, attempt: order.attempt, pair, code_commit, order, share, dir: to,
      audit: { digest, ...(m.seat === undefined ? {} : { seat: m.seat }) }, ...(m.priors === true ? { priors_dir } : {}), ...(m.wrong_list === undefined ? {} : { refused_games: () => [...kept] }),
    };
  };
  const playShare = async (order: ShareOrder, share: number, to: string, change?: StandIn): Promise<{ manifest: ShareManifest; dir: string } | undefined> => {
    const input = inputOf(order, share, to, change);
    try {
      const played = order.play.kind === "native" ? await playNativeShare(input) : await playShowdownShare(input);
      const manifest = await nativeShareManifest({ order, share, dir: to, played, environment });
      const failure = await shareFailure(order, share, { played: "shadow" in played ? (played as NativeShare) : { shadow: { replayed: [], reference_limit: [], differing: [], steps: 0 } } });
      if (failure !== null) stored.push(failure);
      return { manifest, dir: to };
    } catch (error) {
      stored.push((await shareFailure(order, share, { error })) as ShareFailure);
      return undefined;
    }
  };
  return {
    orders, stored, shares: m.shares, pair, code_commit, environment,
    order: (proposed) => (orders.push(proposed), Promise.resolve(structuredClone(proposed))),
    async collect(order) {
      const { attempt } = order;
      const found = new Map<number, { manifest: unknown; dir: string }>();
      const all = Array.from({ length: order.shares }, (_, share) => share);
      for (const share of m.reverse === true ? all.reverse() : all) {
        const to = join(home, `a${attempt}-s${share}`);
        if (m.losses !== undefined && share === 1) {
          for (let lost = 0; lost < m.losses.times; lost++) {
            await issueShare(m.losses.records, order, share, "lost");
            const gone = await playShare(order, share, `${to}-lost-${lost}`);
            rmSync(gone?.dir as string, { recursive: true });
          }
          await issueShare(m.losses.records, order, share, "lost");
        }
        const copy = (await playShare(order, share, to, m.engine?.({ attempt, share }))) ?? (m.second_copy === true ? await playShare(order, share, `${to}-again`) : undefined);
        if (copy === undefined) continue;
        const manifest = m.tamper === undefined ? copy.manifest : m.tamper({ attempt, share, ...copy });
        if (manifest !== undefined) found.set(share, { manifest, dir: copy.dir });
      }
      for (const one of (await m.told?.(attempt, order)) ?? []) stored.push({ ...((await shareFailure(order, 0, { error: null })) as ShareFailure), ...one });
      return found;
    },
    failures: () => Promise.resolve(structuredClone(stored)),
    async replay(order, games) {
      const found = [];
      for (const share of new Set(games.map((game) => game % order.shares))) found.push(...(await replayShadowGames(inputOf(order, share, join(home, `replay-${made++}`)), games.filter((game) => game % order.shares === share))));
      return found;
    },
  };
}

interface Run {
  out: string;
  summary: Awaited<ReturnType<typeof playNativeGeneration>>["summary"];
  standing: Standing;
  source: (ShareSource & Seen) | null;
  asked: string[];
  modes: string[];
}
/** One generation, in shares or (without `m`) in this process on the engine `alone`. */
async function generation(name: string, m: Machines | null, change: Partial<NativeGenerationInput> & { alone?: StandIn; priors?: boolean; wrong_list?: readonly number[] } = {}): Promise<Run> {
  const out = fresh(name);
  const { alone: engineChange, priors = false, wrong_list, ...more } = change;
  const alone = wrong_list === undefined ? engineChange : { ...engineChange, wrong_list: { games: wrong_list, dir: join(out, "refused-games") } };
  let standing = change.standing ?? newStanding(ledger);
  const modes: string[] = [];
  const asked: string[] = [];
  const base = common(standIn(alone));
  const made = m === null && priors ? withPriors(client(), base.backend, priorsDir(out, 1)) : { worker: client(), backend: base.backend };
  const source = m === null ? null : machines(name, () => standing, { ...m, priors, ...(m.records_in === undefined ? {} : { records_in: join(out, m.records_in) }) });
  const run = await playNativeGeneration({
    ...base, backend: made.backend, options: { ...base.options, client: made.worker, ...m?.options }, out, now: () => 1_800_000_000, audit: SAMPLED,
    ...(priors ? { rescore: { worker: batch1(asked) } } : {}), ...more,
    route: (entries, s) => {
      standing = s;
      modes.push(s.mode);
      return even(entries, s);
    },
    ...(source === null ? {} : { shares: source }),
  });
  return { out, summary: run.summary, standing: run.standing, source, asked, modes };
}
const filesOf = (path: string): Map<string, string> =>
  new Map((readdirSync(path, { recursive: true, encoding: "utf8" }) as string[]).filter((name) => name.includes(".")).sort().map((name) => [name, readFileSync(join(path, name), "utf8")]));
/** The summary without times. */
const timeless = ({ tensor_audit: { ms: _audit, ...tensor_audit }, rescore, probe_rows, ...rest }: Run["summary"]): object => ({ ...rest, tensor_audit, rescore: rescore === null ? null : { ...rescore, ms: 0 }, probe_rows: probe_rows.map((seen) => ({ ...seen, ms: 0 })) });
const same = (a: Run, b: Run): void => {
  const [left, right] = [filesOf(a.out), filesOf(b.out)];
  expect([...left.keys()]).toEqual([...right.keys()]);
  for (const [name, text] of right) expect(left.get(name), name).toBe(text);
  expect(timeless(a.summary)).toEqual(timeless(b.summary));
  expect(a.standing).toEqual(b.standing);
  expect(a.asked.toSorted()).toEqual(b.asked.toSorted());
};
const failureOf = (run: Promise<unknown>): Promise<NativeGenerationAborted> => run.then(() => Promise.reject(new Error("the generation committed")), (error: unknown) => error as NativeGenerationAborted);
const causes = (events: readonly { kind: string; cause: string; attempt: number }[]): unknown[] => events.map(({ kind, cause, attempt }) => [kind, cause, attempt]);

describe("a generation put together from shares", () => {
  it("has the bytes, the counts and the checks of one process, for 1, 2 and 3 shares in any order of arrival", async () => {
    // The floor makes the generation audit more than its sample and less than everything.
    const audit = { ...SAMPLED, floor: (eligible: number) => eligible - 1 };
    const whole = await generation("whole", null, { audit, priors: true });
    expect(whole.asked.length).toBeGreaterThan(0);
    expect(whole.summary.audit_floor?.sampled).toBeLessThan(whole.summary.tensor_audit.checked);
    for (const [shares, reverse] of [[1, false], [2, true], [3, false], [3, true]] as const) {
      const split = await generation(`split-${shares}`, { shares, reverse }, { audit, priors: true });
      same(split, whole);
      expect(split.source?.orders.map((order) => [order.shares, order.play])).toEqual([[shares, expect.objectContaining({ audit: { kind: "sampled", stride: 4 }, shadow_games: [0, 2, 4] })]]);
      expect(existsSync(join(split.out, "attempts"))).toBe(false);
    }
  }, 600_000);

  it("compares the play-time rows of the same games with the pinned probe's", async () => {
    const { config: own, features, worker } = featured();
    const options = { config: own, features, client: worker };
    const base = common(standIn()).options;
    const without = { ...base, ...options };
    const sampled = { ...SAMPLED, seat: () => false };
    const whole = await generation("rows-whole", null, { audit: sampled, options: without, alone: { bare: true } });
    expect(whole.summary.probe_rows[0]?.rows).toBeGreaterThan(0);
    // This engine records no tensor of the seats that keep rows, so the shares' audits are made up.
    const audited: Machines["tamper"] = ({ manifest }) => ({ ...manifest, play: { ...manifest.play, audit: { eligible: 1, checked: 1, mismatched: 0 } } as ShareManifest["play"] });
    const split = await generation("rows-split", { shares: 3, options: { config: own, features }, worker: () => featured().worker, engine: () => ({ bare: true }), seat: () => false, tamper: audited }, { audit: sampled, options: without });
    expect(filesOf(split.out)).toEqual(filesOf(whole.out));
    const counts = (run: Run) => run.summary.probe_rows.map((seen) => ({ ...seen, ms: 0 }));
    expect(counts(split)).toEqual(counts(whole));
  }, 600_000);

  it("follows the stored order, whoever wrote it, also with another number of shares and another audit", async () => {
    const whole = await generation("stored-whole", null, { audit: FULL });
    const out = fresh("stored");
    const standing = newStanding(ledger);
    const source = machines("stored", () => standing, { shares: 1 });
    const order = source.order.bind(source);
    source.order = (proposed) => order({ ...proposed, shares: 3, play: { ...proposed.play, audit: { kind: "full" } } as ShareOrder["play"] });
    const run = await playNativeGeneration({ ...common(standIn()), out, now: () => 1_800_000_000, audit: SAMPLED, shares: source });
    expect(filesOf(out)).toEqual(filesOf(whole.out));
    expect(run.summary.tensor_audit).toMatchObject({ mode: "full", checked: whole.summary.tensor_audit.checked });
  }, 600_000);

  it("commits a generation on Showdown from shares, and refuses to be put together without an audit", async () => {
    const standing: Standing = { ...newStanding(ledger), mode: "showdown" };
    const whole = await generation("showdown-whole", null, { standing, audit: FULL });
    const split = await generation("showdown-split", { shares: 2 }, { standing, audit: FULL });
    same(split, whole);
    expect(split.source?.orders[0]?.play).toEqual({ kind: "showdown" });
    await expect(generation("no-audit", { shares: 2 }, { audit: { mode: "off" } })).rejects.toThrow("needs a tensor audit");
  }, 600_000);

  it("keeps a forfeited game's place, and one share's games that were all left out", async () => {
    const failing = (): PolicyClient => {
      const worker = client();
      const ask = worker.ask.bind(worker);
      let asked = 0;
      return Object.assign(worker, { ask: (battle: string, query: Parameters<PolicyClient["ask"]>[1]) => (battle.split("-")[1] === "2" && ++asked === 3 ? Promise.reject(new Error("the worker died")) : ask(battle, query)) });
    };
    const base = common(standIn()).options;
    const whole = await generation("forfeit-whole", null, { options: { ...base, client: failing() }, alone: { skip: [4] } });
    const split = await generation("forfeit-split", { shares: 3, worker: failing, engine: () => ({ skip: [4] }) });
    same(split, whole);
    expect(split.summary.native).toMatchObject({ native_games: 3, shadow_games: 1 });
    // Each share alone is within the cap of the generation; together they are not.
    const over = await failureOf(generation("skips", { shares: 3, engine: () => ({ skip: [2, 4] }) }));
    expect(over.message).toContain("skipped more native games than the attempt's cap allows");
  }, 600_000);
});

describe("a share with a game whose list was wrong", () => {
  it("has Showdown play it, and the generation and its kept record are those of one process, also when the machine had put the record there before", async () => {
    const whole = await generation("wrong-whole", null, { wrong_list: [4], priors: true });
    expect(whole.summary).toMatchObject({ rerouted: [4], native: { native_games: 2 } });
    expect([...filesOf(join(whole.out, "refused-games")).keys()]).toEqual([expect.stringMatching(/^game-4-[0-9a-f]{12}\.json$/)]);
    for (const shares of [1, 3]) {
      const split = await generation(`wrong-${shares}`, { shares, wrong_list: [4], ...(shares === 1 ? { records_in: "refused-games" } : {}) }, { priors: true });
      same(split, whole);
      // The order still asks for the game's shadow: nobody can replay it natively.
      expect((split.source?.orders[0]?.play as { shadow_games: number[] }).shadow_games).toContain(4);
      expect(split.source?.stored).toEqual([]);
    }
  }, 600_000);

  it("stops the generation when the shares together are over the cap, and when one share is alone", async () => {
    const together = await failureOf(generation("wrong-together", { shares: 3, wrong_list: [2, 4] }));
    expect(together.message).toContain("together more than the attempt's cap allows");
    const alone = generation("wrong-alone", { shares: 1, wrong_list: [2, 4] });
    await expect(alone).rejects.toThrow();
  }, 600_000);

  it("is refused when the record is not one of this play of its games", async () => {
    let at = 0;
    const tampering = async (change: (record: Record<string, unknown>) => unknown): Promise<string> => {
      const tamper: NonNullable<Machines["tamper"]> = ({ share, dir: from, manifest }) => {
        const part = manifest.parts.find(({ format }) => format === "refused-game/1");
        if (share !== 1 || part === undefined) return manifest;
        const text = `${jcs(change(JSON.parse(readFileSync(join(from, part.path), "utf8"))) as Json)}\n`;
        writeFileSync(join(from, part.path), text);
        return { ...manifest, parts: manifest.parts.map((one) => (one === part ? { ...one, size: Buffer.byteLength(text), sha256: createHash("sha256").update(text).digest("hex") } : one)) as ShareManifest["parts"] };
      };
      return (await failureOf(generation(`foreign-${at++}`, { shares: 3, wrong_list: [4], tamper }))).message;
    };
    for (const change of [{ run_key: "another" }, { generation: 2 }, { attempt: 2 }, { backend_commit: "0" }, { game: 1 }, { game: 2 }, { cause: "refused_choice" }, { cause: "other_list" }, { extra: 1 }]) {
      expect(await tampering((record) => ({ ...record, ...change })), JSON.stringify(change)).toContain("refused-game-foreign");
    }
    // A game with others' teams is never played in a share.
    expect(await tampering((record) => ({ ...record, data_class: "private" }))).toContain("record-not-synthetic");
  }, 600_000);
});

describe("a share with a game whose feature rows the host cannot build", () => {
  it("has Showdown play it and says so, and the generation is that of one process", async () => {
    const whole = await generation("bare-whole", null, { alone: { unfeatured: [4] }, priors: true });
    expect(whole.summary).toMatchObject({ unfeatured: { games: [4], by_cause: { "a table is missing": 1 } }, native: { native_games: 2 } });
    expect(whole.summary).not.toHaveProperty("rerouted");
    for (const shares of [1, 3]) {
      const split = await generation(`bare-${shares}`, { shares, engine: () => ({ unfeatured: [4] }) }, { priors: true });
      same(split, whole);
      expect(split.summary.unfeatured).toEqual(whole.summary.unfeatured);
      expect(split.source?.stored).toEqual([]);
    }
  }, 600_000);

  it("counts together with the games with a wrong list and the skipped ones", async () => {
    for (const [name, wrong_list, change] of [["list", [2], { unfeatured: [4] }], ["skip", undefined, { unfeatured: [4], skip: [2] }], ["two", undefined, { unfeatured: [2, 4] }]] as const) {
      const over = await failureOf(generation(`bare-${name}`, { shares: 3, engine: () => change, ...(wrong_list === undefined ? {} : { wrong_list }) }));
      expect(over.message, name).toContain("together more than the attempt's cap allows");
    }
  }, 600_000);

  it("is refused when the list names a game that is not a native one of the share, or says anything else", async () => {
    let at = 0;
    for (const text of ['{"game":1,"why":"x"}', '{"game":2,"why":"x"}', '{"game":4}', '{"game":"4","why":"x"}', '{"game":4,"why":"x","more":1}', '{"game":4,"why":"x"}\n{"game":4,"why":"x"}']) {
      const tamper: NonNullable<Machines["tamper"]> = ({ dir: from, manifest }) => {
        const part = manifest.parts.find(({ format }) => format === "unfeatured-games/1");
        if (part === undefined) return manifest;
        const bytes = `${text}\n`;
        writeFileSync(join(from, part.path), bytes);
        return { ...manifest, parts: manifest.parts.map((one) => (one === part ? { ...one, size: Buffer.byteLength(bytes), sha256: createHash("sha256").update(bytes).digest("hex") } : one)) as ShareManifest["parts"] };
      };
      expect((await failureOf(generation(`bare-foreign-${at++}`, { shares: 3, engine: () => ({ unfeatured: [4] }), tamper }))).message, text).toContain("unfeatured-game-foreign");
    }
  }, 600_000);
});

describe("a share that found a shadow difference", () => {
  it("voids the attempt for all shares, with the same revised ledger for every number of shares", async () => {
    const whole = await generation("differs-whole", null, { alone: { differs: [2] }, max_attempts: 1 }).catch((error: unknown) => error as NativeGenerationAborted);
    const { events, ledger_delta } = (whole as NativeGenerationAborted).summary;
    expect(causes(events)).toEqual([["ledger", "shadow_difference", 1]]);
    for (const shares of [1, 2, 3]) {
      const split = await failureOf(generation(`differs-${shares}`, { shares, engine: () => ({ differs: [2] }) }, { max_attempts: 1 }));
      expect(split.summary.events).toEqual(events);
      expect(split.summary.ledger_delta).toEqual(ledger_delta);
      expect(split.summary.attempts).toEqual((whole as NativeGenerationAborted).summary.attempts);
    }
  }, 600_000);

  it("orders the next attempt under the revised ledger, natively", async () => {
    const run = await generation("differs-once", { shares: 3, engine: ({ attempt }) => (attempt === 1 ? { differs: [4] } : {}) });
    expect(run.summary.committed_attempt).toBe(2);
    const [first, second] = run.source?.orders as [ShareOrder, ShareOrder];
    expect([first.play.kind, second.play.kind]).toEqual(["native", "native"]);
    expect((second.play as { admission_hash: string }).admission_hash).not.toBe((first.play as { admission_hash: string }).admission_hash);
    expect(run.source?.stored.map(({ share, rule }) => [share, rule])).toEqual([[1, "shadow_difference"]]);
  }, 600_000);

  it("keeps the revocation when another share of the attempt failed for another reason, and then acts on that one too", async () => {
    const run = await generation("differs-and-wrong", { shares: 3, engine: ({ attempt, share }) => (attempt > 1 ? {} : share === 1 ? { differs: [4] } : share === 2 ? { wrong: [2] } : {}) }, { audit: FULL });
    expect(causes(run.summary.events)).toEqual([["ledger", "shadow_difference", 1], ["mode", "canary_failure", 2]]);
    expect(run.source?.orders.map(({ attempt, play }) => [attempt, play.kind])).toEqual([[1, "native"], [3, "showdown"]]);
  }, 600_000);

  it("goes on natively when its forced replay reached the reference's limit, with the event of one process", async () => {
    const whole = (await generation("limited-whole", null, { alone: { differs: [4], limited: true }, max_attempts: 1 }).catch((error: unknown) => error)) as NativeGenerationAborted;
    const run = await generation("limited", { shares: 3, engine: ({ attempt }) => (attempt === 1 ? { differs: [4], limited: true } : {}) });
    expect(causes(run.summary.events)).toEqual([["ledger", "reference_limit", 1]]);
    expect(run.summary.events).toEqual(whole.summary.events);
    expect(run.source?.stored.map(({ rule }) => rule)).toEqual(["shadow_difference"]);
    expect(run.source?.orders.map(({ play }) => play.kind)).toEqual(["native", "native"]);
    expect(run.summary.committed_attempt).toBe(2);
  }, 600_000);

  it("goes on with Showdown when its attempt was voided for something else before the shadow's decision", async () => {
    let standing = newStanding(ledger);
    const source = machines("differs-late", () => standing, { shares: 3, engine: ({ attempt }) => (attempt === 1 ? { differs: [4] } : {}) });
    const stored = source.failures;
    let asked = 0;
    // The canary's failure arrives while the shares of attempt 1 are put together.
    source.failures = async (of) => [...(await stored(of)), ...(++asked < 3 ? [] : [{ ...(await shareFailure(source.orders[0] as ShareOrder, 0, { error: null })), rule: "canary_failure" }])];
    const run = await playNativeGeneration({ ...common(standIn()), out: fresh("differs-late"), now: () => 1_800_000_000, audit: SAMPLED, shares: source, route: (entries, s) => even(entries, (standing = s)) });
    expect(source.stored.map(({ rule }) => rule)).toEqual(["shadow_difference"]);
    expect(causes(run.summary.events)).toEqual([["mode", "canary_failure", 1]]);
    expect(source.orders.map(({ play }) => play.kind)).toEqual(["native", "showdown"]);
    expect(run.summary.committed_attempt).toBe(2);
  }, 600_000);

  it("stops when the difference comes without its evidence", async () => {
    const gone = await failureOf(generation("no-evidence", { shares: 3, engine: () => ({ differs: [4] }), tamper: ({ share, manifest }) => (share === 1 ? undefined : manifest) }));
    expect(gone.message).toBe("a shadow difference was reported without its evidence");
    const clean = await failureOf(generation("clean-copy", { shares: 3, told: () => Promise.resolve([{ share: 1, rule: "shadow_difference" }]) }));
    expect(clean.message).toBe("a shadow difference was reported without its evidence");
  }, 600_000);
});

describe("a share that failed", () => {
  it("is final: a crashed host stops the generation, also when a clean second copy is there", async () => {
    const stopped = await failureOf(generation("failed-host", { shares: 3, second_copy: true, engine: ({ share }) => (share === 2 ? { crash: true } : {}) }, { audit: FULL }));
    expect(stopped.message).toContain("the native host failed: the host of one share crashed");
    expect(stopped.summary.events).toEqual([]);
  }, 600_000);

  it("is final: a wrong tensor sends the generation to Showdown, also when a clean second copy is there", async () => {
    const shown = await generation("failed-showdown", null, { standing: { ...newStanding(ledger), mode: "showdown" }, audit: FULL });
    const run = await generation("failed", { shares: 3, second_copy: true, engine: ({ share }) => (share === 2 ? { wrong: [2] } : {}) }, { audit: FULL });
    expect(causes(run.summary.events)).toEqual([["mode", "canary_failure", 1]]);
    expect(run.summary.committed_attempt).toBe(2);
    expect(run.source?.orders.map(({ play }) => play.kind)).toEqual(["native", "showdown"]);
    expect(filesOf(join(run.out, "episodes"))).toEqual(filesOf(join(shown.out, "episodes")));
    expect(run.standing.mode).toBe("showdown");
    expect(run.summary.attempts[0]).toMatchObject({ canary_failed: true });
  }, 600_000);

  it("stops the generation when its rule is none of these, keeping what is known of the attempt", async () => {
    const broken = await failureOf(generation("other", { shares: 2, engine: ({ share }) => (share === 0 ? { skip: [0, 2, 4] } : {}) }));
    expect(broken.message).toBe("a share failed in a way that somebody has to look at first");
    expect(broken.summary.events).toEqual([]);
    const both = await failureOf(generation("other-and-wrong", { shares: 3, engine: ({ share }) => (share === 0 ? { skip: [0, 2, 4] } : share === 2 ? { wrong: [2] } : {}), told: (attempt) => Promise.resolve(attempt === 1 ? [{ share: 0, rule: "other" }] : []) }, { audit: FULL }));
    expect(causes(both.summary.events)).toEqual([["mode", "canary_failure", 1]]);
  }, 600_000);

  it("counts also when it arrives after its attempt was voided: the next attempt does not go on natively", async () => {
    const late = (rule: ShareFailure["rule"]) => {
      let first: ShareFailure | undefined;
      return async (attempt: number, order: ShareOrder): Promise<Partial<ShareFailure>[]> => {
        if (attempt === 1) first = { ...((await shareFailure(order, 2, { error: null })) as ShareFailure), rule };
        return attempt === 2 && order.play.kind === "native" ? [first as ShareFailure] : [];
      };
    };
    const engineOf: NonNullable<Machines["engine"]> = ({ attempt }) => (attempt === 1 ? { differs: [4] } : {});
    const run = await generation("late-canary", { shares: 3, engine: engineOf, told: late("canary_failure") });
    expect(causes(run.summary.events)).toEqual([["ledger", "shadow_difference", 1], ["mode", "canary_failure", 2]]);
    expect(run.summary.committed_attempt).toBe(3);
    expect(run.source?.orders.map(({ play }) => play.kind)).toEqual(["native", "native", "showdown"]);
    // It arrives while the shares of attempt 2 are put together.
    let standing = newStanding(ledger);
    const source = machines("late-during", () => standing, { shares: 3 });
    let asked = 0;
    source.failures = async () => (++asked < 3 ? [] : [{ ...(await shareFailure(source.orders[0] as ShareOrder, 1, { error: null })), rule: "canary_failure" }]);
    const second = await playNativeGeneration({ ...common(standIn()), out: fresh("late-during"), now: () => 1_800_000_000, audit: SAMPLED, shares: source, route: (entries, s) => even(entries, (standing = s)) });
    expect(causes(second.summary.events)).toEqual([["mode", "canary_failure", 1]]);
    expect(second.summary.committed_attempt).toBe(2);
  }, 600_000);

  it("taints what was played natively before when damage rows differ", async () => {
    const before: Standing = { ...newStanding(ledger), history: [{ generation: 0, entities: TEAM }] };
    const run = await generation("rows-failure", { shares: 2, told: (attempt) => Promise.resolve(attempt === 1 ? [{ share: 1, rule: "rows_difference" }] : []) }, { standing: before });
    expect(run.summary.events.map(({ kind, cause, generations }) => [kind, cause, generations])).toEqual([["taint", "shadow_difference", [0]], ["mode", "canary_failure", undefined]]);
  }, 600_000);

  it("ends the generation when it was played on Showdown, or when its record is of another run, attempt or order", async () => {
    const standing: Standing = { ...newStanding(ledger), mode: "showdown" };
    const broken = await failureOf(generation("showdown-fails", { shares: 2, tamper: ({ share, manifest }) => (share === 1 ? undefined : manifest), told: () => Promise.resolve([{ share: 1, rule: "host_failure" }]) }, { standing }));
    expect(broken.message).toBe("a share of an attempt on Showdown failed");
    for (const [change, rule] of [[{ run_key: "another-run" }, "other-run"], [{ attempt: 2 }, "other-attempt"], [{ generation: 2 }, "other-attempt"], [{ order_hash: "0".repeat(64) }, "other-order"], [{ share: 2 }, "other-order"]] as const) {
      const refused = await failureOf(generation("foreign-failure", { shares: 2, told: () => Promise.resolve([{ rule: "host_failure", ...change }]) }));
      expect(refused.message).toContain(`refused (${rule})`);
    }
  }, 600_000);
});

describe("what the stored failures still ask for", () => {
  const failure = (rule: ShareFailure["rule"], attempt = 1): ShareFailure => ({ schema_version: 1, data_class: "synthetic", run_key: "tiny-run", generation: 5, attempt, share: 0, order_hash: "a".repeat(64), rule });
  const event = (cause: string, attempt = 1) => ({ generation: 5, attempt, kind: cause === "shadow_difference" || cause === "reference_limit" ? "ledger" : "mode", cause }) as never;
  const native = (): Standing => newStanding(ledger);
  it("is read from the event log, so whoever takes the run over comes to the same answer", () => {
    const ask = (standing: Standing, ...failures: ShareFailure[]) => nextFollowUp(standing, 5, 2, failures);
    expect(ask(native())).toBeNull();
    for (const [rule, wanted, answer] of [["tensor_difference", "canary", "canary_failure"], ["canary_failure", "canary", "canary_failure"], ["rows_difference", "rows", "canary_failure"], ["host_failure", "host", "host_failure"]] as const) {
      expect(ask(native(), failure(rule))).toBe(wanted);
      expect(ask({ ...native(), mode: "showdown", events: [event(answer)] }, failure(rule))).toBeNull();
    }
    const doubtful: Standing = { ...native(), mode: "showdown", events: [event("canary_failure")], history: [{ generation: 4, entities: TEAM }] };
    expect(ask(doubtful, failure("rows_difference"))).toBe("rows");
    expect(ask({ ...doubtful, tainted: [4] }, failure("rows_difference"))).toBeNull();
    // A halt outweighs a stop, so that it is in the log before the run stops.
    expect(ask(native(), failure("other"), failure("tensor_difference"))).toBe("canary");
    expect(ask(native(), failure("other"))).toBe("stop");
    // A shadow difference is decided from the evidence of its own attempt; one that nothing answered is a second copy's.
    expect(ask(native(), failure("shadow_difference", 2))).toBeNull();
    expect(ask(native(), failure("shadow_difference", 1))).toBe("stop");
    // Whatever voided its attempt answers it; an event that voids nothing, or one of another attempt, does not.
    for (const cause of ["shadow_difference", "reference_limit", "canary_failure", "host_failure"]) {
      expect(ask({ ...native(), events: [event(cause)] }, failure("shadow_difference", 1)), cause).toBeNull();
      expect(ask({ ...native(), events: [event(cause, 2)] }, failure("shadow_difference", 1)), cause).toBe("stop");
    }
    expect(ask({ ...native(), events: [event("owner_decision")] }, failure("shadow_difference", 1))).toBe("stop");
  });
});

describe("a share that was lost", () => {
  const store = (): IssueStore & { records: ShareIssue[] } => {
    const records: ShareIssue[] = [];
    return {
      records,
      read: ({ attempt, share }) => Promise.resolve(records.filter((one) => one.attempt === attempt && one.share === share)),
      add: (issue) => {
        if (records.some((one) => one.attempt === issue.attempt && one.share === issue.share && one.n === issue.n)) return Promise.resolve(false);
        records.push(issue);
        return Promise.resolve(true);
      },
    };
  };
  it("four times is still played natively, with the bytes of the undisturbed run; the fifth loss stops it", async () => {
    const whole = await generation("undisturbed", null);
    const records = store();
    const run = await generation("lost", { shares: 3, losses: { times: 4, records } });
    same(run, whole);
    expect(run.source?.stored).toEqual([]);
    expect(records.records.map(({ n, reason }) => [n, reason])).toEqual([[0, "first"], [1, "lost"], [2, "lost"], [3, "lost"], [4, "lost"]]);
    const stopped = await failureOf(generation("lost-too-often", { shares: 3, losses: { times: 5, records: store() } }));
    expect(stopped.message).toBe("a share was lost 5 times in one attempt");
  }, 600_000);

  it("is counted over a change of the machine that gives it out, apart from a late one, and per share and attempt", async () => {
    const records = store();
    const order = { generation: 1, attempt: 1 };
    for (const reason of ["lost", "lost", "late", "lost", "late", "lost", "lost"] as const) await issueShare(records, order, 0, reason);
    await issueShare(records, order, 1, "lost");
    await issueShare(records, { generation: 1, attempt: 2 }, 0, "lost");
    await expect(issueShare(records, order, 0, "lost")).rejects.toThrow("lost 5 times");
    // Whoever comes next finds the count.
    await expect(issueShare(records, order, 0, "late")).rejects.toThrow("lost 5 times");
    const taken: IssueStore = { read: () => Promise.resolve([]), add: () => Promise.resolve(false) };
    await expect(issueShare(taken, order, 0, "lost")).rejects.toThrow("by another machine at the same moment");
  });
});

describe("the generation's one shadow sample", () => {
  const ids = Array.from({ length: 70 }, (_, game) => `game-${game}`);
  const games = ids.map((id) => ({ id, entities: entitiesOf(traceNamed(id)) }));
  const backend = { id: ({ game }: { game: number }) => `game-${game}` };
  const all = ids.map((_, game) => ({ game }));
  const evidence = (id: string, differs = false): GameEvidence => ({ game: id, limited: false, steps: 1, keys: [createHash("sha256").update(id).digest("hex")], entities: [], differences: differs ? [{ position: 0, reason: "value", field: "draws:-", entities: [] }] : [], difference: differs ? { kind: "draws", step: 0, seat: null, where: "x" } : null, forced: differs ? "equal" : null });
  const input = () => ({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games, ledger, classes, replay: () => Promise.reject(new Error("no")), recorded: () => [], backend_commit: "c".repeat(40) });
  const gathered = (found: GameEvidence[]): Gathered =>
    ({ order: {} as ShareOrder, entries: all.map(({ game }) => ({ game, row: {}, episodes: [], stored: [{ hash: `h${game}`, behaviour_policy_id: ROUTED }] })) as unknown as PlayedEntry[], native: { evidence: new Map(found.map((one) => [one.game, one])) } }) as unknown as Gathered;
  const drawn = async (): Promise<string[]> => ((await runShadow({ ...input(), replay: (id) => Promise.resolve(traceNamed(id)), recorded: (id) => echo(traceNamed(id)) })) as ShadowReport).sample;

  it("is the one drawn after play: a game nobody replayed is replayed, and one replayed beyond it counts only when it differs", async () => {
    const sample = await drawn();
    expect(sample).toHaveLength(64);
    const beyond = ids.filter((id) => !sample.includes(id)) as [string, string, ...string[]];
    const [missing, ...had] = sample as [string, ...string[]];
    const asked: number[][] = [];
    const source = (episodes: string[]) => ({ replay: (_order: ShareOrder, wanted: readonly number[]) => (asked.push([...wanted]), Promise.resolve(wanted.map((game) => ({ evidence: evidence(`game-${game}`), episodes })))) }) as unknown as ShareSource;
    const start = [...had.map((id) => evidence(id)), evidence(beyond[0]), evidence(beyond[1], true)];
    const game = Number(missing.slice(5));
    const put = gathered(start);
    const replay = (into: Gathered, from: ShareSource) => replayMissing(into, games, newStanding(ledger), from, all as never, backend);
    expect(() => gatheredShadow(input(), put)).toThrow("a game of the shadow's sample was not replayed");
    await replay(put, source([`h${game}`]));
    const report = gatheredShadow(input(), put);
    expect(asked).toEqual([[game]]);
    expect(report?.sample.toSorted()).toEqual([...sample, beyond[1]].toSorted());
    expect(report?.differences.map(({ battle_id }) => battle_id)).toEqual([beyond[1]]);
    await replay(put, source(["never asked again"]));
    expect(asked).toHaveLength(1);
    await expect(replay(gathered(start), source(["another"]))).rejects.toThrow("gave other Episodes");
    const showdown = { ...gathered([]), native: null };
    await replay(showdown, source([]));
    expect(gatheredShadow(input(), showdown)).toBeNull();
  });

  it("can have a game replayed by a machine that plays its share again, which leaves no file", async () => {
    const standing = newStanding(ledger);
    const source = machines("replayed", () => standing, { shares: 3 });
    const run = await generation("replay-order", { shares: 3 });
    const order = run.source?.orders[0] as ShareOrder;
    const [replay, ...more] = await source.replay(order, [2]);
    expect(more).toEqual([]);
    const row = (JSON.parse(readFileSync(join(run.out, "generation.json"), "utf8")) as { games: { game: number }[] }).games[2];
    expect(row?.game).toBe(2);
    expect(replay?.evidence).toMatchObject({ game: "game-2", difference: null });
    for (const hash of replay?.episodes as string[]) expect(existsSync(join(run.out, "episodes", `${hash}.json`))).toBe(true);
  }, 600_000);
});

describe("a finished share is refused, and the generation stops,", () => {
  /** Changes a file of the share and lists it anew: a machine that is wrong, not a file that was damaged on the way. */
  const rewrite = (path: string, edit: (text: string) => string) => ({ dir: at, manifest }: { dir: string; manifest: ShareManifest }): ShareManifest => {
    const text = edit(readFileSync(join(at, path), "utf8"));
    writeFileSync(join(at, path), text);
    return { ...manifest, parts: manifest.parts.map((part) => (part.path === path ? { ...part, size: Buffer.byteLength(text), sha256: createHash("sha256").update(text).digest("hex") } : part)) as ShareManifest["parts"] };
  };
  type Row = { row: Record<string, unknown>; stored: unknown[] };
  const line = (edit: (value: Row) => void) => (text: string): string => text.split("\n").map((one, at) => {
    if (one === "" || at !== 0) return one;
    const value = JSON.parse(one) as Row;
    edit(value);
    return jcs(value as unknown as Json);
  }).join("\n");
  type Tamper = NonNullable<Machines["tamper"]>;
  const cases: [string, string, Tamper][] = [
    ["when it is neither there nor failed", "a share is neither finished nor failed", () => undefined],
    ["when a file is not as listed", "refused (file-differs)", ({ dir: at, manifest }) => (writeFileSync(join(at, "game-rows.jsonl"), "{}\n"), manifest)],
    ["when its rows have other seeds", "a share's rows are not the games its manifest lists", rewrite("game-rows.jsonl", line((entry) => Object.assign(entry.row, { seed: "x" })))],
    ["when its rows name other Episodes", "a share's Episodes are not those its rows name", rewrite("game-rows.jsonl", line((entry) => entry.stored.splice(0, 1)))],
    ["when a game was played by another engine", "played by another engine than its routing gives", rewrite("game-rows.jsonl", line((entry) => Object.assign(entry.row, { engine: "showdown" })))],
    ["when an Episode is not the one its name says", "an Episode is not the one its name says", (at) => rewrite(at.manifest.parts.find(({ format }) => format === "episode/1")?.path as string, (text) => text.replace('"schema_version":', '"schema_version" :'))(at)],
    ["when the writers' seats are of other Episodes", "a native game's written seats are not its Episodes", rewrite("written-seats.jsonl", () => "")],
    ["when its evidence says something else than its manifest", "a share's shadow evidence is not what its manifest says", rewrite("shadow-evidence.jsonl", (text) => `${text.split("\n")[0] as string}\n`)],
  ];
  it.each(cases)("%s", async (_name, message, change) => {
    const stopped = await failureOf(generation("tampered", { shares: 3, tamper: (at) => (at.share === 0 ? change(at) : at.manifest) }));
    expect(stopped.message).toContain(message);
    expect(stopped.summary.events).toEqual([]);
    expect(existsSync(join(dir, "attempts"))).toBe(false);
  }, 300_000);

  it("except for a tensor that differs, which ends native play however it was told", async () => {
    const run = await generation("told-by-manifest", { shares: 3, tamper: ({ attempt, share, manifest }) => (attempt === 1 && share === 0 && manifest.play.kind === "native" ? { ...manifest, play: { ...manifest.play, audit: { ...manifest.play.audit, mismatched: 1 } } } : manifest) });
    expect(causes(run.summary.events)).toEqual([["mode", "canary_failure", 1]]);
    // Beside a shadow difference too: no stored failure would ask for the halt later.
    const both = await generation("told-beside-shadow", { shares: 3, engine: ({ attempt }) => (attempt === 1 ? { differs: [4] } : {}), tamper: ({ attempt, share, manifest }) => (attempt === 1 && share === 0 && manifest.play.kind === "native" ? { ...manifest, play: { ...manifest.play, audit: { ...manifest.play.audit, mismatched: 1 } } } : manifest) });
    expect(causes(both.summary.events)).toEqual([["mode", "canary_failure", 1]]);
    expect(both.source?.orders.map(({ play }) => play.kind)).toEqual(["native", "showdown"]);
  }, 300_000);

  it("when two shares hold one file", async () => {
    const text = '{"format":"training-spool/2"}\n';
    const part = { kind: "games", format: "training-spool/2", path: "spool/zz.jsonl", size: text.length, sha256: createHash("sha256").update(text).digest("hex") } as const;
    const twice: Tamper = ({ dir: at, manifest }) => {
      mkdirSync(join(at, "spool"), { recursive: true });
      writeFileSync(join(at, part.path), text);
      return { ...manifest, parts: [...manifest.parts, part].sort((a, b) => (a.path < b.path ? -1 : 1)) as ShareManifest["parts"] };
    };
    const stopped = await failureOf(generation("twice", { shares: 3, tamper: twice }));
    expect(stopped.message).toContain("two shares hold the same file");
  }, 300_000);
});
