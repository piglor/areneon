// One training game played on a battle-step backend (N7 S7f). The pinned engine as the backend is the stand-in: a game it hosts
// through `playBackendGame` must equal the game `runBattle` plays with the same seed, teams and actors, line for line, and its
// spill must be a record the Episode source reads. The real native module is exercised by `native-host.test.ts`.
import { withoutTurnChoice } from "@areneon/showdown-bridge";
import { runShadow } from "../src/index.ts";
import { teamEntities } from "@areneon/differential/battle";
import { classes, ledgerOf } from "./shadow-support.ts";
import type { BattleBackend } from "@areneon/differential/battle";
import { decodeRequest, enumerateCandidates, ForfeitSignal, loadRandomCorpus, pendingFirstActor, RANDOM_MAX_TURNS, UNAVAILABLE_DIR, actorRule, type Actor, GOLDEN_FORMAT, loadEngine, nativeEpisodeSource, type PokemonSet, readTrainingRunConfig, recordBattleTrace, resolveFormat, runBattle, showdownBattleBackend, trainingTeamPool } from "@areneon/showdown-bridge";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { playBackendGame } from "../src/index.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const engine = loadEngine();
const config = readTrainingRunConfig(activeFormatSample(JSON.parse(readFileSync(join(fileURLToPath(new URL("../../../fixtures/contracts", import.meta.url)), "v1/training-run-config/valid/tiny.json"), "utf8"))) as object);
const pool = trainingTeamPool(engine, config.generation.excluded_abilities);
const first: Actor = (request) => actorRule({ choices: request.legal?.choices ?? [], pending: request.legal?.pending ?? [] });
const backend = (): BattleBackend => showdownBattleBackend(engine) as unknown as BattleBackend;
const teams = (i: number, j: number): { p1: PokemonSet[]; p2: PokemonSet[] } => ({ p1: pool.teams[i] as PokemonSet[], p2: pool.teams[j] as PokemonSet[] });

describe("a game played on a battle backend", () => {
  it("equals the runner's game with the same seed, teams and actors", async () => {
    const seed = "sodium,00000000000000000000000000000007";
    const played = await playBackendGame({ engine, backend: backend(), battle_id: "game-0", format_id: GOLDEN_FORMAT, seed, teams: teams(0, 1), actors: { p1: first, p2: first }, plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
    const reference = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed, teams: teams(0, 1), actors: { p1: first, p2: first }, maxTurns: 300 });
    expect(played.record?.channels).toEqual(reference.channels);
    expect(played.record?.winner).toBe(reference.winner);
    expect(played.record?.turns).toBe(reference.turns);
    expect(played.record?.choices).toEqual(reference.choices.map(({ player, request_seq, choice, refused }) => ({ player, request_seq, choice, ...(refused === undefined ? {} : { refused }) })));
    expect(played.record?.team_hashes).toEqual(reference.team_hashes);
    const manifest = resolveFormat(engine, GOLDEN_FORMAT).manifest;
    expect(() => nativeEpisodeSource(played.record as never, { teams: pool.teams, manifest })).not.toThrow();
    expect(played.steps.length).toBeGreaterThan(5);
  }, 120_000);

  it("records steps that align with the replay of its choices: the shadow check finds no difference", async () => {
    const seed = "sodium,00000000000000000000000000000009";
    const played = await playBackendGame({ engine, backend: backend(), battle_id: "game-1", format_id: GOLDEN_FORMAT, seed, teams: teams(2, 3), actors: { p1: first, p2: first }, plan_index: 1, team_indices: { p1: 2, p2: 3 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
    const { trace } = await recordBattleTrace(engine, { battle_id: "game-1", format_id: GOLDEN_FORMAT, seed, teams: teams(2, 3), actors: { p1: first, p2: first }, max_turns: 300 });
    expect(played.steps.length).toBe(trace.steps.length);
    const ledger = ledgerOf([{ count: 30, entities: ["species:x"] }]);
    const report = await runShadow({ generation: 1, attempt: 1, plan_hash: "8".repeat(64), games: [{ id: "game-1", entities: teamEntities(trace as never) }], ledger, classes, replay: async () => trace as never, recorded: () => played.steps, backend_commit: "c".repeat(40) });
    expect(report?.differences).toEqual([]);
    expect(report?.sample).toEqual(["game-1"]);
  }, 120_000);

  it("asks a seat whose own switch still waits only for what the engine accepts", async () => {
    const r = JSON.parse(readFileSync(fileURLToPath(new URL("../../../fixtures/waiting-switch/targeted-17975.json", import.meta.url)), "utf8")) as { format: string; seed: string; teams: { p1: string; p2: string }; choices: { player: "p1" | "p2"; choice: string }[] };
    const offered: (readonly string[])[] = [];
    const scripted = (player: "p1" | "p2"): Actor => {
      const left = r.choices.filter((c) => c.player === player);
      return (request) => {
        if (request.waiting_switches !== undefined) offered.push(request.legal?.choices ?? []);
        return (left.shift() as { choice: string }).choice;
      };
    };
    const unpack = (team: string): PokemonSet[] => engine.sim.Teams.unpack(team) as PokemonSet[];
    const played = await playBackendGame({ engine, backend: backend(), battle_id: "game-5", format_id: r.format, seed: r.seed, teams: { p1: unpack(r.teams.p1), p2: unpack(r.teams.p2) }, actors: { p1: scripted("p1"), p2: scripted("p2") }, plan_index: 5, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
    expect(played.record?.winner).toBe("p2");
    expect(offered).toEqual([["pass, switch 3"]]);
  }, 120_000);

  it("ends a game past the turn cap with a tie, as the runner does", async () => {
    const stall: Actor = (request) => (request.legal?.choices.find((c) => c.startsWith("move")) ?? request.legal?.choices[0]) as string;
    const seed = "sodium,0000000000000000000000000000000b";
    const played = await playBackendGame({ engine, backend: backend(), battle_id: "game-2", format_id: GOLDEN_FORMAT, seed, teams: teams(0, 1), actors: { p1: stall, p2: stall }, plan_index: 2, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 2 });
    const reference = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed, teams: teams(0, 1), actors: { p1: stall, p2: stall }, maxTurns: 2 });
    expect(played.record?.channels).toEqual(reference.channels);
    expect(played.record?.winner).toBe(reference.winner);
    expect(played.record?.choices).toEqual(reference.choices.map(({ player, request_seq, choice, refused }) => ({ player, request_seq, choice, ...(refused === undefined ? {} : { refused }) })));
  }, 120_000);

  it("ends a game whose seat forfeits as a scored loss with its cause, and plays no further", async () => {
    const quits: Actor = (request) => {
      if (request.request_seq === 2) throw new ForfeitSignal("latency_overrun", "too slow");
      return first(request);
    };
    const played = await playBackendGame({ engine, backend: backend(), battle_id: "game-4", format_id: GOLDEN_FORMAT, seed: "sodium,0000000000000000000000000000000d", teams: teams(0, 1), actors: { p1: quits, p2: first }, plan_index: 4, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
    expect(played.record).toBeNull();
    expect(played.forfeit).toMatchObject({ loser: "p1", cause: "latency_overrun", request_seq: 2, detail: "too slow", winner: "p2" });
  }, 120_000);

  it("refuses a candidate list that is not the enumerator's and a refused start", async () => {
    const real = backend();
    const lying: BattleBackend = { ...real, start: (b) => real.start(b).map((r) => (r.ok && r.result.output.requests.p1[0]?.mask !== undefined ? { ...r, result: { ...r.result, output: { ...r.result.output, requests: { ...r.result.output.requests, p1: r.result.output.requests.p1.map((q) => ({ ...q, mask: q.mask?.slice(1) })) } } } } : r)) as never };
    const input = { engine, format_id: GOLDEN_FORMAT, seed: "sodium,0000000000000000000000000000000c", teams: teams(0, 1), actors: { p1: first, p2: first }, plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300, battle_id: "game-3" };
    await expect(playBackendGame({ ...input, backend: lying })).rejects.toThrow(/candidate list/);
    await expect(playBackendGame({ ...input, backend: { ...real, start: () => [{ ok: false, error: new Error("x") }] } as never })).rejects.toThrow(/did not start/);
  }, 120_000);
  it("plays pending-first seats through refusals on both seats, equal to the runner (the unavailable corpus)", async () => {
    let refusals = 0;
    for (const [i, battle] of loadRandomCorpus(UNAVAILABLE_DIR).entries()) {
      const actors = () => ({ p1: pendingFirstActor(battle.actor_seeds.p1), p2: pendingFirstActor(battle.actor_seeds.p2) });
      const played = await playBackendGame({ engine, backend: backend(), battle_id: `u-${i}`, format_id: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: actors(), plan_index: i, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: RANDOM_MAX_TURNS });
      const reference = await runBattle({ engine, formatId: GOLDEN_FORMAT, seed: battle.seed, teams: battle.teams, actors: actors(), maxTurns: RANDOM_MAX_TURNS });
      expect(played.record?.channels).toEqual(reference.channels);
      expect(played.record?.choices).toEqual(reference.choices.map(({ player, request_seq, choice, refused }) => ({ player, request_seq, choice, ...(refused === undefined ? {} : { refused }) })));
      refusals += reference.choices.filter((c) => c.refused !== undefined).length;
    }
    expect(refusals).toBeGreaterThan(0);
  }, 300_000);

  it("releases the game's handle on a forfeit and on a throw", async () => {
    const released: unknown[] = [];
    const spy = (): BattleBackend => ({ ...backend(), release: (h: unknown[]) => { released.push(...h); } }) as never;
    const base = { engine, format_id: GOLDEN_FORMAT, seed: "sodium,0000000000000000000000000000000e", teams: teams(0, 1), plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 };
    const quits: Actor = () => { throw new ForfeitSignal("crash", "x"); };
    await playBackendGame({ ...base, backend: spy(), battle_id: "r-1", actors: { p1: quits, p2: first } });
    expect(released.length).toBe(1);
    const broken: Actor = () => { throw new Error("defect"); };
    await expect(playBackendGame({ ...base, backend: spy(), battle_id: "r-2", actors: { p1: broken, p2: first } })).rejects.toThrow(/defect/);
    expect(released.length).toBe(2);
  }, 120_000);

  it("aborts on an error that is not a revealed Unavailable choice, on either seat's channel", async () => {
    const base = { engine, format_id: GOLDEN_FORMAT, seed: "sodium,0000000000000000000000000000000f", teams: teams(0, 1), actors: { p1: first, p2: first }, plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 };
    const inject = (seat: "p1" | "p2", text: string): BattleBackend => {
      const real = backend();
      let calls = 0;
      return { ...real, step: (b: Parameters<BattleBackend["step"]>[0]) => real.step(b).map((r) => (r.ok && ++calls === 1 ? { ...r, result: { ...r.result, channels: { ...r.result.channels, [seat]: [...r.result.channels[seat], `|error|${text}`] } } } : r)) } as never;
    };
    await expect(playBackendGame({ ...base, backend: inject("p1", "[Invalid choice] nope"), battle_id: "e-1" })).rejects.toThrow(/refused a choice/);
    await expect(playBackendGame({ ...base, backend: inject("p1", "[Unavailable choice] x"), battle_id: "e-2" })).rejects.toThrow(/refused a choice/);
    await expect(playBackendGame({ ...base, backend: inject("p2", "[Unavailable choice] x"), battle_id: "e-3" })).rejects.toThrow(/refused a choice/);
  }, 120_000);

  it("reads a held seat's refusal a round after its answer, when both seats submitted a pending choice", async () => {
    // A stub backend that serves pending candidates (maybeTrapped) on both seats: p1's choice is refused, p2's is held and is refused
    // in the next round, when only p1 has an open request.
    const real = backend();
    const started = real.start([{ battle_id: "stub", format_id: GOLDEN_FORMAT, seed: "sodium,00000000000000000000000000000011", teams: teams(0, 1) as never, draws: [] }])[0];
    if (started?.ok !== true) throw new Error("no start");
    let out = started.result.output;
    for (const seat of ["p1", "p2"] as const) {
      const line = [...out.channels[seat]].reverse().find((l) => l.startsWith("|request|")) as string;
      const choice = enumerateCandidates(withoutTurnChoice(decodeRequest(line.slice(9)))).candidates[0]?.choice as string;
      const settled = real.step([{ handle: started.result.handle, actions: [{ kind: "choice", seat, choice }], draws: [] }])[0];
      if (settled?.ok !== true) throw new Error("no step");
      out = { ...settled.result, channels: { p1: [...out.channels.p1, ...settled.result.channels.p1], p2: [...out.channels.p2, ...settled.result.channels.p2] } };
    }
    const serve = (seat: "p1" | "p2", seq: number) => {
      const line = [...out.channels[seat]].reverse().find((l) => l.startsWith("|request|")) as string;
      const body = JSON.parse(line.slice(9)) as { active: { maybeTrapped?: boolean }[] };
      for (const a of body.active) a.maybeTrapped = true;
      const text = JSON.stringify(body);
      const decoded = decodeRequest(text);
      const mask = enumerateCandidates(withoutTurnChoice(decoded)).candidates.map((c) => ({ choice: c.choice, verdict: c.pending ? ("pending_legal" as const) : ("legal" as const) }));
      expect(mask.some((m) => m.verdict !== "legal")).toBe(true);
      return { line: `|request|${text}`, request: { request_seq: seq, request_hash: decoded.request_hash, mask } };
    };
    const empty = { channels: { p1: [], p2: [] }, requests: { p1: [], p2: [] }, draws: [], ended: false, winner: null, turns: 1 };
    const a1 = serve("p1", 1), a2 = serve("p2", 1), b1 = serve("p1", 2), b2 = serve("p2", 2);
    const refusal = "|error|[Unavailable choice] hidden";
    const script = [
      { ...empty, channels: { p1: [refusal, b1.line], p2: [] }, requests: { p1: [b1.request], p2: [] } },
      empty,
      { ...empty, channels: { p1: [], p2: [refusal, b2.line] }, requests: { p1: [], p2: [b2.request] } },
      { ...empty, ended: true, winner: "p1" as const },
    ];
    let call = 0;
    const stub = {
      id: "stub",
      backend_format: 1,
      backend_commit: "0".repeat(40),
      start: () => [{ ok: true as const, result: { handle: "h", output: { ...empty, channels: { p1: [a1.line], p2: [a2.line] }, requests: { p1: [a1.request], p2: [a2.request] } } } }],
      step: () => [{ ok: true as const, result: script[call++] as never }],
      release: () => undefined,
    } as unknown as BattleBackend;
    const pendingFirst: Actor = (request) => (request.legal?.pending[0] ?? request.legal?.choices[0]) as string;
    const played = await playBackendGame({ engine, backend: stub, battle_id: "stub", format_id: GOLDEN_FORMAT, seed: "sodium,00000000000000000000000000000011", teams: teams(0, 1), actors: { p1: pendingFirst, p2: pendingFirst }, plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 });
    const refused = played.record?.choices.filter((c) => c.refused !== undefined).map((c) => [c.player, c.request_seq]);
    expect(refused).toEqual([["p1", 1], ["p2", 1]]);
    expect(played.record?.winner).toBe("p1");
  }, 120_000);
});

describe("the engine's wire faults a game refuses", () => {
  const base = { engine, format_id: GOLDEN_FORMAT, seed: "sodium,00000000000000000000000000000021", teams: teams(0, 1), actors: { p1: first, p2: first }, plan_index: 0, team_indices: { p1: 0, p2: 1 }, attempt: 1, ledger_hash: "a".repeat(64), max_turns: 300 };
  type Out = Extract<ReturnType<BattleBackend["start"]>[number], { ok: true }>["result"]["output"];
  const withStart = (change: (output: Out) => Out): BattleBackend => {
    const real = backend();
    return { ...real, start: (b: Parameters<BattleBackend["start"]>[0]) => real.start(b).map((r) => (r.ok ? { ...r, result: { ...r.result, output: change(r.result.output) } } : r)) } as never;
  };
  const noSteps = { ...backend(), step: () => [{ ok: false as const, error: new Error("x") }] } as never as BattleBackend;

  it("refuses an open request with no request line, and one whose hash is not the channel's", async () => {
    const stripped = withStart((o) => ({ ...o, channels: { ...o.channels, p1: o.channels.p1.filter((l) => !l.startsWith("|request|")) } }));
    await expect(playBackendGame({ ...base, backend: stripped, battle_id: "w-1" })).rejects.toThrow(/no request line/);
    const wrong = withStart((o) => ({ ...o, requests: { ...o.requests, p1: o.requests.p1.map((r) => ({ ...r, request_hash: "0".repeat(64) })) } }));
    await expect(playBackendGame({ ...base, backend: wrong, battle_id: "w-2" })).rejects.toThrow(/not the one its channel carries/);
  }, 120_000);

  it("refuses a game that is neither over nor waiting for a choice", async () => {
    const idle = withStart((o) => ({ ...o, requests: { p1: [], p2: [] } }));
    await expect(playBackendGame({ ...base, backend: idle, battle_id: "w-3" })).rejects.toThrow(/neither over nor waiting/);
  }, 120_000);

  it("refuses a step the engine refuses, in a round and at the turn cap", async () => {
    await expect(playBackendGame({ ...base, backend: noSteps, battle_id: "w-4" })).rejects.toThrow(/refused a step/);
    await expect(playBackendGame({ ...base, max_turns: 0, backend: noSteps, battle_id: "w-5" })).rejects.toThrow(/refused a step/);
  }, 120_000);

  it("keeps the first forfeit when both seats forfeit in one round, and carries a request's rqid into its legal set", async () => {
    const quits = (cause: "crash" | "latency_overrun"): Actor => () => { throw new ForfeitSignal(cause, cause); };
    const both = await playBackendGame({ ...base, backend: backend(), battle_id: "w-6", actors: { p1: quits("crash"), p2: quits("latency_overrun") } });
    expect(both.forfeit).toMatchObject({ loser: "p1", cause: "crash" });
    const seen: (number | string | undefined)[] = [];
    const rq = withStart((o) => {
      const line = [...o.channels.p1].reverse().find((l) => l.startsWith("|request|")) as string;
      const body = { ...(JSON.parse(line.slice(9)) as object), rqid: 7 };
      return { ...o, channels: { ...o.channels, p1: o.channels.p1.map((l) => (l === line ? `|request|${JSON.stringify(body)}` : l)) } };
    });
    const spy: Actor = (request) => { if (request.request_seq === 1) seen.push(request.legal?.rqid); return first(request); };
    await playBackendGame({ ...base, backend: rq, battle_id: "w-7", actors: { p1: spy, p2: first } });
    expect(seen).toEqual([7]);
  }, 120_000);
});
