// The adapter over an in-process stand-in server: what it sends, how it reads the answers and every refusal. The real engine is
// in `differential.test.ts`.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { BattleStartInput } from "@areneon/differential/battle";
import { committedBattles, decodeRequest, GOLDEN_FORMAT } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { NATIVE_BATTLE_FORMAT, NativeBattleError, nativeBattleBackend, type NativeBattleOptions, type ServerChannel } from "../src/index.ts";
import { COMMIT, engine } from "./support.ts";

const lines = (JSON.parse(readFileSync(fileURLToPath(new URL(`../../../fixtures/showdown/${GOLDEN_FORMAT}/channels/p1.json`, import.meta.url)), "utf8")) as { channel: { lines: string[] } }).channel.lines;
const requests = lines.filter((l) => l.startsWith("|request|"));
const PREVIEW = requests[0] as string;
const MOVE = requests[1] as string;
const WAIT = requests[2] as string;
const hashOf = (line: string): string => decodeRequest(line.slice("|request|".length)).request_hash;

type Wire = Record<string, unknown>;
const frame = (body: unknown): Buffer => Buffer.from(JSON.stringify(body));
const ok = (output: Wire, handle?: string): Wire => ({ ok: true, ...(handle === undefined ? {} : { handle }), output });
const output = (over: Wire = {}): Wire => ({ channels: { p1: [PREVIEW], p2: [WAIT] }, draws: [], ended: false, winner: null, turns: 0, candidates: { p1: [{ choice: "team 1234", pending: false, legal: true }, { choice: "team 1243", pending: true, legal: true }, { choice: "team 1324", pending: true, legal: false }], p2: null }, request_hash: { p1: hashOf(PREVIEW), p2: hashOf(WAIT) }, ...over });

/** A stand-in server: `reply` answers each decoded frame. */
function backendWith(reply: (body: Wire) => unknown, extra: Partial<NativeBattleOptions> = {}) {
  const sent: Wire[] = [];
  let closed = 0;
  const channel: ServerChannel = {
    request(payload) {
      const body = JSON.parse(Buffer.from(payload).toString("utf8")) as Wire;
      sent.push(body);
      return frame(reply(body));
    },
    close() {
      closed += 1;
    },
  };
  const backend = nativeBattleBackend(engine, { command: { bin: "unused", dex: "unused" }, backend_commit: COMMIT, open: () => channel, ...extra });
  return { backend, sent, closed: () => closed };
}

const team = (committedBattles(["golden"])[0] as { spec: { teams: { p1: BattleStartInput["teams"]["p1"] } } }).spec.teams.p1;
const start = (id = "b"): BattleStartInput => ({ battle_id: id, format_id: GOLDEN_FORMAT, seed: "sodium,000102030405060708090a0b0c0d0e0f", teams: { p1: structuredClone(team), p2: structuredClone(team) }, draws: [{ method: "random", args: ["16"], result: ["3"] }] });
const items = (body: Wire): Wire[] => body.items as Wire[];

describe("the adapter's identity", () => {
  it("names the format, the fork's commit and refuses another commit shape", () => {
    const { backend } = backendWith(() => ({ items: [] }), { id: "named" });
    expect(backend).toMatchObject({ id: "named", backend_format: NATIVE_BATTLE_FORMAT, backend_commit: COMMIT });
    expect(nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: COMMIT }).id).toBe("native-battle");
    // What the backend judges is part of what it is: only `all` may feed an admission.
    expect(nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: COMMIT }).judge).toBe("all");
    expect(nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: COMMIT, judge: "none" }).judge).toBe("none");
    expect(() => nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: "abc" })).toThrow(NativeBattleError);
  });
});

describe("start", () => {
  it("sends the packed teams the validator took, the seed, the draws and the mode, and reads the first requests", () => {
    const { backend, sent } = backendWith((b) => ({ items: items(b).map((_, i) => ok(output(), `h${i}`)) }), { mode: "forced", judge: "pending" });
    const [one] = backend.start([start("x")]);
    const wire = items(sent[0] as Wire)[0] as Wire;
    expect(sent[0]?.op).toBe("start");
    expect(wire).toMatchObject({ battle_id: "x", seed: "sodium,000102030405060708090a0b0c0d0e0f", mode: "forced", judge: "pending", draws: [{ method: "random", args: ["16"], result: ["3"] }] });
    expect((wire.teams as { p1: string }).p1).toBe(engine.sim.Teams.pack(structuredClone(team)));
    expect(one?.ok).toBe(true);
    const result = (one as { result: { handle: string; output: { requests: { p1: { request_seq: number; request_hash: string; mask?: { choice: string; verdict: string }[] }[]; p2: { request_seq: number; mask?: unknown }[] } } } }).result;
    expect(result.handle).toBe("h0");
    expect(result.output.requests.p1[0]).toMatchObject({ request_seq: 1, request_hash: hashOf(PREVIEW) });
    expect(result.output.requests.p1[0]?.mask).toEqual([{ choice: "team 1234", verdict: "legal" }, { choice: "team 1243", verdict: "pending_legal" }, { choice: "team 1324", verdict: "pending_illegal" }]);
    expect(result.output.requests.p2[0]).toEqual({ request_seq: 1, request_hash: hashOf(WAIT) });
  });
  it("does not send a team the validator refuses and sends the rest of the batch", () => {
    const bad = start("bad");
    bad.teams.p1 = [];
    const { backend, sent } = backendWith((b) => ({ items: items(b).map((_, i) => ok(output(), `h${i}`)) }));
    const out = backend.start([bad, start("good")]);
    expect(out[0]).toMatchObject({ ok: false });
    expect(out[1]).toMatchObject({ ok: true });
    expect(items(sent[0] as Wire)).toHaveLength(1);
    expect(backend.counts.started).toBe(1);
  });
  it("sends nothing when every team is refused", () => {
    const bad = start();
    bad.teams.p2 = [];
    const { backend, sent } = backendWith(() => ({ items: [] }));
    expect(backend.start([bad])[0]).toMatchObject({ ok: false });
    expect(sent).toHaveLength(0);
  });
  it("reports a server refusal and a start without a handle as that battle's outcome", () => {
    const refused = backendWith((b) => ({ items: items(b).map(() => ({ ok: false, error: "RuntimeError" })) }));
    expect(refused.backend.start([start()])[0]).toMatchObject({ ok: false, error: { message: "the server refused the call (RuntimeError)" } });
    const unported = backendWith((b) => ({ items: items(b).map(() => ({ ok: false, error: "ValueError", refusal: "unsupported item mirrorherb (Garchomp): the engine does not simulate mirrorherb" })) }));
    expect(unported.backend.start([start()])[0]).toMatchObject({ ok: false, error: { message: "the server refused the call (ValueError: unsupported item mirrorherb (Garchomp): the engine does not simulate mirrorherb)" } });
    const unnamed = backendWith((b) => ({ items: items(b).map(() => ok(output())) }));
    expect(unnamed.backend.start([start()])[0]).toMatchObject({ ok: false, error: { message: "the server gave a started battle no handle" } });
  });
});

describe("reading a step", () => {
  const started = (reply: (b: Wire) => Wire[], over: Wire = {}) => {
    const stand = backendWith((b) => ({ items: b.op === "start" ? items(b).map(() => ok(output(), "h0")) : b.op === "step" ? reply(b) : [] }), over);
    const [s] = stand.backend.start([start()]);
    return { ...stand, handle: (s as { result: { handle: string } }).result.handle };
  };
  const stepOf = (stand: ReturnType<typeof started>) => stand.backend.step([{ handle: stand.handle, actions: [{ kind: "choice", seat: "p1", choice: "team 1234" }], draws: [] }])[0];

  it("numbers requests per seat across steps and reads a wait, a move request and the end", () => {
    const stand = started(() => [ok(output({ channels: { p1: [MOVE], p2: [WAIT] }, candidates: { p1: [{ choice: "move 1", pending: false, legal: true }], p2: null }, request_hash: { p1: hashOf(MOVE), p2: hashOf(WAIT) }, turns: 1 }))]);
    const out = stepOf(stand) as { ok: true; result: { requests: { p1: { request_seq: number; mask?: unknown }[]; p2: { request_seq: number }[] }; winner: null; ended: boolean; turns: number } };
    expect(out.ok).toBe(true);
    expect(out.result.requests.p1[0]).toMatchObject({ request_seq: 2, mask: [{ choice: "move 1", verdict: "legal" }] });
    expect(out.result.requests.p2[0]?.request_seq).toBe(2);
    expect(out.result.turns).toBe(1);
    expect(stand.backend.counts.steps).toBe(1);
  });
  it("gives a finished battle no masks and its winner", () => {
    const stand = started(() => [ok(output({ channels: { p1: ["|win|p1"], p2: [WAIT, "|win|p1"] }, ended: true, winner: "p1", candidates: {}, request_hash: {} }))]);
    const out = stepOf(stand) as { ok: true; result: { ended: boolean; winner: string; requests: { p2: { mask?: unknown }[] } } };
    expect(out.result).toMatchObject({ ended: true, winner: "p1" });
    expect(out.result.requests.p2[0]?.mask).toBeUndefined();
  });
  it("hides the winner of a battle that has not ended", () => {
    const stand = started(() => [ok(output({ winner: "p2" }))]);
    expect((stepOf(stand) as { result: { winner: null } }).result.winner).toBeNull();
  });
  it.each([
    ["a candidate the engine refuses although it is not pending", { candidates: { p1: [{ choice: "team 1234", pending: false, legal: false }], p2: null } }, "refused a candidate it listed as not pending"],
    ["a request that is not the channel's", { request_hash: { p1: "f".repeat(64), p2: hashOf(WAIT) } }, "not the one its channel carries"],
    ["no candidates for a request that needs a choice", { candidates: { p1: null, p2: null } }, "listed no candidates"],
    ["two requests that need a choice", { channels: { p1: [PREVIEW, MOVE], p2: [WAIT] } }, "more than one request"],
  ])("refuses %s", (_name, over, message) => {
    const stand = started(() => [ok(output(over as Wire))]);
    expect(stepOf(stand)).toMatchObject({ ok: false, error: { message: expect.stringContaining(message) } });
  });
  it("refuses a step of a battle it does not know and a server refusal", () => {
    const stand = started(() => [ok(output())]);
    expect(stand.backend.step([{ handle: "nope", actions: [], draws: [] }])[0]).toMatchObject({ ok: false, error: { message: "no battle has that handle" } });
    const refused = started(() => [{ ok: false, error: "ValueError" }]);
    expect(stepOf(refused)).toMatchObject({ ok: false, error: { message: expect.stringContaining("ValueError") } });
  });
  it("sends the step as it is and an empty batch nothing", () => {
    const stand = started(() => [ok(output())]);
    stand.backend.step([{ handle: stand.handle, actions: [{ kind: "command", command: "forcetie" }], draws: [{ method: "random", args: ["2"], result: ["1"] }] }]);
    expect(items(stand.sent[1] as Wire)[0]).toEqual({ handle: "h0", actions: [{ kind: "command", command: "forcetie" }], draws: [{ method: "random", args: ["2"], result: ["1"] }] });
    const before = stand.sent.length;
    expect(stand.backend.step([])).toEqual([]);
    expect(stand.sent).toHaveLength(before);
  });
  it("releases battles and forgets their handles", () => {
    const stand = started(() => [ok(output())]);
    stand.backend.release([stand.handle]);
    expect(stand.sent[stand.sent.length - 1]).toEqual({ op: "release", handles: ["h0"] });
    expect(stepOf(stand)).toMatchObject({ ok: false });
    const before = stand.sent.length;
    stand.backend.release([]);
    expect(stand.sent).toHaveLength(before);
  });
});

describe("a broken server", () => {
  it.each([
    ["a count that differs", () => ({ items: [] })],
    ["an item without ok", () => ({ items: [{}] })],
    ["a frame that is not an object", () => 7],
    ["an output without channels", () => ({ items: [ok({} as Wire, "h")] })],
    ["an output without an outcome", () => ({ items: [ok({ channels: { p1: [], p2: [] }, draws: [], ended: "no", turns: 0, winner: null } as Wire, "h")] })],
    ["a draw that is not {method, args, result}", () => ({ items: [ok(output({ draws: [{ method: 1 }] }), "h")] })],
    ["draws that are not a list", () => ({ items: [ok(output({ draws: 3 }), "h")] })],
    ["candidates that are not a list", () => ({ items: [ok(output({ candidates: { p1: 3 } }), "h")] })],
    ["a candidate of the wrong shape", () => ({ items: [ok(output({ candidates: { p1: [{ choice: 1 }] } }), "h")] })],
    ["a request hash that is not a string", () => ({ items: [ok(output({ request_hash: { p1: 4 } }), "h")] })],
    ["a handle that is not a string", () => ({ items: [{ ok: true, handle: 3, output: output() }] })],
  ])("fails the call on %s and then every later call", (_name, reply) => {
    const { backend, closed } = backendWith(reply);
    expect(() => backend.start([start()])).toThrow(NativeBattleError);
    expect(closed()).toBe(1);
    expect(() => backend.start([start()])).toThrow(NativeBattleError);
  });
  it("fails on a frame that is not JSON and ends the server on close", () => {
    const channel = { request: () => Buffer.from("not json"), close: () => undefined };
    const backend = nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: COMMIT, open: () => channel });
    expect(() => backend.start([start()])).toThrow(SyntaxError);
    backend.close();
  });
  it("waits for the server to be gone in closeAndWait, and for nothing when none was opened", async () => {
    let gone = false;
    const channel: ServerChannel = { request: () => frame({ items: [ok(output(), "h")] }), close: () => undefined, exited: () => new Promise((resolve) => setTimeout(() => { gone = true; resolve(); }, 20)) };
    const backend = nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: COMMIT, open: () => channel });
    await backend.closeAndWait();
    expect(gone).toBe(false);
    backend.start([start()]);
    await backend.closeAndWait();
    expect(gone).toBe(true);
    const bare = nativeBattleBackend(engine, { command: { bin: "x", dex: "y" }, backend_commit: COMMIT, open: () => ({ request: () => frame({ items: [ok(output(), "h")] }), close: () => undefined }) });
    bare.start([start()]);
    await bare.closeAndWait();
  });
  it("closes the server it opened", () => {
    const { backend, closed } = backendWith((b) => ({ items: items(b).map(() => ok(output(), "h")) }));
    backend.start([start()]);
    backend.close();
    backend.close();
    expect(closed()).toBe(1);
  });
  it("carries an unreadable draw list as an error of that call, not a thrown one, when the server gave an item error", () => {
    const { backend } = backendWith((b) => ({ items: items(b).map(() => ({ ok: false })) }));
    expect(backend.start([start()])[0]).toMatchObject({ ok: false, error: { message: "the server refused the call (unknown)" } });
  });
});
