// One game on the pinned Showdown with text, compared step by step with what the loop's engine gives for the same game.
// stdin: one game a line (from check.py); stdout: one answer a line. --full: today's comparison with everything it judges, for the proof and the cost.
import { createInterface } from "node:readline";
const ROOT = process.env.AREN as string, src = `${ROOT}/packages`;
const { loadEngine } = await import(`${src}/showdown-bridge/src/engine.ts`);
const T = await import(`${src}/showdown-bridge/src/battle-trace.ts`);
const { compareStep } = await import(`${src}/differential/src/battle-compare.ts`);
const { decodeRequest } = await import(`${src}/showdown-bridge/src/request.ts`);
const { withWaitingSwitches } = await import(`${src}/showdown-bridge/src/waiting-switches.ts`);
const { CloneJudge } = await import(`${src}/showdown-bridge/src/choice-judge.ts`);
const { enumerateCandidates } = await import(`${src}/showdown-bridge/src/choices.ts`);
const full = process.argv.includes("--full"), plant = process.argv.find((a) => a.startsWith("--rule="))?.slice(7), engine = loadEngine(), SEATS = ["p1", "p2"] as const;
type Seat = (typeof SEATS)[number];
interface Step { actions: { seat: Seat; choice: string; refused: boolean }[]; channels: Record<Seat, string[]>; masks: Record<Seat, [string, string][] | null>; draws: [string, string[], string[]][]; ended: boolean; winner: Seat | null; turns: number }
interface Game { id: string; format: string; seed: string; teams: Record<Seat, string>; steps: Step[] }
let planted = new Set<string>();
if (plant !== undefined) {                                    // a rule of Showdown changed, for the proof only: "move:field:value"
  const [id, field, value] = plant.split(":") as [string, string, string], dex = (engine.sim as any).Dex.forFormat((engine.sim as any).Dex.formats.get("gen9championsvgc2026regmd"));
  const entry = dex.data.Moves[id]; if (entry === undefined || typeof entry[field] !== "number" || entry[field] === Number(value)) throw new Error(`no such rule to change: ${entry?.[field]}`);
  dex.data.Moves[id] = { ...entry, [field]: Number(value) }; dex.moves.moveCache.delete(id);
  const move = dex.moves.get(id); if (move[field] !== Number(value)) throw new Error("the rule did not change"); planted = new Set([move.name]);
}
const bodies = (lines: string[]) => lines.filter((l) => l.startsWith("|request|")).map((l) => l.slice(9));

/** Both players' masks of the step's requests. Our own list and the engine's hidden verdicts; the other judgements of --full only test our own list. */
function requests(battle: any, seqs: Record<Seat, number>, own: any, found: Record<Seat, string[]>): any {
  if (full) return T.stepRequests(engine, battle, found, seqs, own);
  const out: Record<Seat, any[]> = { p1: [], p2: [] };
  for (const seat of SEATS) for (const body of found[seat]) {
    const request_seq = (seqs[seat] += 1), request = withWaitingSwitches(decodeRequest(body), own[seat].lines, own[seat].choices);
    if (request.phase === "wait" || battle.ended) { out[seat].push({ request_seq, request_hash: body }); continue; }
    const hidden = enumerateCandidates(request).candidates.filter((c: any) => c.pending).map((c: any) => c.choice);
    out[seat].push({ request_seq, request_hash: body, mask: T.maskOf(request, hidden.length > 0 ? new CloneJudge(engine, battle, seat).judge(request.request_hash, hidden) : []) });
  }
  return out;
}

function check(g: Game): { difference: object | null; steps: number; used: boolean } {
  let out = { channels: { p1: [], p2: [] } as Record<Seat, string[]>, omniscient: [] as string[], bodies: { p1: [], p2: [] } as Record<Seat, string[]> }, draws: any[] = [], failure: unknown, battle: any, used = false;
  const Traced = T.tracedStreamClass(engine, { forward: false, started: (b: any) => { battle = b; T.installSource(b, T.recordingSource(b.prng, () => draws)); }, message: (t: string, d: string) => T.addEmitted(out, t, d), error: (e: unknown) => { failure = e; } });
  const stream = new Traced() as any, seqs = { p1: 0, p2: 0 }, mine = { p1: 0, p2: 0 }, own = T.ownSoFar();
  const at = (kind: string, step: number, seat: Seat | null, where: string) => ({ difference: { kind, step, seat, where }, steps: step + 1, used });
  for (const [i, step] of g.steps.entries()) {
    out = { channels: { p1: [], p2: [] }, omniscient: [], bodies: { p1: [], p2: [] } }; draws = [];
    if (i === 0) stream._write([`>start ${JSON.stringify({ formatid: g.format, seed: g.seed })}`, ...SEATS.map((s) => `>player ${s} ${JSON.stringify({ name: s, team: g.teams[s] })}`)].join("\n"));
    for (const a of step.actions) {
      if (battle.ended) return at("outcome", i, a.seat, "Showdown's battle has ended, the recorded one goes on");
      const before = out.channels[a.seat].length; own[a.seat].choices.push({ request_seq: seqs[a.seat], choice: a.choice }); stream._write(`>${a.seat} ${a.choice}`);
      const error = out.channels[a.seat].slice(before).find((l) => l.startsWith("|error|"));
      if (error !== undefined && !error.startsWith("|error|[Unavailable choice]")) return at("refusal", i, a.seat, "Showdown refuses the choice as invalid");
      if ((error !== undefined) !== a.refused) return at("refusal", i, a.seat, "one of the two refuses the choice, the other takes it");
    }
    if (failure !== undefined) return at("failure", i, null, "Showdown failed on the step");
    for (const s of SEATS) own[s].lines.push(...out.channels[s]);
    if (planted.size > 0) used ||= out.omniscient.some((l) => l.startsWith("|move|") && planted.has(l.split("|")[3] as string));
    const expected = { channels: out.channels, requests: requests(battle, seqs, own, out.bodies), draws, actions: [], omniscient: [], state_sha256: "" };
    const got = { channels: step.channels, draws: step.draws.map(([method, args, result]) => ({ method, args, result })), ended: step.ended, winner: step.winner, turns: step.turns, requests: {} as any };
    for (const s of SEATS) {
      const own_ = bodies(step.channels[s]), mask = step.masks[s];
      got.requests[s] = own_.map((body, k) => ({ request_seq: (mine[s] += 1), request_hash: full ? decodeRequest(body).request_hash : body, ...(k === own_.length - 1 && mask !== null ? { mask: mask.map(([choice, verdict]) => ({ choice, verdict })) } : {}) }));
    }
    const d = compareStep(expected as any, got as any, i, battle.ended, { winner: battle.winner === "" ? null : battle.winner, turns: battle.turn });
    if (d !== null) return { difference: d, steps: i + 1, used };
    if (battle.turn !== step.turns) return at("outcome", i, null, "the turn differs");
  }
  return { difference: null, steps: g.steps.length, used };
}
process.stdout.write(`${JSON.stringify({ ready: true, showdown: engine.commit })}\n`);
for await (const line of createInterface({ input: process.stdin })) {
  let answer; try { answer = check(JSON.parse(line)); } catch (e) { answer = { difference: { kind: "failure", step: -1, seat: null, where: `the check failed: ${(e as Error).name}` }, steps: 0, used: false, detail: process.env.CHECK_DETAIL ? String((e as Error).stack) : undefined }; }
  process.stdout.write(`${JSON.stringify({ ...answer, cpu: process.cpuUsage() })}\n`);
}
