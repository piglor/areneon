// #1612: the feature builders' queries and rows are a function of the answers' BYTES, whichever route produced them.
// `probe-outcome/1` folds the branches of a part when the `switch` answer's engine run never read the action queue
// (`observationOf`, a note on the answer object). The native probe reports the same note over its wire (`queue_read`) and its backend
// registers it beside the result (`noteObservation`), so the fold, the queries the builder asked and the rows are the same from every route.
import { withoutTurnChoice } from "@areneon/showdown-bridge";
import { type BatchRunner, batchRunnerOf, buildFeaturesG, createFeatureMemo, decodeRequest, driveSync, enumerateCandidates, FeatureBuildError, loadEngine, mechanicsQueryHash, noteObservation, observationOf, type ParsedMechanicsQuery, type Player, playerChannel, type PokemonSet } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { COMMITTED_CORPORA, corpusBattles, harnessConfigs } from "../src/differential-mechanics.ts";

const FEATURE_SET = "probe-outcome/1" as const;
const engine = loadEngine();
const configs = harnessConfigs(engine);
const corpus = COMMITTED_CORPORA.find((c) => c.id === "search-fidelity") as { id: string; dir: string };
const battle = [...corpusBattles(corpus.dir, 1)][0] as NonNullable<ReturnType<typeof corpusBattles> extends Iterable<infer B> ? B : never>;

const pinned: BatchRunner = batchRunnerOf(engine, configs.sets[FEATURE_SET]).batch;
/** The same answers as fresh objects with no note: what a native backend that did not report `queue_read` would hand the builder. */
const unnoted: BatchRunner = (queries) => pinned(queries).map((settled) => (settled.ok ? { ok: true as const, result: structuredClone(settled.result) } : settled));
/**
 * A stub native backend over the wire shape: each answer is the pinned answer's bytes (a fresh object) plus the pinned note as the
 * wire's `queue_read` (absent when the pinned answer has none), registered the way `nativeProbeBackend` registers it.
 */
const fromBytes: BatchRunner = (queries) =>
  pinned(queries).map((settled) => {
    if (!settled.ok) return settled;
    const wire = { outcome: structuredClone(settled.result), queue_read: observationOf(settled.result)?.queue_read };
    if (wire.queue_read !== undefined) noteObservation(wire.outcome, { queue_read: wire.queue_read });
    return { ok: true as const, result: wire.outcome };
  });

function build(route: BatchRunner, player: Player, line: number, from = battle): { queries: string[]; digest: string } {
  const lines = from.channels[player].lines;
  const decoded = decodeRequest((lines[line] as string).slice("|request|".length));
  const candidates = enumerateCandidates(withoutTurnChoice(decoded)).candidates.map(({ choice, pending }) => ({ choice, pending }));
  const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, line + 1) });
  const queries: string[] = [];
  const ask = (query: ParsedMechanicsQuery) => {
    queries.push(mechanicsQueryHash(query));
    const settled = route([query])[0] as ReturnType<BatchRunner>[number];
    if (!settled.ok) throw settled.error;
    return settled.result;
  };
  try {
    const features = driveSync(buildFeaturesG(engine, configs.sets[FEATURE_SET], channel, from.teams[player] as PokemonSet[], candidates, createFeatureMemo(), FEATURE_SET), ask);
    return { queries, digest: JSON.stringify(features) };
  } catch (error) {
    if (!(error instanceof FeatureBuildError)) throw error;
    return { queries, digest: "refused" };
  }
}

describe("the builder's queries and rows do not depend on the route that answered", () => {
  it("search-fidelity b00, p2, request line 35: the same queries and rows from a native stub that reports the pinned note", () => {
    const a = build(pinned, "p2", 35);
    const b = build(fromBytes, "p2", 35);
    expect(b.queries).toEqual(a.queries);
    expect(b.digest).toBe(a.digest);
    expect(a.queries.length).toBeGreaterThan(30);
  });

  it("negative control: answers with no note are never folded, so the builder asks more queries", () => {
    const folded = build(pinned, "p2", 35).queries.length;
    expect(build(unnoted, "p2", 35).queries.length).toBeGreaterThan(folded);
  });

  it("every decision of both seats of the first battle", () => {
    let decisions = 0;
    for (const player of ["p1", "p2"] as Player[]) {
      battle.channels[player].lines.forEach((text, line) => {
        if (!text.startsWith("|request|") || decodeRequest(text.slice("|request|".length)).phase === "wait") return;
        const a = build(pinned, player, line);
        const b = build(fromBytes, player, line);
        expect({ player, line, queries: b.queries }).toEqual({ player, line, queries: a.queries });
        expect({ player, line, digest: b.digest }).toEqual({ player, line, digest: a.digest });
        decisions += 1;
      });
    }
    expect(decisions).toBeGreaterThan(20);
  });

  it("the pinned probe answers a query as it does after any earlier queries: alone on a fresh engine, and in reverse order", () => {
    const ran: ParsedMechanicsQuery[] = [];
    const record: BatchRunner = (queries) => {
      ran.push(...queries);
      return pinned(queries);
    };
    // the eighth battle: a request that offers an action the probe cannot queue (the first battle has none)
    build(record, "p1", 33, [...corpusBattles(corpus.dir, 8)][7] as typeof battle);
    expect(ran.length).toBeGreaterThan(30);
    const text = (settled: ReturnType<BatchRunner>[number]): string => (settled.ok ? JSON.stringify(settled.result) : `refused: ${(settled.error as Error).message}`);
    const inOrder = ran.map((query) => text(pinned([query])[0] as never));
    const alone = ran.map((query) => {
      const fresh = loadEngine();
      return text(batchRunnerOf(fresh, harnessConfigs(fresh).sets[FEATURE_SET]).batch([query])[0] as never);
    });
    const reversed = [...ran].reverse().map((query) => text(pinned([query])[0] as never)).reverse();
    expect(alone).toEqual(inOrder);
    expect(reversed).toEqual(inOrder);
    expect(inOrder.some((answer) => answer.startsWith("refused: the action needs more than a move"))).toBe(true);
  });
});
