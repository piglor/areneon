// #1612: the feature builders' queries and rows are a function of the answers' BYTES, whichever route produced them.
// `probe-outcome/1` folds the branches of a part when the `switch` answer's engine run never read the action queue
// (`observationOf`, a note the pinned probe leaves on the answer object). An answer from elsewhere (the native backend) is the
// same bytes with no note, so the fold, the queries the builder asked and, with a refused branch, the rows depended on the route.
import { type BatchRunner, batchRunnerOf, buildFeaturesG, createFeatureMemo, decodeRequest, driveSync, enumerateCandidates, type FeatureConfigs, FeatureBuildError, loadEngine, MechanicsProbeError, mechanicsQueryHash, type ParsedMechanicsQuery, type Player, playerChannel, type PokemonSet, probeMechanics } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { COMMITTED_CORPORA, corpusBattles, harnessConfigs } from "../src/differential-mechanics.ts";

const FEATURE_SET = "probe-outcome/1" as const;
const engine = loadEngine();
const configs = harnessConfigs(engine);
const corpus = COMMITTED_CORPORA.find((c) => c.id === "search-fidelity") as { id: string; dir: string };
const battle = [...corpusBattles(corpus.dir, 1)][0] as NonNullable<ReturnType<typeof corpusBattles> extends Iterable<infer B> ? B : never>;

const pinned: BatchRunner = batchRunnerOf(engine, configs.sets[FEATURE_SET]).batch;
/** The same answers as fresh objects: what a backend that answers from bytes (the native one) hands the builder. */
const fromBytes: BatchRunner = (queries) => pinned(queries).map((settled) => (settled.ok ? { ok: true as const, result: structuredClone(settled.result) } : settled));

function build(route: BatchRunner, player: Player, line: number, config: FeatureConfigs = configs.sets[FEATURE_SET]): { queries: string[]; digest: string } {
  const lines = battle.channels[player].lines;
  const decoded = decodeRequest((lines[line] as string).slice("|request|".length));
  const candidates = enumerateCandidates(decoded).candidates.map(({ choice, pending }) => ({ choice, pending }));
  const channel = playerChannel({ schema_version: 1, data_class: "synthetic", player, lines: lines.slice(0, line + 1) });
  const queries: string[] = [];
  const ask = (query: ParsedMechanicsQuery) => {
    queries.push(mechanicsQueryHash(query));
    const settled = route([query])[0] as ReturnType<BatchRunner>[number];
    if (!settled.ok) throw settled.error;
    return settled.result;
  };
  try {
    const features = driveSync(buildFeaturesG(engine, config, channel, battle.teams[player] as PokemonSet[], candidates, createFeatureMemo(), FEATURE_SET), ask);
    return { queries, digest: JSON.stringify(features) };
  } catch (error) {
    if (!(error instanceof FeatureBuildError)) throw error;
    return { queries, digest: "refused" };
  }
}

describe("the builder's queries and rows do not depend on the route that answered", () => {
  it("search-fidelity b00, p2, request line 86: the same queries and rows from answers that carry no engine note", () => {
    const a = build(pinned, "p2", 86);
    const b = build(fromBytes, "p2", 86);
    expect(b.queries).toEqual(a.queries);
    expect(b.digest).toBe(a.digest);
    expect(a.queries.length).toBeGreaterThan(30);
  });

  it("a pinned probe that refuses the observing query, or returns an answer with no note, leaves the branches unfolded and the build whole", () => {
    const folded = build(pinned, "p2", 86).queries.length;
    const refusing: FeatureConfigs = {
      ...configs.sets[FEATURE_SET],
      probe: (context, query) => {
        if (query.query.kind === "move_outcome") throw new MechanicsProbeError("a stub refusal");
        return probeMechanics(context, query);
      },
    };
    expect(build(fromBytes, "p2", 86, refusing).queries.length).toBeGreaterThan(folded);
    const unnoted: FeatureConfigs = { ...configs.sets[FEATURE_SET], probe: (context, query) => ({ ...probeMechanics(context, query), result: structuredClone(probeMechanics(context, query).result) }) };
    expect(build(fromBytes, "p2", 86, unnoted).queries.length).toBeGreaterThan(folded);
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
    build(record, "p2", 86);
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
