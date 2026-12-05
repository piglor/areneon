import { describe, expect, it } from "vitest";
import type { FeatureConfigs } from "../src/candidate-features.ts";
import { GOLDEN_FORMAT } from "../src/golden.ts";
import { MechanicsProbeError } from "../src/mechanics-probe.ts";
import { type ParsedMechanicsQuery, readMechanicsQuery } from "../src/mechanics-query.ts";
import type { MechanicsResult } from "../src/mechanics-result.ts";
import { NativeAbstain, type NativeProbeBackend } from "../src/native-probe-backend.ts";
import { nativeBatchRunnerOf } from "../src/native-probe-rows.ts";
import type { Settled } from "../src/probe-batch.ts";
import { config, engine, mechanics, snapshot, vocabulary } from "./damage-aware-support.ts";

// The native rows path on its seam: a native answer is kept, an abstention goes to the pinned probe (its answer or its refusal),
// and equal queries of a batch are asked once. The native backend is a stand-in here (no binary): the real one is the differential's.

const query = (level: number): ParsedMechanicsQuery => readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: GOLDEN_FORMAT, query: { kind: "stats", set: `Level: ${level}` } });
const tag = (name: string): MechanicsResult => ({ kind: "tag", name }) as unknown as MechanicsResult;
const levelOf = (q: ParsedMechanicsQuery): number => Number(/Level: (\d+)/.exec((q.query as { set: string }).set)?.[1]);

describe("nativeBatchRunnerOf", () => {
  it("keeps native answers, routes abstentions to the pinned probe, settles its refusal as the query's and asks equal queries once", () => {
    const pinnedAsked: number[] = [];
    const nativeAsked: number[][] = [];
    const configs: FeatureConfigs = {
      vocabulary,
      config,
      mechanics,
      snapshot,
      data_class: "synthetic",
      probe: (_context, q) => {
        pinnedAsked.push(levelOf(q));
        if (levelOf(q) === 48) throw new MechanicsProbeError("refused");
        return { result: tag(`pinned-${levelOf(q)}`) } as never;
      },
    };
    const native = {
      run: (batch: readonly ParsedMechanicsQuery[]): Settled[] => {
        nativeAsked.push(batch.map(levelOf));
        return batch.map((q): Settled => (levelOf(q) === 50 ? { ok: true, result: tag("native-50") } : { ok: false, error: new NativeAbstain("move:x", "left to the probe") }));
      },
    } as unknown as NativeProbeBackend;
    const { batch, counts, configs: wave } = nativeBatchRunnerOf(engine, configs, native);
    expect(wave.snapshot).toBe(snapshot);
    const settled = batch([query(50), query(49), query(50), query(48), query(49)]);
    expect(nativeAsked).toEqual([[50, 49, 48]]);
    expect(pinnedAsked).toEqual([49, 48]);
    expect(settled.map((s) => (s.ok ? (s.result as unknown as { name: string }).name : "refused"))).toEqual(["native-50", "pinned-49", "native-50", "refused", "pinned-49"]);
    const refusal = settled[3] as Extract<Settled, { ok: false }>;
    expect(refusal.error).toBeInstanceOf(MechanicsProbeError);
    expect(counts).toEqual({ native: 1, routed: 2 });
  });
});
