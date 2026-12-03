// The native rows path (N4-2, #1535; the Ninjask track of #1530): a mechanics batch for a feature builder whose answers come
// from the native probe where it answers and from the pinned probe where it abstains. The builders (`probe-damage/2`,
// `probe-outcome/1`) are unchanged and so is every row they build: a query the native layer answers is byte-equal to the pinned
// probe's (the differential admits it), an abstained one is routed to the pinned probe, so the rows and `feature_set_hash`
// equal the reference builder's. Training games only (the native backend never reaches an evaluation path).
import type { Engine } from "./engine.ts";
import type { FeatureConfigs } from "./candidate-features.ts";
import { inlineProbe } from "./candidate-features.ts";
import { nativeAbstained, type NativeProbeBackend } from "./native-probe-backend.ts";
import { type BatchRunner, type ProbeRunner, type Settled } from "./probe-batch.ts";
import { mechanicsQueryHash } from "./mechanics-query.ts";

/** What the path routed: queries the native layer answered and those the pinned probe answered after an abstention. */
export interface NativeRowCounts {
  native: number;
  routed: number;
}

/**
 * The batch of `configs`' probe with `native` answering first. Equal queries of a batch share one outcome (the answer is a pure
 * function of the query), as `batchOf` does.
 */
export function nativeBatchRunnerOf(engine: Engine, configs: FeatureConfigs, native: NativeProbeBackend): { configs: FeatureConfigs; batch: BatchRunner; counts: NativeRowCounts } {
  const inline = inlineProbe(engine, configs);
  const counts: NativeRowCounts = { native: 0, routed: 0 };
  const pinned: ProbeRunner = inline.run;
  const batch: BatchRunner = (queries) => {
    const unique = new Map<string, number>();
    const distinct = queries.filter((query) => {
      const key = mechanicsQueryHash(query);
      if (unique.has(key)) return false;
      unique.set(key, unique.size);
      return true;
    });
    const answers = native.run(distinct).map((settled, i): Settled => {
      if (!nativeAbstained(settled)) {
        counts.native += 1;
        return settled;
      }
      counts.routed += 1;
      try {
        return { ok: true, result: pinned(distinct[i] as (typeof distinct)[number]) };
      } catch (error) {
        return { ok: false, error };
      }
    });
    return queries.map((query) => answers[unique.get(mechanicsQueryHash(query)) as number] as Settled);
  };
  return { configs: inline.configs, batch, counts };
}
