// The facts step of the feature-set rebind (#1636): what this pin says about a set, over a corpus, as digests.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it, vi } from "vitest";
import { ACTIVE_FORMAT, loadEngine } from "@areneon/showdown-bridge";
import { collectFacts, corpusDigestOf, corpusSources } from "../src/feature-set-rebind-facts.ts";
import { activeFormatSample } from "@areneon/showdown-bridge";

const ROOT = fileURLToPath(new URL("../../..", import.meta.url));
const engine = loadEngine();
const tiny = activeFormatSample(JSON.parse(readFileSync(join(ROOT, "fixtures/contracts/v1/training-run-config/valid/tiny.json"), "utf8"))) as { model: { encoder: { options?: unknown } } };
const OLD = "c0ba6961fb75fcca35b5c090cfb46de400bcecf7557b0a1b65f6b1945f489512";
const config = (options: unknown): unknown => ({ ...tiny, model: { ...tiny.model, encoder: { ...tiny.model.encoder, options } } });

describe("collectFacts", () => {
  it("reads the set the run names, its identity and the rows of one battle per corpus as digests, the same twice", () => {
    const named = config({ candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: OLD } });
    const a = collectFacts(engine, named, ACTIVE_FORMAT, ROOT, 1);
    expect(a.showdown_commit).toBe(engine.commit);
    expect(a.named_hash).toBe(OLD);
    expect(a.computed_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(a.corpus.map((c) => c.id)).toEqual(["random", "search-fidelity", "unavailable", "revival", "revival-attacked"]);
    expect(a.decisions.length).toBeGreaterThan(5);
    expect(a.decisions.some((d) => d.revive)).toBe(true);
    expect(collectFacts(engine, named, ACTIVE_FORMAT, ROOT, 1)).toEqual(a);
    expect(corpusDigestOf(corpusSources(ROOT, ACTIVE_FORMAT))).toMatch(/^[0-9a-f]{64}$/);
  }, 300_000);
  it("refuses a run config that names no candidate feature set", () => {
    expect(() => collectFacts(engine, config(undefined), ACTIVE_FORMAT, ROOT, 1)).toThrow(/names no candidate feature set/);
  });
  it("says the same in a checkout of an older pin, whose bridge cannot look up a waiting switch", async () => {
    const named = config({ candidate_features: { feature_set: "probe-outcome/1", feature_set_hash: OLD } });
    vi.resetModules();
    vi.doMock("@areneon/showdown-bridge", async (actual) => ({ ...(await actual<object>()), withRecordedSwitches: undefined }));
    try {
      const older = await import("../src/feature-set-rebind-facts.ts");
      const bridge = await import("@areneon/showdown-bridge");
      expect(bridge.withRecordedSwitches).toBeUndefined();
      expect(older.collectFacts(bridge.loadEngine(), named, ACTIVE_FORMAT, ROOT, 1)).toEqual(collectFacts(engine, named, ACTIVE_FORMAT, ROOT, 1));
    } finally {
      vi.doUnmock("@areneon/showdown-bridge");
      vi.resetModules();
    }
  }, 300_000);
});
