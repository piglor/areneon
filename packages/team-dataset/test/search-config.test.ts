// The committed search config names ADR-025's belief identity of the committed v2 belief (ADR-026 section 5):
// the identity is computed here by the composition root, which joins the model, the validator and the prior.
import { loadDamageAwareConfigV2, loadRulesSnapshot, loadSearchConfig, resolveFormat } from "@areneon/showdown-bridge";
import { describe, expect, it } from "vitest";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { createBeliefWorlds } from "../src/damage-aware-worlds.ts";
import { createSearchWorlds } from "../src/search-worlds.ts";
import { engine, FORMAT } from "./support.ts";

describe("the search configs and the belief they name", () => {
  const vocabulary = goldenTeamVocabulary();
  const manifest = resolveFormat(engine, FORMAT, loadRulesSnapshot(engine.commit)).manifest;

  it("rerank-1.v2 names the belief identity of the closed-sheet belief the search samples worlds from", () => {
    const port = createSearchWorlds({ engine, vocabulary, reader_sha256: readerSha256(), manifest, arm: "generator-matched" });
    expect(loadSearchConfig(FORMAT).belief_identity_hash).toBe(port.identity_hash);
    expect(loadSearchConfig(FORMAT, "rerank-1-label.v2.a2eddd7d").belief_identity_hash).toBe(port.identity_hash);
  });

  it("rerank-1.v1 stays as it was: it names the belief of the scripted baseline's own prior as it was made", () => {
    const port = createBeliefWorlds({ engine, vocabulary, config: loadDamageAwareConfigV2(vocabulary), reader_sha256: readerSha256(), manifest });
    // The record is history and is never edited: it names the identity that belief had before the shown-species part (#1757). The belief
    // of that prior now reads the hidden Greninja-Bond, so its identity carries the part and differs from the record's.
    expect(loadSearchConfig(FORMAT, "rerank-1.v1.a2eddd7d").belief_identity_hash).toBe("0686bf1bbc95428dcb9114cac8d09d5fa045d16017b755c92a3ed057937743bf");
    expect(port.identity_hash).not.toBe("0686bf1bbc95428dcb9114cac8d09d5fa045d16017b755c92a3ed057937743bf");
  });
});
