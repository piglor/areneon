// Temporary: mints the regmd identity records (baseline, search, preview) from the committed regmd prior; removed before the pull request is final.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { loadRulesSnapshot, readUsagePrior, resolveFormat, usagePriorHash, loadDamageAwareConfigV2, loadEngine } from "@areneon/showdown-bridge";
import { readerSha256 } from "../../public-state/src/index.ts";
import { goldenTeamVocabulary } from "../../showdown-bridge/src/golden.ts";
import { createBeliefWorlds } from "../src/damage-aware-worlds.ts";

const F = "gen9championsvgc2026regmd";
const engine = loadEngine();
const vocabulary = goldenTeamVocabulary();
const prior = readUsagePrior(JSON.parse(readFileSync(`config/opponent-model/${F}/generator-matched.uniform-v1.a2eddd7d.json`, "utf8")), vocabulary);
const priorHash = usagePriorHash(prior);
mkdirSync(`config/preview/${F}`, { recursive: true });
const move = (from: string, to: string, edit: (text: string) => string): void => writeFileSync(to, edit(readFileSync(from, "utf8")).replaceAll("regmc", "regmd"));
move("config/baselines/damage-aware.v2.27c735b6.json", "config/baselines/damage-aware.v2.a2eddd7d.json", (t) => t.replace(/"prior_hash": "[0-9a-f]{64}"/, `"prior_hash": "${priorHash}"`));
const manifest = resolveFormat(engine, F, loadRulesSnapshot(engine.commit)).manifest;
const port = createBeliefWorlds({ engine, vocabulary, config: loadDamageAwareConfigV2(vocabulary), reader_sha256: readerSha256(), manifest });
const identity = (t: string): string => t.replace(/"belief_identity_hash": "[0-9a-f]{64}"/, `"belief_identity_hash": "${port.identity_hash}"`);
move("config/search/rerank-1.v1.27c735b6.json", "config/search/rerank-1.v1.a2eddd7d.json", identity);
move("config/search/rerank-1-label.v1.27c735b6.json", "config/search/rerank-1-label.v1.a2eddd7d.json", identity);
move(`config/preview/gen9championsvgc2026regmc/preview-solve-1.v1.27c735b6.json`, `config/preview/${F}/preview-solve-1.v1.a2eddd7d.json`, identity);
console.log(JSON.stringify({ prior_hash: priorHash, belief_identity_hash: port.identity_hash }));
