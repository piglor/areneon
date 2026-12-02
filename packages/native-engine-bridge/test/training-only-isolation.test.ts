import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

// ADR-031 section 1 and ADR-032, N7 (#1538) item 6: the native backend plays TRAINING games only. No progress, head-to-head,
// private-test, best-response, scripted-head-to-head, search, sealed, admission-sampling or other evaluation source names it, in
// TypeScript or Python, and outside its own homes only the training play script and the two admission tools reach it. A source
// scan, with a negative control per leak kind. Complements isolation.test.ts, which scans TypeScript importers of the package.

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));

/** Everything that names the backend: the TS package and its entry point, the Python loop package and the native module binding. */
export const NATIVE_NAMES = /native-engine-bridge|nativeBattleBackend|areneon_ml\.native_play|areneon_ml\/native_play|from areneon_ml import native_play|areneon_loop_ninjask|areneon-loop-ninjask|native_module/;

/** The evaluation kinds, by path: any source whose path has one of these words is an evaluation, comparison or admission-sampling path. */
export const EVALUATION_KINDS: Record<string, RegExp> = {
  progress: /progress/i,
  "head-to-head": /head-to-head|h2h|versus/i,
  "private-test": /private[-_]test|private-team-store|private/i,
  "best-response": /best[-_]response/i,
  scripted: /scripted/i,
  search: /search/i,
  sealed: /sealed/i,
  "admission-sampling": /admission[-_]?sampl|sample[-_]admission|shadow[-_]sample/i,
  evaluation: /evaluation|evaluate/i,
  a2: /bot-client|a2[-_]|session/i,
  replay: /replay|resimulate|inspector/i,
};

/** The backend's own homes (never scanned) and the only other places that may name it: the training play script and the admission tools. */
export const HOMES = /^packages\/native-engine-bridge\/|^ml\/areneon_ml\/native_play\/|^crates\/areneon-loop-ninjask\//;
export const ALLOWED_USERS = new Set([
  // The training play script (N7 S7 wires it here; named now so the scan never needs loosening).
  "packages/team-dataset/scripts/play-generation.ts",
  // The admission and measurement tools of the backend (see isolation.test.ts).
  "packages/team-dataset/src/native-campaign.ts",
  "packages/team-dataset/src/native-campaign-cli.ts",
  "packages/team-dataset/src/native-engine-arm-cli.ts",
  // Names the package only to say which changes run the Python tests; imports nothing.
  "scripts/ci_scope.py",
  "scripts/native_module_artifact.py",
  "scripts/fetch-native-module.sh",
]);

export interface Finding {
  file: string;
  what: string;
}

/** Scan one shipped source file (repo-relative path). Pure, so the controls can feed it doctored text. */
export function scanSource(file: string, text: string): Finding[] {
  if (HOMES.test(file) || !NATIVE_NAMES.test(text)) return [];
  const found: Finding[] = [];
  for (const [kind, pattern] of Object.entries(EVALUATION_KINDS)) if (pattern.test(file)) found.push({ file, what: `${kind} source names the native backend` });
  if (found.length === 0 && !ALLOWED_USERS.has(file)) found.push({ file, what: "names the native backend outside the training play script" });
  return found;
}

const SKIP = new Set(["node_modules", "dist", "vendor", "fixtures", "test", "tests", ".venv", ".git", "coverage", "private-data", "docs", "__pycache__", "target", ".tmp"]);
function walk(dir: string, out: string[]): string[] {
  for (const name of readdirSync(dir)) {
    if (SKIP.has(name) || name.startsWith(".")) continue;
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path, out);
    else if (/\.(ts|mts|cts|cjs|js|mjs|py|sh)$/.test(name) && !name.endsWith(".test.ts") && !name.endsWith(".d.ts")) out.push(path);
  }
  return out;
}
const shipped = (): string[] => ["packages", "ml", "scripts", "services", "crates"].flatMap((d) => (statSync(join(ROOT, d), { throwIfNoEntry: false })?.isDirectory() ? walk(join(ROOT, d), []) : []));

describe("the native backend is reachable only from the training play script", () => {
  it("no evaluation-kind source, and no shipped source outside the allowed users, names the backend", () => {
    const files = shipped();
    expect(files.length).toBeGreaterThan(100);
    const names = files.map((f) => relative(ROOT, f));
    // The scan sees every evaluation kind's real sources, so an empty result is not an empty walk.
    for (const kind of ["progress", "best-response", "scripted", "search", "sealed", "private-test"]) {
      expect(names.some((n) => EVALUATION_KINDS[kind]?.test(n)), kind).toBe(true);
    }
    expect(names).toContain("ml/areneon_ml/native_play/inference.py");
    const findings = files.flatMap((file) => scanSource(relative(ROOT, file), readFileSync(file, "utf8")));
    expect(findings).toEqual([]);
  });

  it("negative controls: each leak kind is flagged, in TypeScript and in Python", () => {
    const ts = 'import { nativeBattleBackend } from "@areneon/native-engine-bridge";';
    const py = "from areneon_ml.native_play import rinv\n";
    const binding = "import areneon_loop_ninjask\n";
    const cases: [string, string, string][] = [
      ["packages/team-dataset/src/progress-pool.ts", ts, "progress"],
      ["ml/areneon_ml/progress/run.py", py, "progress"],
      ["packages/showdown-bridge/src/scripted-h2h.ts", ts, "head-to-head"],
      ["ml/areneon_ml/progress/versus.py", binding, "head-to-head"],
      ["packages/private-team-store/src/private-test.ts", ts, "private-test"],
      ["ml/areneon_ml/private/private_test.py", py, "private-test"],
      ["packages/showdown-bridge/src/best-response.ts", ts, "best-response"],
      ["ml/areneon_ml/progress/best_response.py", binding, "best-response"],
      ["packages/showdown-bridge/src/scripted-h2h-record.ts", ts, "scripted"],
      ["packages/showdown-bridge/src/search-actor.ts", ts, "search"],
      ["packages/team-dataset/src/search-worlds.ts", ts, "search"],
      ["packages/team-dataset/src/sealed.ts", ts, "sealed"],
      ["packages/team-dataset/src/admission-sampler.ts", ts, "admission-sampling"],
      ["packages/native-engine-bridgex/src/shadow-sample.ts", ts, "admission-sampling"],
      ["packages/showdown-bridge/src/evaluation-plan.ts", ts, "evaluation"],
      ["packages/bot-client/src/session.ts", ts, "a2"],
      ["ml/areneon_ml/inspector/resimulate.py", py, "replay"],
    ];
    for (const [file, text, kind] of cases) expect(scanSource(file, text).map((f) => f.what), file).toContain(`${kind} source names the native backend`);
  });

  it("negative controls: an unlisted source is flagged, the allowed users and the backend's homes are not", () => {
    const ts = 'import { nativeBattleBackend } from "@areneon/native-engine-bridge";';
    expect(scanSource("packages/team-dataset/src/league-generation.ts", ts).map((f) => f.what)).toEqual(["names the native backend outside the training play script"]);
    expect(scanSource("ml/areneon_ml/loop/driver.py", "from areneon_ml.native_play import setup\n")).toHaveLength(1);
    expect(scanSource("packages/team-dataset/scripts/play-generation.ts", ts)).toEqual([]);
    expect(scanSource("packages/native-engine-bridge/src/shadow-sample.ts", ts)).toEqual([]);
    expect(scanSource("ml/areneon_ml/native_play/rinv.py", py())).toEqual([]);
    expect(scanSource("packages/showdown-bridge/src/progress-pool.ts", "const x = 1;")).toEqual([]);
  });
});

function py(): string {
  return "from areneon_ml.native_play.buckets import bucket_index\n";
}
