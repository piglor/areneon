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
// Words, not import shapes: a relative, multi-name or parenthesized Python import, an importlib string and a TS specifier all name it.
// The fragments ("engine-bridge", a string ending in "native-" and then a plus) catch a specifier built by concatenation.
export const NATIVE_NAMES = /native-engine-bridge|engine-bridge|native-["'`]\s*\+|nativeBattleBackend|\bnative_play\b|areneon[-_]loop|native_module|native-run|native-host|native-generation|\/native-share|\/native-seam|\/share-gather|\/native-training|native_run|playNativeGeneration|playNativeShare|nativeGenerationRunner|nativeHost\b/;

/** The evaluation kinds, by path: any source whose path has one of these words is an evaluation, comparison or admission-sampling path. */
export const EVALUATION_KINDS: Record<string, RegExp> = {
  progress: /progress/i,
  "head-to-head": /head-to-head|h2h|versus/i,
  "private-test": /private[-_]test/i,
  "never-native": /hypothetical-preview|preview-solve|preview-payoff|prediction-quality|sheet-quality|reducer-sweep/i,
  "eval-dataset": /eval[-_]dataset/i,
  "best-response": /best[-_]response/i,
  scripted: /scripted/i,
  search: /search/i,
  sealed: /sealed/i,
  "admission-sampling": /admission[-_]?sampl|sample[-_]admission|shadow[-_]sample/i,
  evaluation: /evaluation|evaluate/i,
  a2: /bot-client|local-server|a2[-_]|session/i,
  replay: /replay|resimulate|inspector/i,
};

/** The backend's own homes (never scanned) and the only other places that may name it: the training play script and the admission tools. */
export const HOMES = /^packages\/native-engine-bridge\/|^ml\/areneon_ml\/native_play\/|^crates\/areneon-loop(-ninjask|-py)?\//;
/**
 * The owner's own forms of the play script and of the engine comparison: they ask for their terminal first, or what starts them has asked for it or for their start permit. They are in the package that no
 * other code may name, so they are given by a pattern.
 */
const OWNER_SCRIPTS = /^packages\/private-[a-z-]+\/scripts\/(?:private-play-generation|(?:private-)?compare-engines)\.ts$/;
const isAllowed = (file: string): boolean => ALLOWED_USERS.has(file) || OWNER_SCRIPTS.test(file);
export const ALLOWED_USERS = new Set([
  // The training play script (N7 S7 wires it here; named now so the scan never needs loosening).
  "packages/team-dataset/scripts/play-generation.ts",
  // The entry point from which the play script for a run on the owner's own teams (`OWNER_SCRIPTS`) takes the runner.
  "packages/team-dataset/src/native-training.ts",
  // What a difference in the check with the run's own model revokes: the loop's driver asks for it. It reads two files, resumes the standing and prints.
  "packages/team-dataset/src/own-model-check.ts",
  // The admission and measurement tools of the backend (see isolation.test.ts).
  "packages/team-dataset/src/native-campaign.ts",
  "packages/team-dataset/src/native-campaign-cli.ts",
  "packages/team-dataset/src/native-engine-arm-cli.ts",
  // Compares the two engines over the kept record of a training game that the native engine played wrongly: a tool to find an engine fault, no evaluation. It writes nothing but its text.
  "packages/team-dataset/scripts/compare-refused-game.ts",
  // Compares the two engines on the real teams a run trains with, before it starts: the native engine is what is checked. It gives counts.
  "packages/team-dataset/scripts/compare-engines-thread.ts",
  // Counts how many games of a run's plan the native engine would play: it asks the router and plays nothing.
  "packages/team-dataset/src/mixed-pool-check.ts",
  "packages/team-dataset/src/mixed-pool-command.ts",
  // The training generation host and runner of the native backend (ADR-032), reached from the play script only.
  "packages/team-dataset/src/native-generation.ts",
  "packages/team-dataset/src/native-host.ts",
  // One share of a generation, what it has in common with playing a whole one, and its manifest (a type of the share): training play like native-generation.ts.
  "packages/team-dataset/src/native-share.ts",
  "packages/team-dataset/src/native-seam.ts",
  "packages/team-dataset/src/share-gather.ts",
  "packages/team-dataset/src/share-exchange.ts",
  "packages/team-dataset/src/native-unit.ts",
  "packages/team-dataset/src/native-units.ts",
  "packages/team-dataset/src/share-manifest-writer.ts",
  // The wave host port and the backend over it (ADR-032 L5a): the same reach as native-host.ts.
  "packages/team-dataset/src/native-wave-host.ts",
  // The ADR-034 wave host (#1683): the same port as native-wave-host.ts, played by the inference service and the Rust workers; reached from native-run.ts only.
  "packages/team-dataset/src/native-wave-ring.ts",
  // The run-lifetime host over the same wave port: one service and its workers for a whole run; reached from native-run.ts and native-wave-ring.ts only.
  "packages/team-dataset/src/native-wave-run-ring.ts",
  "packages/team-dataset/src/native-run.ts",
  // The data the generation router screens an opponent_sheet run with (a type of the bridge); reached from native-run.ts only.
  "packages/team-dataset/src/native-sheet-route.ts",
  // The driver's side of a native generation: it builds the standing and appends the events (it names the Node runner, imports no engine).
  "ml/areneon_ml/loop/__main__.py",
  "ml/areneon_ml/loop/driver.py",
  "ml/areneon_ml/loop/native_run.py",
  // The record of which host plays a run's native generations: it reads the driver's own settings (NativeRun) and writes one file, and imports no engine.
  "ml/areneon_ml/loop/native_host.py",
  // The operator's switch between native and Showdown play: it reads the run's config and appends one event to its log, and imports no engine.
  "ml/areneon_ml/loop/switch_backend.py",
  // The check of the engine with the run's own model: its declaration, its result and its deadline. It reads the run's config and records, and imports no engine.
  "ml/areneon_ml/loop/own_model_check.py",
  // May a pair be adopted: it reads the kept summaries for the tensor audit and imports no engine.
  "ml/areneon_ml/loop/adoption.py",
  // The checks of the installed worker and of the service's Python before a run plays: they read a build record and start an interpreter.
  "ml/areneon_ml/loop/native_install.py",
  // How the driver starts the play session of a run on the inference service: it checks that the service command names the service's module and passes it on, and imports no engine.
  "ml/areneon_ml/loop/native_service.py",
  // The schedule of the tensor audit: it reads the committed generations' records and imports no engine.
  "ml/areneon_ml/loop/audit_schedule.py",
  "ml/areneon_ml/loop/play.py",
  // The throughput harness's pre-step (M-A, #1539): builds the same standing file the driver hands the play script, with the driver's own code.
  "ml/areneon_ml/loop/native_standing.py",
  // The throughput harness's arm `mb` (M-B PE, #1539): asks the runner's own check of the probe ledger (`probeLedgerProblem`) before anything starts.
  "packages/team-dataset/src/throughput/cli.ts",
  // The M-C arm (MC-10, #1539): names the wave host process (`areneon_ml.native_play`) to account its CPU, and the launcher that runs the play script's wave path; neither imports the backend.
  "packages/team-dataset/src/throughput/mc-arm.ts",
  "packages/team-dataset/src/throughput/wave-launcher.ts",
  // The inference benchmark times the native inference path (`areneon_ml.native_play` buckets and softmax) on a synthetic batch; a throughput tool, no evaluation and no model-input path.
  "scripts/inference_benchmark.py",
  // The memory check of the inference service's batches: it sets them up with untrained networks and made-up queries, reads the card and hashes the answers; a throughput tool, no evaluation.
  "scripts/service_memory.py",
  // The M-C window's idle check names the wave service and worker processes as other work, and its preconditions read the worker binary and the service command; neither imports or calls the backend.
  "packages/team-dataset/src/throughput/guard.ts",
  "packages/team-dataset/src/throughput/mc-window.ts",
  // The settings profile names the wave service's module to check what else its command holds; it imports and calls nothing of the backend.
  "packages/team-dataset/src/native-profile.ts",
  // The start-up breakdown names the wave service process by its module to give its CPU a role; it imports and calls nothing of the backend.
  "packages/team-dataset/src/throughput/startup.ts",
  // Names the package only to say which changes run the Python tests; imports nothing.
  "scripts/ci_scope.py",
  "scripts/native_module_artifact.py",
  // The Colab profile tools: the release script packs and installs the CI-built module (it imports nothing of it); the profile helper names the wave service and the loop run to launch and to account their CPU by process role. Neither imports or calls the backend.
  "scripts/native_module_release.py",
  "scripts/native_profile.py",
  // The run-host setup installs the CI-built module with the release script and checks that it loads; it plays nothing.
  "scripts/run_host.py",
  "scripts/fetch-native-module.sh",
]);

const NON_LITERAL_IMPORT = /(?<![\w"'`.])import\(\s*(?!["'`][^"'`$+]*["'`]\s*[),])/;
const NON_LITERAL_PY_IMPORT = /\b(?:import_module|__import__)\s*\(\s*(?!["'][^"'+]*["']\s*[),])/;
const PACKAGE = /["'][^"']*native-engine-bridge[^"']*["']/;

/** An allowed user may use the backend but not hand it on: no `export ... from` of the package, and no export of a name imported from it. */
export function reexports(file: string, text: string): Finding[] {
  const found: Finding[] = [];
  if (new RegExp(`export\\s+(?:type\\s+)?(?:\\*|\\{[^}]*\\})(?:\\s+as\\s+\\w+)?\\s+from\\s+${PACKAGE.source}`).test(text)) found.push({ file, what: "re-exports the native backend" });
  const imported = [...text.matchAll(new RegExp(`import\\s+(?:type\\s+)?\\{([^}]*)\\}\\s+from\\s+${PACKAGE.source}`, "g"))].flatMap((m) =>
    (m[1] as string).split(",").map((n) => (n.trim().split(/\s+as\s+/).at(-1) ?? "").trim()).filter(Boolean),
  );
  for (const name of imported) {
    const exported = new RegExp(`export\\s+(?:type\\s+)?\\{[^}]*\\b${name}\\b[^}]*\\}(?!\\s+from)|export\\s+(?:const|let|var)\\s+\\w+\\s*(?::[^=]+)?=\\s*${name}\\b|export\\s+default\\s+${name}\\b`);
    if (exported.test(text)) found.push({ file, what: `re-exports ${name} from the native backend` });
  }
  return found;
}

export interface Finding {
  file: string;
  what: string;
}

/** Scan one shipped source file (repo-relative path). Pure, so the controls can feed it doctored text. */
export function scanSource(file: string, text: string): Finding[] {
  if (HOMES.test(file)) return [];
  const found: Finding[] = [];
  const kinds = Object.entries(EVALUATION_KINDS).filter(([, pattern]) => pattern.test(file));
  // A dynamic import whose specifier is not a plain literal cannot be resolved statically: refused in an evaluation-kind source.
  if (kinds.length > 0 && (file.endsWith(".py") ? NON_LITERAL_PY_IMPORT.test(text) : NON_LITERAL_IMPORT.test(text))) found.push({ file, what: "an evaluation-kind source has a non-literal dynamic import" });
  if (isAllowed(file)) found.push(...reexports(file, text));
  if (!NATIVE_NAMES.test(text)) return found;
  for (const [kind] of kinds) found.push({ file, what: `${kind} source names the native backend` });
  if (kinds.length === 0 && !isAllowed(file)) found.push({ file, what: "names the native backend outside the training play script" });
  return found;
}

const SKIP = new Set(["node_modules", "dist", "vendor", "fixtures", "test", "tests", ".venv", ".git", "coverage", "private-data", "docs", "__pycache__", "target", ".tmp"]);
function walk(dir: string, out: string[]): string[] {
  for (const name of readdirSync(dir)) {
    if (SKIP.has(name) || name.startsWith(".")) continue;
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path, out);
    else if (/\.(ts|mts|cts|cjs|js|mjs|py|sh|rs)$/.test(name) && !name.endsWith(".test.ts") && !name.endsWith(".d.ts")) out.push(path);
  }
  return out;
}
const shipped = (): string[] => ["packages", "ml", "scripts", "services", "crates", "evaluation"].flatMap((d) => (statSync(join(ROOT, d), { throwIfNoEntry: false })?.isDirectory() ? walk(join(ROOT, d), []) : []));

describe("the native backend is reachable only from the training play script", () => {
  it("no evaluation-kind source, and no shipped source outside the allowed users, names the backend", () => {
    const files = shipped();
    expect(files.length).toBeGreaterThan(100);
    const names = files.map((f) => relative(ROOT, f));
    // The scan sees every evaluation kind's real sources, so an empty result is not an empty walk.
    for (const kind of ["progress", "best-response", "scripted", "search", "sealed", "private-test", "eval-dataset", "a2", "never-native", "head-to-head", "replay"]) {
      expect(names.some((n) => EVALUATION_KINDS[kind]?.test(n)), kind).toBe(true);
    }
    expect(names).toContain("ml/areneon_ml/native_play/inference.py");
    const findings = files.flatMap((file) => scanSource(relative(ROOT, file), readFileSync(file, "utf8")));
    expect(findings).toEqual([]);
  });

  it("the inference benchmark is an allowed user, and an evaluation-kind path with the same text is still flagged", () => {
    const text = "from areneon_ml.native_play.inference import BucketedInference\n";
    expect(ALLOWED_USERS.has("scripts/inference_benchmark.py")).toBe(true);
    expect(scanSource("scripts/inference_benchmark.py", text)).toEqual([]);
    expect(scanSource("scripts/inference_progress.py", text).map((f) => f.what)).toContain("progress source names the native backend");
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
      ["packages/team-dataset/src/private-test.ts", ts, "private-test"],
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
    // The generation host and runner names (a progress or search source that imports one reaches the backend through it).
    for (const name of ["playNativeGeneration", "playNativeShare", "nativeGenerationRunner", "nativeHost"]) {
      cases.push(["packages/team-dataset/src/progress-pool.ts", `import { ${name} } from "./x.ts";`, "progress"]);
      cases.push(["packages/showdown-bridge/src/search-actor.ts", `const r = ${name}(o);`, "search"]);
    }
    for (const mod of ["native-run", "native-host", "native-generation", "native-share", "native-seam", "share-gather", "native-training"]) cases.push(["packages/team-dataset/src/progress-pool.ts", `import { x } from "./${mod}.ts";`, "progress"]);
    cases.push(["ml/areneon_ml/progress/run.py", "from areneon_ml.loop.native_run import NativeRun\n", "progress"]);
    for (const [file, text, kind] of cases) expect(scanSource(file, text).map((f) => f.what), file).toContain(`${kind} source names the native backend`);
  });

  it("negative controls: every bypass shape is flagged", () => {
    const what = (file: string, text: string) => scanSource(file, text).map((f) => f.what);
    const progressPy = "ml/areneon_ml/progress/run.py";
    // Python: relative, multi-name, parenthesized and importlib forms.
    for (const text of [
      "from .. import native_play\n",
      "from ..native_play import inference\n",
      "from ..native_play.buckets import bucket_index\n",
      "from areneon_ml import device, native_play\n",
      "from areneon_ml import (\n    device,\n    native_play,\n)\n",
      'importlib.import_module("..native_play", __package__)\n',
      'importlib.import_module("areneon_ml.native_play")\n',
      "import areneon_loop\n",
      "import native_module\n",
    ]) expect(what(progressPy, text), text).toContain("progress source names the native backend");
    // Python: a name built at run time cannot be resolved, so a non-literal import is refused in an evaluation source.
    expect(what(progressPy, 'importlib.import_module("areneon_ml." + "native_" + "play")\n')).toContain("an evaluation-kind source has a non-literal dynamic import");
    expect(what(progressPy, "importlib.import_module(name)\n")).toContain("an evaluation-kind source has a non-literal dynamic import");
    expect(what(progressPy, '__import__(x)\n')).toContain("an evaluation-kind source has a non-literal dynamic import");
    expect(what(progressPy, 'importlib.import_module("json")\n')).toEqual([]);
    // TypeScript: a dynamic import of the package, by literal, by concatenation and by variable.
    const evalTs = "packages/showdown-bridge/src/progress-pool.ts";
    expect(what(evalTs, 'const m = await import("@areneon/native-engine-bridge");')).toContain("progress source names the native backend");
    expect(what(evalTs, 'const m = await import("@areneon/" + "native-engine-bridge");')).toContain("an evaluation-kind source has a non-literal dynamic import");
    expect(what(evalTs, 'const m = await import("@areneon/native-" + "engine-bridge");')).toContain("progress source names the native backend");
    expect(what(evalTs, "const m = await import(spec);")).toContain("an evaluation-kind source has a non-literal dynamic import");
    expect(what(evalTs, "const m = await import(`@areneon/${x}`);")).toContain("an evaluation-kind source has a non-literal dynamic import");
    expect(what(evalTs, 'const m = await import("node:fs");')).toEqual([]);
    // Rust, and the added kinds.
    expect(what("crates/areneon-eval/src/search.rs", "use areneon_loop::wave;")).toContain("search source names the native backend");
    for (const file of ["packages/showdown-bridge/src/eval-dataset.ts", "packages/local-server/src/server.ts", "packages/showdown-bridge/src/hypothetical-preview.ts", "packages/team-dataset/src/preview-solve.ts", "packages/team-dataset/src/prediction-quality.ts", "packages/team-dataset/scripts/reducer-sweep.ts", "evaluation/run.ts"]) {
      expect(what(file, 'import "@areneon/native-engine-bridge";').length, file).toBeGreaterThan(0);
    }
    expect(what("packages/showdown-bridge/src/eval-dataset.ts", 'import "@areneon/native-engine-bridge";')).toEqual(["eval-dataset source names the native backend"]);
    expect(what("packages/local-server/src/server.ts", 'import "@areneon/native-engine-bridge";')).toEqual(["a2 source names the native backend"]);
    expect(what("packages/team-dataset/scripts/reducer-sweep.ts", 'import "@areneon/native-engine-bridge";')).toEqual(["never-native source names the native backend"]);
  });

  it("negative controls: an allowed user may not hand the backend on", () => {
    const play = "packages/team-dataset/scripts/play-generation.ts";
    const what = (text: string) => scanSource(play, text).map((f) => f.what);
    expect(what('import { routeGame } from "@areneon/native-engine-bridge";\nrouteGame();')).toEqual([]);
    expect(what('export * from "@areneon/native-engine-bridge";')).toContain("re-exports the native backend");
    expect(what('export { routeGame } from "@areneon/native-engine-bridge";')).toContain("re-exports the native backend");
    expect(what('export type { Standing } from "@areneon/native-engine-bridge";')).toContain("re-exports the native backend");
    expect(what('import { routeGame as r } from "@areneon/native-engine-bridge";\nexport { r };')).toEqual(["re-exports r from the native backend"]);
    expect(what('import { routeGame } from "@areneon/native-engine-bridge";\nexport { x, routeGame };')).toEqual(["re-exports routeGame from the native backend"]);
    expect(what('import { routeGame } from "@areneon/native-engine-bridge";\nexport const wrapped = routeGame;')).toEqual(["re-exports routeGame from the native backend"]);
    expect(what('import { routeGame } from "@areneon/native-engine-bridge";\nexport default routeGame;')).toEqual(["re-exports routeGame from the native backend"]);
    // Every allowed file is held to the rule, not only the play script.
    expect(scanSource("packages/team-dataset/src/native-campaign.ts", 'export * from "@areneon/native-engine-bridge";').map((f) => f.what)).toEqual(["re-exports the native backend"]);
  });

  it("negative controls: an unlisted source is flagged, the allowed users and the backend's homes are not", () => {
    const ts = 'import { nativeBattleBackend } from "@areneon/native-engine-bridge";';
    expect(scanSource("packages/team-dataset/src/league-generation.ts", ts).map((f) => f.what)).toEqual(["names the native backend outside the training play script"]);
    expect(scanSource("ml/areneon_ml/loop/records.py", "from areneon_ml.native_play import setup\n")).toHaveLength(1);
    expect(scanSource("packages/team-dataset/scripts/play-generation.ts", ts)).toEqual([]);
    expect(scanSource("packages/native-engine-bridge/src/shadow-sample.ts", ts)).toEqual([]);
    for (const name of ["private-play-generation", "compare-engines", "private-compare-engines"]) expect(scanSource(`packages/private-x/scripts/${name}.ts`, ts)).toEqual([]);
    for (const path of ["private-x/scripts/other.ts", "private-x/src/compare-engines.ts", "team-dataset/scripts/compare-engines.ts"]) expect(scanSource(`packages/${path}`, ts), path).toHaveLength(1);
    expect(scanSource("ml/areneon_ml/native_play/rinv.py", py())).toEqual([]);
    expect(scanSource("packages/showdown-bridge/src/progress-pool.ts", "const x = 1;")).toEqual([]);
  });

  it("the allow-list is per file: the loop's Python sources name nothing native but native_run", () => {
    for (const name of ["driver.py", "play.py", "__main__.py"]) {
      const text = readFileSync(join(ROOT, "ml/areneon_ml/loop", name), "utf8");
      // Only the helper module's own name (the import and its names), nothing of the backend, the bridge or the binding.
      const rest = text.replaceAll(/native_run|NativeRun|NativeRequest|NativeStandingError/g, "");
      expect(rest.match(NATIVE_NAMES)?.[0], name).toBeUndefined();
    }
  });
});

function py(): string {
  return "from areneon_ml.native_play.buckets import bucket_index\n";
}
