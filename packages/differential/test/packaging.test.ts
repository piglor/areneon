// The packaging rule (ADR-030 rule 1, ticket #1461): the core is engine-free, holds no float, sits in no image and on no
// evaluation path; only the composition root (packages/team-dataset) joins it with the bridge, which does not import it.
import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const PACKAGES = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const ROOT = join(PACKAGES, "..");
const SRC = join(PACKAGES, "differential", "src");
const sources = readdirSync(SRC).filter((f) => f.endsWith(".ts"));
const pkg = (name: string): { dependencies?: Record<string, string>; devDependencies?: Record<string, string> } => JSON.parse(readFileSync(join(PACKAGES, name, "package.json"), "utf8"));
const tracked = execFileSync("git", ["ls-files", "-z"], { cwd: ROOT, encoding: "utf8", maxBuffer: 1 << 26 })
  .split("\0")
  .filter((p) => p !== "");
const NAME = "@areneon/differential";
/** The composition root's files that may join the core with the bridge (and their tests and scripts). */
// The composition root's joining files, and the native battle backend (ADR-031): it implements the differential core's `BattleBackend`
// and runs its admission ledger and shadow check, so its sources (and the campaign files of the composition root that drive it) name the core. The training-only native-play root (generation, host, run, ledger-delta, probe-route and their tests, a share of a generation with its checks, and the kept records of training games the native engine played wrongly) is listed by exact path.
// So are the comparison of both engines on the real teams of a run, and the count of the games that the native engine would play,
// and what the campaign's `check` command counts and writes about the battles of a run's own model (its result is a record of this core).
const JOINING = /^packages\/(team-dataset\/(src|test|scripts)\/(differential|native-campaign|native-engine-arm)[a-z.-]*\.ts|native-engine-bridge\/(src|test)\/[a-z.-]+\.ts|team-dataset\/test\/throughput\/mb-cli\.test\.ts|team-dataset\/(src|test)\/own-model-check(\.test|\.python\.test)?\.ts|team-dataset\/test\/rows-difference\.python\.test\.ts|team-dataset\/(src\/(engine-comparison|mixed-pool-check|mixed-pool-command)|test\/loop-pool\.test)\.ts|team-dataset\/(src\/native-check-two|test\/native-check-two\.test)\.ts|team-dataset\/(src\/refused-(games|game-cli)|test\/refused-games\.test)\.ts|team-dataset\/(src\/share-(checks|gather)|test\/share-gather\.test|src\/native-(generation|share|seam|host|wave-host|run|ledger-delta|probe-route|probe-known-errors|rows-shadow|check-report)|test\/native-(generation(-ports)?|share(-real|-support)?|wave-generation|wave-replay|wave-e2e|wave-waiting-switch-e2e|run|ledger-delta|probe-route|rows-shadow|probe-wiring|ledger-commit|rescore|loop\.python|loop-cosmetic-forms\.python|service-loop\.python)(\.test)?)\.ts)$/;

describe("the differential core package", () => {
  it("depends on the schema package only", () => {
    expect(Object.keys(pkg("differential").dependencies ?? {})).toEqual(["@areneon/schema"]);
    expect(pkg("differential").devDependencies).toBeUndefined();
  });

  it("imports no engine, bridge, network module or Node built-in but node:crypto", () => {
    for (const file of sources) {
      const code = readFileSync(join(SRC, file), "utf8");
      for (const m of code.matchAll(/^(?:import|export)\s[^;]*?from\s+"([^"]+)";/gms)) {
        const spec = m[1] as string;
        const allowed = spec.startsWith("./") || spec === "node:crypto" || spec === "@areneon/schema/ajv" || spec.startsWith("@areneon/schema/contracts/v1/") || spec.startsWith("@areneon/schema/types/v1/");
        expect(allowed, `${file} imports ${spec}`).toBe(true);
      }
      expect(code, file).not.toMatch(/\brequire\(|\bimport\(|\bfetch\(|process\.|Math\.random/);
    }
  });

  it("holds no floating-point arithmetic", () => {
    for (const file of sources) expect(readFileSync(join(SRC, file), "utf8"), file).not.toMatch(/parseFloat|toFixed|Number\.parseFloat|Math\.(floor|round|ceil|pow|sqrt|log|exp|trunc|fround)|\/ 100\b|\d\.\d/);
  });

  it("is depended on by the composition root and the native engine bridge (ADR-031), never by the Showdown bridge", () => {
    const dependents = readdirSync(PACKAGES).filter((name) => {
      try {
        const p = pkg(name);
        return NAME in { ...p.dependencies, ...p.devDependencies };
      } catch {
        return false;
      }
    });
    expect(dependents).toEqual(["native-engine-bridge", "team-dataset"]);
  });

  it("is imported only by the joining files of the composition root (no evaluation path, no bridge)", () => {
    const imports = new RegExp(`(?:from|import\\(|require\\()\\s*["']${NAME}(/battle)?["']`);
    const importers = tracked.filter((path) => /\.(ts|tsx|js|mjs|cjs)$/.test(path) && !path.startsWith("packages/differential/") && imports.test(readFileSync(join(ROOT, path), "utf8")));
    for (const path of importers) expect(path, path).toMatch(JOINING);
    expect(importers.length).toBeGreaterThan(0);
  });

  it("negative control: the native-play root is allowed by exact path only; an evaluation, progress or search file naming it is flagged", () => {
    for (const ok of ["packages/team-dataset/src/native-check-two.ts", "packages/team-dataset/src/engine-comparison.ts", "packages/team-dataset/src/mixed-pool-check.ts", "packages/team-dataset/src/refused-games.ts", "packages/team-dataset/src/refused-game-cli.ts", "packages/team-dataset/src/native-generation.ts", "packages/team-dataset/src/share-checks.ts", "packages/team-dataset/src/share-gather.ts", "packages/team-dataset/test/share-gather.test.ts", "packages/team-dataset/test/native-share-support.ts", "packages/team-dataset/src/native-share.ts", "packages/team-dataset/src/native-seam.ts", "packages/team-dataset/test/native-share.test.ts", "packages/team-dataset/test/native-share-real.test.ts", "packages/team-dataset/src/native-ledger-delta.ts", "packages/team-dataset/test/native-loop.python.test.ts", "packages/team-dataset/test/native-service-loop.python.test.ts", "packages/team-dataset/test/native-wave-replay.test.ts", "packages/team-dataset/test/native-wave-e2e.test.ts", "packages/team-dataset/test/native-wave-waiting-switch-e2e.test.ts"]) expect(ok).toMatch(JOINING);
    for (const bad of ["packages/team-dataset/src/native-check-two-progress.ts", "packages/showdown-bridge/src/native-check-two.ts", "packages/team-dataset/src/engine-comparison-progress.ts", "packages/team-dataset/src/loop-pool.ts", "packages/team-dataset/src/refused-games-progress.ts", "packages/showdown-bridge/src/refused-games.ts", "packages/team-dataset/src/share-checks-report.ts", "packages/team-dataset/src/share-gather-report.ts", "packages/showdown-bridge/src/share-checks.ts", "packages/team-dataset/src/native-generation-progress.ts", "packages/team-dataset/src/native-run-evaluation.ts", "packages/team-dataset/src/search-native.ts", "packages/team-dataset/scripts/native-host.ts", "packages/showdown-bridge/src/native-host.ts"]) expect(bad).not.toMatch(JOINING);
  });

  it("is named by no image or deployment file", () => {
    const builds = tracked.filter((path) => /(^|\/)(Dockerfile[^/]*|(docker-)?compose[^/]*\.ya?ml|\.?coolify[^/]*|[^/]*\.dockerignore)$/i.test(path));
    expect(builds.length).toBeGreaterThan(0);
    for (const path of builds) {
      const text = readFileSync(join(ROOT, path), "utf8");
      expect(text, path).not.toContain("packages/differential");
      expect(text, path).not.toContain(NAME);
      expect(text, path).not.toContain("team-dataset");
    }
  });
});
