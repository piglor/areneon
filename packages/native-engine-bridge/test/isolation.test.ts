// ADR-031 section 1: the native battle backend is for training games only. No evaluation, progress, head-to-head, private-test,
// best-response, search, sealed, A2, replay, team-validation or admission-comparison source imports it (a source scan), and the
// package itself reaches the pinned engine only through the bridge and the differential core.
import { readdirSync, readFileSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const ROOT = fileURLToPath(new URL("../../../", import.meta.url));
const SELF = join(ROOT, "packages/native-engine-bridge");

function files(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const name = entry.name;
    // `.venv` and `__pycache__` are not our source, and another test's Python may write there meanwhile.
    if (["node_modules", ".git", "vendor", ".tmp", "target", ".venv", "__pycache__"].includes(name)) continue;
    const path = join(dir, name);
    if (entry.isDirectory()) files(path, out);
    else if (/\.(ts|mts|cts|js|mjs|py)$/.test(name)) out.push(path);
  }
  return out;
}

describe("the native engine bridge's isolation", () => {
  // scripts/ci_scope.py names the package only to say which changes run the Python tests (it imports nothing).
  const all = files(ROOT).filter((f) => !f.startsWith(SELF) && !f.includes("/test/") && !f.includes("/tests/") && relative(ROOT, f) !== "scripts/ci_scope.py");
  // The campaign and the engine-swap arm are the admission and measurement tools of the backend: the native engine is the subject
  // they compare or time, never an evaluation, progress, search, sealed or A2 path. The native generation host and runner are the training
  // play script's own (ADR-032), reached only from play-generation.ts.
  // `compare-refused-game.ts`: compares both engines over the kept record of one training game that the native engine played wrongly.
  // `own-model-check.ts`: what a difference in the check with the run's own model revokes; the training loop's driver asks for it.
  // `compare-engines-thread.ts`: compares both engines on the real teams a run trains with, before it starts. `mixed-pool-check.ts` and
  // `mixed-pool-command.ts`: count how many games of a run's plan the native engine would play; they ask the router and play nothing.
  const TOOLS = new Set(["packages/team-dataset/scripts/compare-engines-thread.ts", "packages/team-dataset/src/mixed-pool-check.ts", "packages/team-dataset/src/mixed-pool-command.ts", "packages/team-dataset/scripts/compare-refused-game.ts", "packages/team-dataset/src/own-model-check.ts", "packages/team-dataset/src/native-campaign.ts", "packages/team-dataset/src/native-campaign-cli.ts", "packages/team-dataset/src/native-engine-arm-cli.ts", "packages/team-dataset/src/native-generation.ts", "packages/team-dataset/src/native-share.ts", "packages/team-dataset/src/native-unit.ts", "packages/team-dataset/src/native-units.ts", "packages/team-dataset/src/native-seam.ts", "packages/team-dataset/src/share-gather.ts", "packages/team-dataset/src/native-host.ts", "packages/team-dataset/src/native-wave-host.ts", "packages/team-dataset/src/native-run.ts", "packages/team-dataset/src/native-sheet-route.ts"]);
  it("is imported by no shipped source outside its own package but the campaign and the engine-swap arm", () => {
    const importers = all.filter((f) => /native-engine-bridge/.test(readFileSync(f, "utf8"))).map((f) => relative(ROOT, f));
    expect(importers.sort()).toEqual([...TOOLS].sort());
  });
  it("builds a backend that does not judge only in the engine-swap speed arm (judge none never reaches an admission or a differential)", () => {
    const pattern = /judge:\s*["']none["']/;
    const users = all.filter((f) => /\.(ts|mjs|js|py)$/.test(f) && pattern.test(readFileSync(f, "utf8"))).map((f) => relative(ROOT, f));
    expect(users).toEqual(["packages/team-dataset/src/native-engine-arm-cli.ts"]);
    // The scan has teeth.
    expect(pattern.test('nativeBattleBackend(engine, { judge: "none" })')).toBe(true);
    expect(pattern.test("judge: 'none'")).toBe(true);
    expect(pattern.test('judge: "all"')).toBe(false);
  });
  it("imports only the bridge, the differential core and node built-ins", () => {
    for (const file of files(join(SELF, "src"))) {
      const code = readFileSync(file, "utf8");
      for (const m of code.matchAll(/^(?:import|export)\s[^;]*?from\s+"([^"]+)";/gms)) {
        const spec = m[1] as string;
        expect(spec.startsWith("./") || spec.startsWith("node:") || spec === "@areneon/showdown-bridge" || spec === "@areneon/differential" || spec === "@areneon/differential/battle", `${file} imports ${spec}`).toBe(true);
      }
    }
  });
  it("catches an importer (the scan has teeth)", () => {
    expect(/native-engine-bridge/.test('import x from "@areneon/native-engine-bridge";')).toBe(true);
  });
});
