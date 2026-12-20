// The committed reference of the native belief's arithmetic is what the TypeScript `Ratio` gives today.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

it("fixtures/native-loop/belief-ratio.json is what the arithmetic gives (the script's own check)", () => {
  const script = join(dirname(fileURLToPath(import.meta.url)), "../scripts/native-belief-ratio-ref.ts");
  expect(() => execFileSync(process.execPath, [script, "--check"], { stdio: "pipe" })).not.toThrow();
}, 120_000);
