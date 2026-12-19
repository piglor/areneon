// The committed reference of the native belief's field marginals, move model and Item Clause joint is what the TypeScript gives today.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

it("fixtures/native-loop/belief-fields.json is what the opponent model gives (the script's own check)", () => {
  const script = join(dirname(fileURLToPath(import.meta.url)), "../scripts/native-belief-fields-ref.ts");
  expect(() => execFileSync(process.execPath, [script, "--check"], { stdio: "pipe" })).not.toThrow();
}, 120_000);
