// The committed reference of the native open-regime block at each request is what the TypeScript builder gives today.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

it("fixtures/native-loop/open-blocks.json is what the open builder gives (the script's own check)", () => {
  const script = join(dirname(fileURLToPath(import.meta.url)), "../scripts/native-open-block-ref.ts");
  expect(() => execFileSync(process.execPath, [script, "--check"], { stdio: "pipe" })).not.toThrow();
}, 120_000);
