// The committed reference of the native closed-regime block at each request is what the TypeScript belief gives today.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

it("belief-blocks.json, belief-blocks-states.json and trap-scenes.json of fixtures/native-loop are what the belief gives (the script's own check)", () => {
  const script = join(dirname(fileURLToPath(import.meta.url)), "../scripts/native-belief-block-ref.ts");
  expect(() => execFileSync(process.execPath, [script, "--check"], { stdio: "pipe" })).not.toThrow();
}, 300_000);
