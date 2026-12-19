// The committed reference of the native open-sheet builder is what the TypeScript builders give today.
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

it("fixtures/native-loop/open-sheet.json is what the builders give (the script's own check)", () => {
  const script = join(dirname(fileURLToPath(import.meta.url)), "../scripts/native-sheet-ref.ts");
  expect(() => execFileSync(process.execPath, [script, "--check"], { stdio: "pipe" })).not.toThrow();
}, 120_000);
