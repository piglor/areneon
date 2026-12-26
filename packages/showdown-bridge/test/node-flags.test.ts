// The test processes run with the flags of `config/node/flags.json`, as training does (`ml/areneon_ml/node_flags.py`), and their threads and children get them too.
import { readFileSync } from "node:fs";
import { Worker } from "node:worker_threads";
import { describe, expect, it } from "vitest";

const { flags } = JSON.parse(readFileSync(new URL("../../../config/node/flags.json", import.meta.url), "utf8")) as { flags: string[] };

describe("the flags Node is started with", () => {
  it("reach this process, and a thread it starts", async () => {
    expect(flags.length).toBeGreaterThan(0);
    expect(process.execArgv).toEqual(expect.arrayContaining(flags));
    const worker = new Worker("require('node:worker_threads').parentPort.postMessage(process.execArgv)", { eval: true });
    const inThread = await new Promise((resolve, reject) => worker.once("message", resolve).once("error", reject));
    expect(inThread).toEqual(expect.arrayContaining(flags));
  });
});
