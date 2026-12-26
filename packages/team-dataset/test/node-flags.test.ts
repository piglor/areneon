// The test processes run with the flags of `config/node/flags.json`, as training does (`ml/areneon_ml/node_flags.py`), and their threads and children get them too.
import { Worker } from "node:worker_threads";
import { describe, expect, it } from "vitest";
import { NODE_FLAGS } from "../src/node-flags.ts";

describe("the flags Node is started with", () => {
  it("reach this process, and a thread it starts", async () => {
    expect(NODE_FLAGS.length).toBeGreaterThan(0);
    expect(process.execArgv).toEqual(expect.arrayContaining([...NODE_FLAGS]));
    const worker = new Worker("require('node:worker_threads').parentPort.postMessage(process.execArgv)", { eval: true });
    const inThread = await new Promise((resolve, reject) => worker.once("message", resolve).once("error", reject));
    expect(inThread).toEqual(expect.arrayContaining([...NODE_FLAGS]));
  });
});
