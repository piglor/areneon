// A thread of a pool that is kept for one caller (`sit`), and a pool between two uses (`rest`).
import { afterEach, describe, expect, it } from "vitest";
import { ThreadPool } from "../src/check-threads.ts";

class PoolError extends Error {
  override name = "PoolError";
}
/** Each thread answers with its own number and what it was told before; `wait:<ms>` takes that long, `stuck` never ends, `die` ends the thread. */
const SERVICE = `data:text/javascript,${encodeURIComponent(
  'import { threadId } from "node:worker_threads"; export const make = () => { let before = ""; return { async close() {}, async answer(task) { const [what, ms] = task.split(":"); if (what === "die") process.exit(0); if (what === "stuck") await new Promise(() => setInterval(() => 0, 1000)); if (ms) await new Promise((r) => setTimeout(r, Number(ms))); const said = { threadId, before }; before = task; return said; } }; };',
)}`;
interface Said {
  threadId: number;
  before: string;
}
const pools: ThreadPool<null, string, Said>[] = [];
const poolOf = (size: number, grace_ms?: number): ThreadPool<null, string, Said> => {
  const pool = new ThreadPool<null, string, Said>(size, null, { module: SERVICE, factory: "make", one: "a thread", all: "threads", error: PoolError }, grace_ms);
  pools.push(pool);
  return pool;
};
afterEach(async () => void (await Promise.all(pools.splice(0).map((pool) => pool.close()))));

describe("a seat", () => {
  it("keeps the thread for its caller's further tasks, and the others' go to other threads until it is left", async () => {
    const pool = poolOf(2);
    const { answer, seat } = await pool.sit("mine");
    const others = await Promise.all(Array.from({ length: 6 }, () => pool.ask("other")));
    expect(others.every(({ threadId }) => threadId !== answer.threadId)).toBe(true);
    expect(await seat.ask("again")).toEqual({ threadId: answer.threadId, before: "mine" });
    seat.leave();
    seat.leave();
    await expect(seat.ask("late")).rejects.toThrow("without its seat");
    const both = await Promise.all([pool.ask("x:50"), pool.ask("y:50")]);
    expect(new Set(both.map(({ threadId }) => threadId)).size).toBe(2);
  });

  it("is waited for when every thread has one, takes one task at a time, and a seat left late takes none from the next caller", async () => {
    const pool = poolOf(1);
    const one = await pool.sit("one");
    const next = pool.sit("two");
    const busy = one.seat.ask("more:30");
    await expect(one.seat.ask("at once")).rejects.toThrow("twice at once");
    await busy;
    one.seat.leave();
    const two = await next;
    expect(two.answer.before).toBe("more:30");
    one.seat.leave();
    expect((await two.seat.ask("still")).before).toBe("two");
  });

  it("ends with the pool: a thread that ends fails who sits and who would", async () => {
    const pool = poolOf(1);
    const { seat } = await pool.sit("one");
    await expect(seat.ask("die")).rejects.toThrow("a thread ended");
    await expect(seat.ask("more")).rejects.toThrow("a thread ended");
    await expect(pool.sit("more")).rejects.toThrow("a thread ended");
    expect(pool.failed).toBe(true);
  });
});

describe("a pool that rests", () => {
  it("refuses what no thread has begun, waits for what one is at, takes the seats back and tells every thread", async () => {
    const pool = poolOf(2);
    const { answer, seat } = await pool.sit("held");
    const running = pool.ask("run:80");
    const waiting = pool.ask("never");
    const refused = expect(waiting).rejects.toThrow("the threads rest");
    await pool.rest("rest");
    await refused;
    expect((await running).threadId).not.toBe(answer.threadId);
    await expect(seat.ask("more")).rejects.toThrow("without its seat");
    seat.leave();
    const both = await Promise.all([pool.ask("a:50"), pool.ask("b:50")]);
    expect(both.map(({ before }) => before)).toEqual(["rest", "rest"]);
    expect(pool.failed).toBe(false);
  });

  it("has nothing to do before the threads are started or after they failed, and fails with a thread that fails or hangs meanwhile", async () => {
    await poolOf(1).rest("rest");
    for (const [task, grace, words] of [["die", 10_000, "a thread ended"], ["stuck", 100, "a thread did not come to rest"]] as const) {
      const pool = poolOf(1, grace);
      await pool.ask("begin");
      const asked = expect(pool.ask(task)).rejects.toThrow(words);
      await pool.rest("rest");
      await asked;
      expect(pool.failed).toBe(true);
      await pool.rest("rest");
    }
  });
});
