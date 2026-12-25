// When the results of a battle campaign may be uploaded, if it is one that is ended every hour and goes on after a pause.
//
// On a machine that may vanish the campaign's command is ended every hour, waits 300 seconds and is started again
// (`docs/rented-run.md`). An upload holds the campaign's lock, and a start that finds it held ends the whole loop. So an upload
// begins only early in the pause and is cut off well before its end, both counted from when the campaign wrote its list,
// however late the upload began. When the pause is over and nobody went on, there is no loop, and the upload may take its time.

import { existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { type ObjectStore, ObjectStoreError } from "@areneon/object-store";
import { campaignState } from "./run-archive-campaign.ts";

/** Counted from the campaign's end; its pause is 300 seconds. */
const BEGIN_WITHIN_MS = 150_000;
const CUT_OFF_MS = 240_000;
const PAUSE_IS_OVER_MS = 360_000;

/** Until when the campaign in `at` may be uploaded, in the clock's milliseconds; Infinity for no limit, null for not now. */
export function uploadUntil(at: string): number | null {
  const list = join(at, "files.json");
  if (!existsSync(list) || campaignState(at) !== "stopped") return Infinity;
  const end = statSync(list).mtimeMs;
  const quiet = Date.now() - end;
  if (quiet >= PAUSE_IS_OVER_MS) return Infinity;
  return quiet <= BEGIN_WITHIN_MS ? end + CUT_OFF_MS : null;
}

/** The store until that time: then whatever is under way is given up, and nothing new begins. */
export function storeUntil(store: ObjectStore, until: number): ObjectStore {
  if (until === Infinity) return store;
  const within =
    <A extends unknown[], T>(action: (...args: A) => Promise<T>) =>
    async (...args: A): Promise<T> => {
      const left = until - Date.now();
      if (left <= 0) throw new ObjectStoreError("unavailable");
      let timer: NodeJS.Timeout | undefined;
      const over = new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new ObjectStoreError("unavailable")), left);
      });
      try {
        return await Promise.race([action(...args), over]);
      } finally {
        clearTimeout(timer);
      }
    };
  return {
    putIfAbsent: within((key: string, body: Uint8Array) => store.putIfAbsent(key, body)),
    get: within((key: string) => store.get(key)),
    head: within((key: string) => store.head(key)),
    list: within((prefix: string) => store.list(prefix)),
    overwriteCurrent: within((body: Uint8Array) => store.overwriteCurrent(body)),
  };
}
