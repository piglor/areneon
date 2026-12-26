// The exchange of a running generation as a local directory: the orders, the records of who was given a share, the finished shares and the failed ones. It is the
// one place where a launcher and the play units it started meet. Each record is written once, whole, and only where nothing is stored; what is there wins.
//
//   orders/<generation>/<attempt>.json                          the share order
//   issues/<generation>/<attempt>/<share>/<n>.json              the n-th time the share was given out
//   shares/<generation>/<attempt>/<share>/<n>/files/            the files of that copy, and beside them, written last:
//   shares/<generation>/<attempt>/<share>/<n>/manifest.json
//   failed/<generation>/<attempt>/<share>.json                  the share failed, for good
//   replays/<generation>/<attempt>/<share>/<n>.json             games replayed for the shadow after their share was finished
import { existsSync, linkSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { jcs, type Json, readShareFailure, readShareManifest, readShareOrder, type ShareFailure, type ShareManifest, type ShareOrder } from "@areneon/showdown-bridge";
import type { ShadowReplay } from "./native-share.ts";
import { sameShare } from "./share-checks.ts";
import { type IssueStore, type ShareIssue, ShareStopError } from "./share-issues.ts";

type Attempt = Pick<ShareOrder, "generation" | "attempt">;
/** One time a share was given out. */
export type Copy = Attempt & { share: number; n: number };

export interface ShareExchange {
  /** Stores the order where the attempt has none and hands back the stored one. */
  order(proposed: ShareOrder): ShareOrder;
  issues: IssueStore;
  /** Where the files of a copy go. Its parent is there afterwards, the directory itself is the player's to make. */
  files(copy: Copy): string;
  /** Stores the manifest of a copy whose files are all there: from now on the share is finished. */
  finish(copy: Copy, manifest: ShareManifest): void;
  /** Stores that a share failed; the first failure stays. */
  fail(failure: ShareFailure): void;
  failures(generation: number): ShareFailure[];
  /** Whether the share needs nobody any more: it has a finished copy or has failed. */
  settled(of: Attempt, share: number): boolean;
  /** One finished copy of each share. Two copies that differ in what they must have in common stop the run. */
  finished(order: ShareOrder): Map<number, { manifest: unknown; dir: string }>;
  replayed(copy: Copy, replays: readonly ShadowReplay[]): void;
  replays(copy: Copy): ShadowReplay[] | undefined;
}

const read = (path: string): unknown => JSON.parse(readFileSync(path, "utf8"));
const namesIn = (dir: string): string[] => (existsSync(dir) ? readdirSync(dir).filter((name) => !name.endsWith(".partial")) : []);
const numbersIn = (dir: string): number[] => namesIn(dir).map((name) => Number(name.replace(/\.json$/, ""))).sort((a, b) => a - b);

/** Writes a record whole, only where nothing is stored; false when something is. */
function store(path: string, value: unknown): boolean {
  mkdirSync(dirname(path), { recursive: true });
  const partial = `${path}.${process.pid}.partial`;
  rmSync(partial, { force: true }); // a killed writer's: it can be the stored record under a second name
  writeFileSync(partial, `${jcs(value as Json)}\n`, { flush: true });
  try {
    linkSync(partial, path);
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
    return false;
  } finally {
    rmSync(partial);
  }
}

export function localExchange(root: string): ShareExchange {
  const at = (kind: string, { generation, attempt }: Attempt, ...rest: (string | number)[]): string => join(root, kind, String(generation), String(attempt), ...rest.map(String));
  const manifestOf = (copy: Copy): string => at("shares", copy, copy.share, copy.n, "manifest.json");
  const files = (copy: Copy): string => at("shares", copy, copy.share, copy.n, "files");
  // One for each rule: a share that differed in the shadow can also fail at a tensor when it is replayed, and that asks for more.
  const failedDir = (of: Attempt, share: number): string => at("failed", of, share);
  const issueDir = (of: Attempt & { share: number }): string => at("issues", of, of.share);
  /** The copies of a share that are finished, in the order they were given out. */
  const copies = (of: Attempt, share: number): Copy[] =>
    numbersIn(at("shares", of, share)).map((n) => ({ generation: of.generation, attempt: of.attempt, share, n })).filter((copy) => existsSync(manifestOf(copy)));
  return {
    order(proposed) {
      const path = join(root, "orders", String(proposed.generation), `${proposed.attempt}.json`);
      store(path, proposed);
      return readShareOrder(read(path));
    },
    issues: {
      read: (of) => Promise.resolve(numbersIn(issueDir(of)).map((n) => read(join(issueDir(of), `${n}.json`)) as ShareIssue)),
      add: (issue) => Promise.resolve(store(join(issueDir(issue), `${issue.n}.json`), issue)),
    },
    files(copy) {
      const dir = files(copy);
      mkdirSync(dirname(dir), { recursive: true });
      return dir;
    },
    finish(copy, manifest) {
      if (!store(manifestOf(copy), manifest)) throw new ShareStopError("a copy of a share was finished twice");
    },
    fail: (failure) => void store(join(failedDir(failure, failure.share), `${failure.rule}.json`), failure),
    failures: (generation) =>
      numbersIn(join(root, "failed", String(generation))).flatMap((attempt) => numbersIn(at("failed", { generation, attempt })).flatMap((share) => {
        const dir = failedDir({ generation, attempt }, share);
        return namesIn(dir).sort().map((name) => readShareFailure(read(join(dir, name))));
      })),
    settled: (of, share) => namesIn(failedDir(of, share)).length > 0 || copies(of, share).length > 0,
    finished(order) {
      const found = new Map<number, { manifest: unknown; dir: string }>();
      for (let share = 0; share < order.shares; share++) {
        const [first, ...others] = copies(order, share);
        if (first === undefined) continue;
        const manifest = readShareManifest(read(manifestOf(first)));
        if (others.some((copy) => !sameShare(manifest, readShareManifest(read(manifestOf(copy)))))) throw new ShareStopError("two copies of a share differ");
        found.set(share, { manifest, dir: files(first) });
      }
      return found;
    },
    replayed: (copy, replays) => void store(at("replays", copy, copy.share, `${copy.n}.json`), replays),
    replays(copy) {
      const path = at("replays", copy, copy.share, `${copy.n}.json`);
      return existsSync(path) ? (read(path) as ShadowReplay[]) : undefined;
    },
  };
}
