// Giving out a share, and giving it out again. A machine that vanishes is not a failure: its share is played again, natively, in the same attempt, because
// otherwise the loss of machines would change the games. A record is stored before a share is given out, so whoever takes the run over goes on with the count.
// After the last loss that is allowed the run stops: either the machines are too unreliable, or the share itself takes them down.
import type { ShareOrder } from "@areneon/showdown-bridge";

/** The generation cannot go on by itself: somebody looks first. */
export class ShareStopError extends Error {
  override name = "ShareStopError";
}

/** The losses of one share in one attempt at which the run stops. */
export const MAX_SHARE_LOSSES = 5;

/** `first`: never given out before; `lost`: the machine that had it vanished; `late`: it takes much longer than the others. */
export type IssueReason = "first" | "lost" | "late";
export interface ShareIssue {
  generation: number;
  attempt: number;
  share: number;
  /** The place of the record among the share's, from 0. */
  n: number;
  reason: IssueReason;
}
export interface IssueStore {
  /** The share's records, in their places. */
  read(of: Pick<ShareIssue, "generation" | "attempt" | "share">): Promise<readonly ShareIssue[]>;
  /** Stores a record where its place is empty; false when it is taken. */
  add(issue: ShareIssue): Promise<boolean>;
}

/** Stores that a share is given out, before it is. Throws a `ShareStopError` at the fifth loss; only losses count. */
export async function issueShare(store: IssueStore, order: Pick<ShareOrder, "generation" | "attempt">, share: number, reason: Exclude<IssueReason, "first">): Promise<ShareIssue> {
  const of = { generation: order.generation, attempt: order.attempt, share };
  const records = await store.read(of);
  const issue: ShareIssue = { ...of, n: records.length, reason: records.length === 0 ? "first" : reason };
  const stored = await store.add(issue);
  if (!stored) throw new ShareIssueTakenError();
  const losses = [...records, issue].filter((one) => one.reason === "lost").length;
  if (losses >= MAX_SHARE_LOSSES) throw new ShareStopError(`a share was lost ${MAX_SHARE_LOSSES} times in one attempt`);
  return issue;
}

/** Another machine gave the share out at the same moment. */
export class ShareIssueTakenError extends Error {
  override name = "ShareIssueTakenError";
  constructor() {
    super("the share was given out by another machine at the same moment");
  }
}
