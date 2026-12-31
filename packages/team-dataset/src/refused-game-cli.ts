// The command that plays the kept record of a refused game again on both engines (`scripts/compare-refused-game.ts`) and says where they first differ.
import { readFileSync } from "node:fs";
import type { BattleBackend } from "@areneon/differential/battle";
import { AGENTS_WITH_OWN_TEAMS, assertOwnerSession, type Engine, type OwnerSession } from "@areneon/showdown-bridge";
import { readRefusedGame, RefusedGameError, type RefusedGameRecord, replayRefusedGame } from "./refused-games.ts";

export interface ReplayPorts {
  engine: Engine;
  /** The installed native engine in natural mode, judging every choice, for the format of the record. */
  open: (record: RefusedGameRecord) => BattleBackend;
  /** For tests; the process's own otherwise. */
  session?: OwnerSession;
}

const only = (list: readonly string[], other: readonly string[]): string => list.filter((one) => !other.includes(one)).join("; ");

export async function replayCommand(argv: readonly string[], { engine, open, session }: ReplayPorts): Promise<string> {
  const [file, ...more] = argv;
  if (file === undefined || more.length > 0) throw new RefusedGameError("usage: compare-refused-game.ts <record file>");
  const record = readRefusedGame(readFileSync(file, "utf8"));
  // The output names Pokemon and moves, so a record of real teams is for the owner's own terminal, or an agent they have allowed it.
  if (record.data_class === "private") assertOwnerSession(session, AGENTS_WITH_OWN_TEAMS);
  const lines = [`game ${record.game} of generation ${record.generation}, attempt ${record.attempt}: ${record.cause}`];
  for (const { player, turn, request_seq, native, showdown, choice } of record.at) {
    lines.push(`  ${player}, turn ${turn}, request ${request_seq}: the native engine offered ${native.length} choices, ${showdown === null ? "Showdown did not come to this request" : `Showdown ${showdown.length}`}`);
    if (choice !== undefined) lines.push(`    refused: ${choice}`);
    if (showdown === null) continue;
    const extra = [`only native: ${only(native, showdown)}`, `only Showdown: ${only(showdown, native)}`];
    lines.push(...extra.filter((words) => !words.endsWith(": ")).map((words) => `    ${words}`));
  }
  const found = await replayRefusedGame(engine, record, open(record));
  lines.push(found === null ? "first difference: none: the installed engine plays this game as Showdown does" : `first difference: ${found.kind} at step ${found.step}, ${found.seat ?? "both seats"}: ${found.where}`);
  return lines.join("\n");
}
