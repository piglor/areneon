// A finished game's record with the list of every forced switch, as the native loop hands it over: the pinned enumerator's own lists, made from the record.
import { decodeRequestShared, enumerateCandidates, type NativeGameRecord, withWaitingSwitches } from "@areneon/showdown-bridge";
import type { OfferedList, RecordWithLists } from "../../src/offered-lists.ts";

const REQUEST = "|request|";

export function withForcedLists(record: NativeGameRecord): RecordWithLists {
  const forced_lists: OfferedList[] = [];
  for (const player of ["p1", "p2"] as const) {
    const choices = record.choices.filter((c) => c.player === player);
    const answered = new Set(choices.map((c) => c.request_seq));
    let request_seq = 0;
    for (const [at, line] of record.channels[player].entries()) {
      if (!line.startsWith(REQUEST)) continue;
      request_seq += 1;
      const asked = decodeRequestShared(line.slice(REQUEST.length));
      if (asked.phase !== "forceSwitch" || !answered.has(request_seq)) continue;
      forced_lists.push({ player, request_seq, offered: enumerateCandidates(withWaitingSwitches(asked, record.channels[player].slice(0, at + 1), choices)).candidates.map((c) => c.choice) });
    }
  }
  return forced_lists.length === 0 ? record : { ...record, forced_lists };
}
