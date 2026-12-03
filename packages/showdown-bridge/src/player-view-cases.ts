// The PlayerView reference cases (ADR-033 sections 2 and 8, step A1): a mutation corpus built from committed channels,
// the omniscient logs of committed seeded battles, and the verdict of `playerChannel` on each, as the native
// `PlayerView` validator must reproduce it: the rule id (V1 to V4), the index of the first failing line and, for V2
// and V3 only, the message (fixed words; V3's quotes the line). V1 and V4 messages are Ajv's or the JSON parser's text,
// which a Rust validator cannot reproduce word for word, so they are not stored. A test regenerates the cases and
// requires them equal to `fixtures/native-observation/player-view/cases.json`.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { GOLDEN_DIR } from "./golden.ts";
import { loadEngine } from "./engine.ts";
import { loadOpenSheetCorpus } from "./open-sheet-corpus.ts";
import { checkChannel } from "./player-channel.ts";
import { decodeRequest } from "./request.ts";
import { loadRandomCorpus, playRandomBattle } from "./random-corpus.ts";
import type { TeamSheets } from "./team-sheet-binding.ts";

export interface PlayerViewCase {
  id: string;
  regime: TeamSheets;
  /** The log as given to `playerChannel`: any JSON value (V1 cases are not channels). */
  log: unknown;
  expected: { outcome: "ok"; request_hashes: string[] } | { outcome: "refused"; rule: string; line: number | null; message?: string };
}

export const PLAYER_VIEW_CASES_FILE = new URL("../../../fixtures/native-observation/player-view/cases.json", import.meta.url);

const channel = (player: string, lines: string[]): { schema_version: 1; data_class: "synthetic"; player: string; lines: string[] } => ({
  schema_version: 1,
  data_class: "synthetic",
  player,
  lines,
});

/** The verdict of the reference on `log`. */
export function verdict(log: unknown, regime: TeamSheets): PlayerViewCase["expected"] {
  const refusal = checkChannel(log, regime);
  if (refusal === null) {
    const lines = (log as { lines: string[] }).lines;
    return { outcome: "ok", request_hashes: lines.filter((l) => l.startsWith("|request|")).map((l) => decodeRequest(l.slice("|request|".length)).request_hash) };
  }
  const out: PlayerViewCase["expected"] = { outcome: "refused", rule: refusal.rule, line: refusal.line };
  if (refusal.rule === "V2" || refusal.rule === "V3") out.message = refusal.error.message;
  return out;
}

/** The first `|request|` line's index and the index of the last line before the second request: a short, real prefix. */
function prefix(lines: string[]): string[] {
  const requests = lines.flatMap((line, index) => (line.startsWith("|request|") ? [index] : []));
  return lines.slice(0, (requests[1] as number) + 1);
}

/** A defect of the builder: the kept prefix of an omniscient log must give the whole log's verdict. */
const expectSame = (kept: unknown, whole: unknown, what: string): void => {
  assert.deepStrictEqual(kept, whole, `${what}: the kept prefix changes the verdict`);
};

export async function buildPlayerViewCases(): Promise<PlayerViewCase[]> {
  const golden = (player: string): string[] => (JSON.parse(readFileSync(join(GOLDEN_DIR, "channels", `${player}.json`), "utf8")) as { channel: { lines: string[] } }).channel.lines;
  const p1 = prefix(golden("p1"));
  const p2 = prefix(golden("p2"));
  const firstRequest1 = p1.findIndex((l) => l.startsWith("|request|"));
  const request2 = p2.find((l) => l.startsWith("|request|")) as string;
  const mid = Math.floor(p1.length / 2);
  const request = (name: string): Record<string, unknown> => (JSON.parse(readFileSync(join(GOLDEN_DIR, `${name}.request.json`), "utf8")) as { request: Record<string, unknown> }).request;
  const previewRequest = request("preview") as { side: unknown };
  const forceSwitchRequest = request("force-switch");
  const turnRequest = request("turn");
  /** A request line whose JSON text carries `raw` (a member the serialiser would not write) in place of its `maxChosenTeamSize`. */
  const rawRequest = (base: Record<string, unknown>, raw: string): string => {
    const { maxChosenTeamSize: _dropped, ...rest } = base;
    return `|request|${JSON.stringify(rest).replace(/}$/, `,${raw}}`)}`;
  };
  const closed: [string, unknown][] = [
    ["envelope-extra-key", { ...channel("p1", p1), extra: 1 }],
    ["envelope-wrong-version", { ...channel("p1", p1), schema_version: 2 }],
    ["envelope-wrong-player", { ...channel("p1", p1), player: "p3" }],
    ["envelope-lines-not-strings", { ...channel("p1", p1), lines: [...p1, 7] }],
    ["envelope-not-an-object", [1, 2, 3]],
    ["showteam-in-closed-format", channel("p1", [...p1.slice(0, 2), "|showteam|p1|packed", ...p1.slice(2)])],
    ["split-marker", channel("p1", [...p1.slice(0, mid), "|split|p1", ...p1.slice(mid)])],
    ["opponent-exact-hp", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|102/165", ...p1.slice(mid)])],
    ["opponent-exact-hp-b-slot", channel("p1", [...p1.slice(0, mid), "|-heal|p2b: Gengar|120/165 slp", ...p1.slice(mid)])],
    ["opponent-hp-out-of-100-allowed", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|62/100", ...p1.slice(mid)])],
    ["opponent-hp-of-exactly-100-is-not-seen", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|60/100 par", ...p1.slice(mid)])],
    ["own-exact-hp-allowed", channel("p1", [...p1.slice(0, mid), "|-damage|p1a: Venusaur|120/165", ...p1.slice(mid)])],
    ["other-seats-request", channel("p1", [...p1.slice(0, firstRequest1 + 1), request2, ...p1.slice(firstRequest1 + 1)])],
    ["request-not-json", channel("p1", [...p1.slice(0, firstRequest1), "|request|{not json", ...p1.slice(firstRequest1)])],
    ["request-extra-key", channel("p1", [...p1.slice(0, firstRequest1), `|request|${JSON.stringify({ ...(JSON.parse((p1[firstRequest1] as string).slice(9)) as object), bogus: 1 })}`, ...p1.slice(firstRequest1)])],
    ["request-no-phase", channel("p1", ['|request|{"side":{"name":"p1","id":"p1","pokemon":[]}}'])],
    ["two-rules-v3-then-v4", channel("p1", [...p1.slice(0, firstRequest1), "|split|p1", request2, ...p1.slice(firstRequest1)])],
    ["two-rules-v2-and-v3", channel("p1", ["|split|p1", "|showteam|p1|packed"])],
    ["empty-channel", channel("p1", [])],
    ["short-prefix", channel("p1", p1)],
    ["p2-short-prefix", channel("p2", p2)],
    ["p2-sees-p1-exact-hp", channel("p2", [...p2.slice(0, mid), "|-damage|p1a: Venusaur|120/165", ...p2.slice(mid)])],
    ["envelope-version-one-minus-epsilon", { ...channel("p1", p1), schema_version: 0.9999999999999999 }],
    ["request-integer-field-1e-17", channel("p1", [...p1.slice(0, firstRequest1), rawRequest(previewRequest, '"maxChosenTeamSize":1e-17'), ...p1.slice(firstRequest1)])],
    ["request-with-rqid", channel("p1", [...p1.slice(0, firstRequest1), `|request|${JSON.stringify({ ...previewRequest, rqid: 7 })}`, ...p1.slice(firstRequest1)])],
    ["request-wait", channel("p1", [...p1.slice(0, firstRequest1), `|request|${JSON.stringify({ wait: true, side: previewRequest.side })}`, ...p1.slice(firstRequest1)])],
    ["request-force-switch", channel("p1", [...p1.slice(0, firstRequest1), `|request|${JSON.stringify(forceSwitchRequest)}`, ...p1.slice(firstRequest1)])],
    ["request-move", channel("p1", [...p1.slice(0, firstRequest1), `|request|${JSON.stringify(turnRequest)}`, ...p1.slice(firstRequest1)])],
    ["request-two-phases", channel("p1", [...p1.slice(0, firstRequest1), `|request|${JSON.stringify({ ...turnRequest, wait: true })}`, ...p1.slice(firstRequest1)])],
    ["opponent-hp-then-unicode-space", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|10/200\u2003x", ...p1.slice(mid)])],
    ["opponent-hp-then-next-line-space", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|10/200\u0085", ...p1.slice(mid)])],
    ["opponent-hp-1000", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|10/1000", ...p1.slice(mid)])],
    ["opponent-hp-100-with-suffix", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|10/100x", ...p1.slice(mid)])],
    ["opponent-hp-100-then-space", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: Kommo-o|10/100 x", ...p1.slice(mid)])],
    ["own-b-slot-exact-hp-allowed", channel("p1", [...p1.slice(0, mid), "|-damage|p1b: Gengar|50/165", ...p1.slice(mid)])],
    ["p2-sees-p1-b-slot-exact-hp", channel("p2", [...p2.slice(0, mid), "|-damage|p1b: Gengar|50/165", ...p2.slice(mid)])],
    ["non-ascii-nickname", channel("p1", [...p1.slice(0, mid), "|switch|p1a: Pok\u00e9mon \u65e5\u672c \ud83d\ude00|Gengar, L50|165/165", ...p1.slice(mid)])],
    ["non-ascii-opponent-exact-hp", channel("p1", [...p1.slice(0, mid), "|-damage|p2a: \u00dcn\u00ef \ud83d\ude00|102/165", ...p1.slice(mid)])],
    ["chat-line-with-an-opponent-name-and-a-fraction-is-refused", channel("p1", [...p1.slice(0, mid), "|c|p2a: x|1/2 and 3/4", ...p1.slice(mid)])],
  ];
  const cases: PlayerViewCase[] = closed.map(([id, log]) => ({ id, regime: "closed", log, expected: verdict(log, "closed") }));

  // The open regime: a real open-sheet channel, and its mutations.
  const open = loadOpenSheetCorpus()[0] as ReturnType<typeof loadOpenSheetCorpus>[number];
  const o1 = open.channels.p1.lines;
  const upToPreview = o1.slice(0, o1.findIndex((l) => l.startsWith("|request|")) + 1);
  const sheets = upToPreview.flatMap((l, i) => (l.startsWith("|showteam|") ? [i] : []));
  const without = (i: number): string[] => upToPreview.filter((_, j) => j !== i);
  const openCases: [string, unknown, TeamSheets][] = [
    ["open-regime-real-prefix", channel("p1", upToPreview), "open"],
    ["open-regime-real-prefix-in-closed-regime", channel("p1", upToPreview), "closed"],
    ["open-missing-one-sheet", channel("p1", without(sheets[1] as number)), "open"],
    ["open-duplicate-sheet", channel("p1", [...upToPreview.slice(0, (sheets[0] as number) + 1), upToPreview[sheets[0] as number] as string, ...upToPreview.slice((sheets[0] as number) + 1)]), "open"],
    ["open-sheet-after-start", channel("p1", [...upToPreview, "|start", upToPreview[sheets[0] as number] as string]), "open"],
    ["open-sheet-names-no-side", channel("p1", [...upToPreview.slice(0, 1), "|showteam|p9|x", ...upToPreview.slice(1)]), "open"],
  ];
  for (const [id, log, regime] of openCases) cases.push({ id, regime, log, expected: verdict(log, regime) });

  // The omniscient logs of every committed random battle, as both seats would be handed them: both sides' exact values,
  // which no player channel holds. The verdict depends on the lines up to the first refusal (V2 is closed-regime and
  // finds nothing in these logs), so each case keeps the log up to 20 lines past it and the builder requires the verdict
  // of the whole log to equal the kept prefix's.
  const engine = loadEngine();
  for (const battle of loadRandomCorpus()) {
    const { id, seed, actor_seeds, teams } = battle;
    const record = await playRandomBattle(engine, { id, seed, actor_seeds, teams });
    for (const player of ["p1", "p2"]) {
      const full = [...record.omniscient_log];
      const whole = verdict(channel(player, full), "closed");
      // An omniscient log always holds a secret line (the opponent's exact values), so it is always refused.
      const log = channel(player, full.slice(0, (whole as { line: number }).line + 21));
      const kept = verdict(log, "closed");
      expectSame(kept, whole, `${id} ${player}`);
      cases.push({ id: `omniscient-${id}-${player}`, regime: "closed", log, expected: kept });
    }
  }
  return cases;
}
