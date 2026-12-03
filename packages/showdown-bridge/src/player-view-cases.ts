// The PlayerView reference cases (ADR-033 sections 2 and 8, step A1): a mutation corpus built from committed channels,
// the omniscient logs of committed seeded battles, and the verdict of `playerChannel` on each, as the native
// `PlayerView` validator must reproduce it: the rule id (V1 to V4), the index of the first failing line and, for V2
// and V3 only, the message (fixed words; V3's quotes the line). V1 and V4 messages are Ajv's or the JSON parser's text,
// which a Rust validator cannot reproduce word for word, so they are not stored. A test regenerates the cases and
// requires them equal to `fixtures/native-observation/player-view/cases.json`.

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
  return lines.slice(0, (requests[1] ?? lines.length - 1) + 1);
}

export async function buildPlayerViewCases(): Promise<PlayerViewCase[]> {
  const golden = (player: string): string[] => (JSON.parse(readFileSync(join(GOLDEN_DIR, "channels", `${player}.json`), "utf8")) as { channel: { lines: string[] } }).channel.lines;
  const p1 = prefix(golden("p1"));
  const p2 = prefix(golden("p2"));
  const firstRequest1 = p1.findIndex((l) => l.startsWith("|request|"));
  const request2 = p2.find((l) => l.startsWith("|request|")) as string;
  const mid = Math.floor(p1.length / 2);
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
    ["chat-line-with-an-opponent-name-and-a-fraction-is-refused", channel("p1", [...p1.slice(0, mid), "|c|p2a: x|1/2 and 3/4", ...p1.slice(mid)])],
  ];
  const cases: PlayerViewCase[] = closed.map(([id, log]) => ({ id, regime: "closed", log, expected: verdict(log, "closed") }));

  // The open regime: a real open-sheet channel, and its mutations.
  const open = loadOpenSheetCorpus()[0];
  if (open === undefined) throw new Error("the open-sheet corpus is empty");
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

  // The omniscient logs of committed seeded battles: both sides' exact values, which no player channel holds.
  const engine = loadEngine(process.env.SHOWDOWN_DIR || undefined);
  for (const battle of loadRandomCorpus().slice(0, 4)) {
    const { id, seed, actor_seeds, teams } = battle;
    const record = await playRandomBattle(engine, { id, seed, actor_seeds, teams });
    const log = channel("p1", [...record.omniscient_log]);
    cases.push({ id: `omniscient-${id}`, regime: "closed", log, expected: verdict(log, "closed") });
  }
  return cases;
}
