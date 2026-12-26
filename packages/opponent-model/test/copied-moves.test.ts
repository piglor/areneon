// A foe that fainted while it was transformed: the moves it used from the copied list stay out of its set, in the belief and in the block
// made of it, under both committed belief configs (production uses v2). The battle is committed (synthetic teams).
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { interpretChannel, type PublicSide, setFactsSide } from "@areneon/public-state";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { describe, expect, it } from "vitest";
import { type BeliefInput, belief, opponentSheet } from "../src/index.ts";
import { DIR, ROOT, realVocabulary } from "./real.ts";

const read = <T>(...path: string[]): T => JSON.parse(readFileSync(join(...path), "utf8")) as T;
const battle = { player: "p1" as const, lines: read<{ channels: { p1: { lines: string[] } } }>(ROOT, "fixtures", "held-facts", "copied-moves-battle.json").channels.p1.lines };
const configs = join(ROOT, "config", "opponent-model", DIR.split("/").at(-1) as string);
const prior = read<UsagePrior>(configs, "generator-matched.mixture-r-v1.a2eddd7d.json");
const requests = battle.lines.flatMap((line, index) => (line.startsWith("|request|{") ? [index] : []));

describe.each(["belief.v1.json", "belief.v2.json"])("the moves of a transformed foe, %s", (name) => {
  const config = read<BeliefInput["config"]>(configs, name);
  const ditto = (at: number, set: (lines: string[], opponent: PublicSide) => PublicSide) => {
    const lines = battle.lines.slice(0, at + 1);
    const run = interpretChannel(battle.player, lines);
    const opponent = set(lines, (run.frames.at(-1) as { state: { opponent: PublicSide } }).state.opponent);
    const sheet = opponentSheet(belief({ prior, vocabulary: realVocabulary, config, opponent, flags: run.flags }), opponent, "d".repeat(64));
    return sheet.slots.find((slot) => slot.species === "ditto")?.moves.slots_known;
  };

  it("are never known moves of its set, at any request", () => {
    expect(requests.length).toBeGreaterThan(3);
    for (const at of requests) expect(ditto(at, (lines, opponent) => setFactsSide(battle.player, lines, opponent)), `line ${at}`).toBe(0);
  });

  it("the reader's own list, which keeps them once it has fainted, would count one (control)", () => {
    expect(ditto(requests.at(-1) as number, (_, opponent) => ({ ...opponent, set_facts: "held-facts/1" }))).toBe(1);
  });
});
