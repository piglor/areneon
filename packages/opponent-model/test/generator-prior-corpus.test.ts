// The belief under the committed `generator-matched` prior on the committed random-play corpus (#1169). The damage-aware@v2 cost run
// (40 games, this corpus's teams, the committed prior) refused 12 requests with `evidence_has_no_support`. The cause is not an evidence
// class the slot rules mishandle: a Mega Stone held by a Pokemon of another species (a legal set the corpus draws and the generator
// never draws: `generator.json` weighs every stone 0 so a stone appears only with its Mega species) has no mass in that prior, and
// the belief's contract is that a fact outside the prior's support has no world (`belief.test.ts`, "without a residual ..."). This
// test pins that cause exactly and holds everything else sound: at every request of both seats, the opponent's real forme, ability
// and moves are possible, and so is the real item, but for those stones. The generator's own teams are tested in
// `packages/team-dataset/test/generator-belief.test.ts`.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { describe, expect, it } from "vitest";
import { BeliefError, belief } from "../src/index.ts";
import { admits, games, hiding, points } from "./corpus.ts";
import { toId } from "@areneon/public-state";
import { ROOT, realVocabulary } from "./real.ts";

const prior = JSON.parse(readFileSync(join(ROOT, "config", "opponent-model", realVocabulary.format_id, "generator-matched.uniform-v1.a2eddd7d.json"), "utf8")) as UsagePrior;
const stones = new Set(realVocabulary.roster.flatMap((r) => (r.required_item === undefined ? [] : [r.required_item])));
const idOf = (value: string): string | null => (value === "" ? null : value.toLowerCase().replace(/[^a-z0-9]/g, ""));

/** Whether no forme of the species' prior entry gives the item any mass. */
const massless = (species: string, item: string): boolean => {
  const entry = prior.species.find((s) => s.id === species);
  return entry !== undefined && entry.formes.every((f) => !f.items.entries.some((e) => e.id === item && e.weight > 0) && f.items.residual === 0);
};

/**
 * Whether the real set is a stone holder the prior gives no mass in its ability: the generator's teams go through the validator, which
 * leaves a holder of its own species' stone the preview species' first ability (`holder_abilities`, #1167), and the corpus teams hold
 * any ability the species lists. Such a Pokemon has no mass as the Mega forme once its ability is shown, and no world if its stone is.
 */
const holderGap = (set: { species: string; item: string; ability: string } | undefined): boolean => {
  if (set === undefined) return false;
  const item = idOf(set.item);
  const entry = prior.species.find((s) => s.id === toId(set.species));
  const holders = entry?.formes.filter((f) => f.holder_abilities !== undefined && f.items.entries.some((e) => e.id === item)) ?? [];
  return holders.length > 0 && holders.every((f) => !(f.holder_abilities?.entries ?? []).some((e) => e.id === toId(set.ability) && e.weight > 0));
};

const run = () => {
  const refused: { key: string; code: string; slot: number | null; item: string | null; species: string | null; gap: boolean }[] = [];
  const mismatches: string[] = [];
  const holders = new Set<string>();
  let beliefs = 0;
  for (const g of games()) {
    for (const p of points(g)) {
      try {
        const b = belief({ prior, vocabulary: realVocabulary, config: hiding, opponent: p.believed, flags: p.flags });
        beliefs += 1;
        if (p.truth === null) continue;
        if (b.assignments.length === 0) mismatches.push(`${p.game} ${p.seat} ${p.request}: no assignment`);
        for (const a of b.assignments.slice(0, 1)) {
          p.truth.team.forEach((set, i) => {
            const v = admits(a, i, set, p.state.opponent.roster[i]!.mega);
            if (holderGap(set) && v.moves) holders.add(`${p.game} ${p.seat} slot ${i}`);
            else if (!v.forme || v.ability === false || !v.moves) mismatches.push(`${p.game} ${p.seat} ${p.request} slot ${i}: forme/ability/moves`);
            else if (!v.item) {
              const item = idOf(set.item);
              // the only item the belief may miss: another species' Mega Stone the prior gives no mass
              if (item === null || !stones.has(item) || !massless(p.state.opponent.roster[i]!.base_species, item)) mismatches.push(`${p.game} ${p.seat} ${p.request} slot ${i}: item`);
            }
          });
        }
      } catch (e) {
        if (!(e instanceof BeliefError)) throw e;
        const slot = e.slot;
        const mon = slot === null ? null : p.believed.roster[slot]!;
        refused.push({ key: `${p.game} ${p.seat} slot ${slot}`, code: e.code, slot, item: mon?.item ?? null, species: mon?.base_species ?? null, gap: slot !== null && holderGap(p.truth?.team[slot]) });
      }
    }
  }
  return { refused, mismatches, beliefs, holders };
};

describe("the committed generator-matched prior on the committed corpora", () => {
  let memo: ReturnType<typeof run> | undefined;
  const lazy = () => (memo ??= run());

  it("refuses only a Mega Stone on another species (no mass in the prior) and the Illusion twin of the reader", { timeout: 300_000 }, () => {
    const result = lazy();
    const codes = new Set(result.refused.map((r) => r.code));
    expect([...codes].sort()).toEqual(["evidence_has_no_support", "reader_flagged"]);
    // A refusal that names no slot is the evidence of two Pokemon under one shown name (a real Illusion user never unmasked, random/b23):
    // the name-keyed reader merges them, so no single slot explains it. Counted apart; it is no stone case.
    const merged = result.refused.filter((r) => r.code === "evidence_has_no_support" && r.slot === null);
    expect([...new Set(merged.map((r) => r.key))]).toEqual(["random/b23 p2 slot null"]);
    const unsupported = result.refused.filter((r) => r.code === "evidence_has_no_support" && r.slot !== null);
    // each is a revealed stone of a Pokemon that is not its holder, and the belief under a prior with a residual would have support
    for (const r of unsupported) {
      if (r.gap) continue;
      expect(r.item, r.key).not.toBeNull();
      expect(stones.has(r.item as string), r.key).toBe(true);
      expect(massless(r.species as string, r.item as string), r.key).toBe(true);
    }
    // the five slots of the cost run (games 8, 14, 15, 20 and 26 of the random corpus), over every request after the stone is shown, and
    // one more since the prior knows what the validator leaves a stone holder (#1167): b14's Altaria holds its own stone with an ability
    // the validator would not leave it, and shows it
    expect([...new Set(unsupported.filter((r) => r.gap).map((r) => r.key))]).toEqual([]);
    expect([...new Set(unsupported.map((r) => r.key))]).toMatchInlineSnapshot(`
      [
        "random/b09 p1 slot 1",
        "random/b09 p2 slot 2",
        "random/b13 p1 slot 3",
        "random/b19 p1 slot 1",
        "random/b22 p2 slot 0",
        "random/b24 p2 slot 0",
        "random/b25 p1 slot 5",
        "random/b25 p1 slot 2",
      ]
    `);
    // (in all but b24 and b25 the stone was shown when it was taken: by a Trick, a theft or Knock Off)
    // the reader's flag is the Illusion twin of random/b27, read from both seats (the whole game after the twin appears: its phantom roster entry stays)
    expect([...new Set(result.refused.filter((r) => r.code === "reader_flagged").map((r) => r.key.split(" slot")[0]))]).toEqual(["random/b27 p1", "random/b27 p2"]);
  });

  it("holds the real forme, ability and moves possible at every other request, and the real item but for those stones", { timeout: 300_000 }, () => {
    const result = lazy();
    expect(result.mismatches).toEqual([]);
    expect(result.beliefs).toBeGreaterThan(1500);
    // the stone holders of the corpus teams whose ability the validator would not have left them: moves still possible, ability outside the prior's support
    expect(result.holders.size).toBeGreaterThan(0);
  });

  it("the committed floor leaves the closed belief where it was: no marginal of any request moves by 2e-3, and no request that was explained is refused", { timeout: 300_000 }, () => {
    const record = JSON.parse(readFileSync(join(ROOT, "config", "opponent-model", realVocabulary.format_id, "belief.v2.json"), "utf8")) as { support_floor_ppm: number };
    expect(record.support_floor_ppm).toBe(10);
    const floored = { ...hiding, support_floor_ppm: record.support_floor_ppm };
    const share = (r: { num: bigint; den: bigint }): number => Number((r.num * 1_000_000_000n) / r.den) / 1e9;
    let compared = 0;
    let widest = 0;
    for (const g of games({ random: 6 })) {
      for (const p of points(g)) {
        let before: ReturnType<typeof belief>;
        try {
          before = belief({ prior, vocabulary: realVocabulary, config: hiding, opponent: p.believed, flags: p.flags });
        } catch (e) {
          if (!(e instanceof BeliefError)) throw e;
          continue;
        }
        const after = belief({ prior, vocabulary: realVocabulary, config: floored, opponent: p.believed, flags: p.flags });
        before.slots.forEach((s, i) => {
          const t = after.slots[i]!;
          widest = Math.max(widest, Math.abs(share(s.p_brought) - share(t.p_brought)));
          for (const key of ["items", "abilities", "moves", "spreads"] as const) {
            const was = new Map<string | null, number>(s[key].map((m) => [m.id, share(m.p)]));
            for (const m of t[key]) widest = Math.max(widest, Math.abs(share(m.p) - (was.get(m.id) ?? 0)));
          }
        });
        compared += 1;
      }
    }
    expect(compared).toBeGreaterThan(200);
    expect(widest).toBeLessThan(2e-3);
  });
});
