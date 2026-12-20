// A hidden forme (#1757): the engine announces some formes as another species until a reveal (a Greninja-Bond is shown as
// Greninja in Team Preview and in its switch lines). The belief reads the engine's shown-species table from the vocabulary view,
// so a slot shown as a species may hold any prior species shown as it. Here `zetabond` is shown as `zeta`.
import type { UsagePrior } from "@areneon/schema/types/v1/usage-prior.ts";
import { describe, expect, it } from "vitest";
import { BeliefError, type BeliefErrorCode, type BeliefVocabulary, belief, beliefIdentityHash, hiddenSpecies, type OpponentBelief, shownSpeciesHash, shownSpeciesPart, slotSpecies } from "../src/index.ts";
import { ratio } from "../src/ratio.ts";
import { betaFormes, inert, input, prior, vocabulary } from "./support.ts";

type Species = UsagePrior["species"][number];
const p = (num: bigint, den = 1n) => ratio(num, den);
const slot = (b: OpponentBelief, species: string) => b.slots.find((s) => s.species === species)!;
const refusal = (run: () => unknown): BeliefErrorCode => {
  try {
    run();
  } catch (e) {
    if (e instanceof BeliefError) return e.code;
    throw e;
  }
  throw new Error("expected a BeliefError");
};

const SHOWN = { zetabond: "zeta" };
const withBond = prior((pr) => {
  pr.species.push({ id: "zetabond", denominator: 1, formes: [inert("zetabond", "zb", "zm")] });
});
const bondVocabulary = (shown: Record<string, string> = SHOWN): BeliefVocabulary => {
  const v = vocabulary();
  return { ...v, shown_species: shown, roster: [...v.roster, { id: "zetabond", abilities: ["zb"], moves: ["zm1", "zm2", "zm3", "zm4"] }] };
};
const SWITCH = "|switch|p2a: Zet|Zeta, L50, M|100/100";

describe("a slot shown as a species with a hidden forme", () => {
  it("holds the shown species or the hidden one, an equal share each (the prior states no shares between species)", () => {
    const b = belief(input([], { prior: withBond, vocabulary: bondVocabulary() }));
    expect(slot(b, "zeta").formes).toEqual([
      { id: "zeta", mega: false, p: p(1n, 2n) },
      { id: "zetabond", mega: false, p: p(1n, 2n) },
    ]);
    expect(slot(b, "zeta").abilities).toEqual([{ id: "z1", p: p(1n, 2n) }, { id: "zb", p: p(1n, 2n) }]);
  });

  it("negative control: without the table the hidden forme is not admitted", () => {
    const b = belief(input([], { prior: withBond, vocabulary: bondVocabulary({}) }));
    expect(slot(b, "zeta").formes).toEqual([{ id: "zeta", mega: false, p: p(1n) }]);
  });

  it("stays possible when it switches in shown as the base species, and the revealed ability decides it", () => {
    const shown = belief(input([SWITCH], { prior: withBond, vocabulary: bondVocabulary() }));
    expect(slot(shown, "zeta").formes.map((f) => [f.id, f.p])).toEqual([["zeta", p(1n, 2n)], ["zetabond", p(1n, 2n)]]);
    const revealed = belief(input([SWITCH, "|-ability|p2a: Zet|ZB|boost"], { prior: withBond, vocabulary: bondVocabulary() }));
    expect(slot(revealed, "zeta").formes).toEqual([{ id: "zetabond", mega: false, p: p(1n) }]);
    const base = belief(input([SWITCH, "|-ability|p2a: Zet|Z1|boost"], { prior: withBond, vocabulary: bondVocabulary() }));
    expect(slot(base, "zeta").formes).toEqual([{ id: "zeta", mega: false, p: p(1n) }]);
  });
});

describe("the slot's prior entry", () => {
  const beta: Species = { id: "beta", denominator: 4, formes: betaFormes() };
  const hidden: Species = { id: "betabond", denominator: 1, formes: [inert("betabond", "bb", "bm")] };

  it("is the shown species unchanged without a hidden one", () => {
    expect(slotSpecies("beta", beta, [])).toBe(beta);
  });

  it("puts every candidate on lcm(denominators) times the number of candidates, each species an equal share", () => {
    const merged = slotSpecies("beta", beta, [hidden]);
    expect(merged.id).toBe("beta");
    expect(merged.denominator).toBe(8);
    expect(merged.formes.map((f) => [f.id, f.weight])).toEqual([["beta", 3], ["betamega", 1], ["betabond", 4]]);
  });

  it("is the hidden species alone when the prior lacks the shown one", () => {
    const merged = slotSpecies("beta", undefined, [hidden]);
    expect(merged).toMatchObject({ id: "beta", denominator: 1 });
    expect(merged.formes.map((f) => f.id)).toEqual(["betabond"]);
  });

  it("refuses a slot with neither, a forme two candidates share and a scale past the prior's integers", () => {
    expect(refusal(() => slotSpecies("beta", undefined, []))).toBe("species_not_in_prior");
    expect(refusal(() => slotSpecies("beta", beta, [{ ...hidden, formes: [inert("beta", "bb", "bm")] }]))).toBe("forme_not_in_prior");
    const huge: Species = { ...hidden, denominator: 2 ** 52 + 1 };
    expect(refusal(() => slotSpecies("beta", { ...beta, denominator: 2 ** 52 - 1 }, [huge]))).toBe("species_not_in_prior");
  });

  it("groups the prior's hidden species by the species they are shown as", () => {
    const grouped = hiddenSpecies(withBond, { ...SHOWN, alpha: "alpha", nothere: "zeta" });
    expect([...grouped.keys()]).toEqual(["zeta"]);
    expect(grouped.get("zeta")!.map((s) => s.id)).toEqual(["zetabond"]);
  });
});

describe("the belief identity reads the table only where it changes the belief", () => {
  const parts = { prior_hash: "a".repeat(64), belief_config_hash: "b".repeat(64), vocabulary_hash: "c".repeat(64), reader_sha256: "d".repeat(64) };
  const manifest = { showdown_commit: "e".repeat(40), format_id: "f", regulation: "m-d", ruleset_hash: "f".repeat(64), format_rules_hash: "0".repeat(64) };

  it("a prior with no hidden forme keeps today's preimage", () => {
    expect(shownSpeciesHash(prior(), SHOWN)).toBeNull();
    expect(shownSpeciesPart(prior(), SHOWN)).toEqual({});
  });

  it("a prior with one adds the hash of the entries it reads, and the identity moves", () => {
    const part = shownSpeciesPart(withBond, { ...SHOWN, other: "thing" });
    expect(part.shown_species_hash).toBe(shownSpeciesHash(withBond, SHOWN));
    expect(part.shown_species_hash).toMatch(/^[0-9a-f]{64}$/);
    expect(beliefIdentityHash({ ...parts, version_manifest: manifest, ...part })).not.toBe(beliefIdentityHash({ ...parts, version_manifest: manifest }));
    expect(() => beliefIdentityHash({ ...parts, version_manifest: manifest, shown_species_hash: "abc" })).toThrow(RangeError);
  });
});
