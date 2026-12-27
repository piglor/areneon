// Random legal teams for the pinned format, drawn from the pinned engine's learnsets with a seeded generator and kept only if the pinned
// TeamValidator accepts them. About half of the Pokémon that have a Mega Stone hold it. The committed random corpus was drawn this way
// (`scripts/capture-random-corpus.ts`); the sweep over fresh random battles (`test/sweep-random.test.ts`) draws more with other seeds.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Engine, PokemonSet } from "./engine.ts";
import { GOLDEN_DIR, GOLDEN_FORMAT } from "./golden.ts";

interface Named {
  id: string;
  name: string;
}
// The narrow interfaces have no learnsets; this module reads them untyped.
interface RawDex {
  species: {
    get(name: string): { exists: boolean; id: string; name: string; abilities: Record<string, string> };
    getLearnsetData?(id: string): { learnset?: Record<string, unknown> };
  };
  moves: { get(name: string): { name: string } };
  items: { get(name: string): { megaStone?: Record<string, string> } };
}

/**
 * A teams drawer: `team()` draws six legal sets, `next()` is its seeded generator (a mulberry-style step on `seed`). With `distinctSpecies` no
 * species is drawn twice in a team (the committed random corpus does not set it: its draws stay as they were).
 */
export function teamDrawer(engine: Engine, seed: number, distinctSpecies = false): { team(): PokemonSet[]; next(): number } {
  let state = seed;
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), state | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const pick = <T>(items: T[]): T => items[Math.floor(next() * items.length)] as T;
  const data = JSON.parse(readFileSync(join(GOLDEN_DIR, "engine-data.json"), "utf8")) as { species: Named[]; moves: Named[]; items: Named[] };
  const moveIds = new Set(data.moves.map((m) => m.id));
  const format = engine.sim.Dex.formats.get(GOLDEN_FORMAT);
  const dex = engine.sim.Dex.mod(format.mod) as unknown as RawDex;
  const validator = engine.sim.TeamValidator.get(GOLDEN_FORMAT);
  const stones = new Map<string, string[]>();
  for (const item of data.items) {
    for (const base of Object.keys(dex.items.get(item.name).megaStone ?? {})) stones.set(base, [...(stones.get(base) ?? []), item.name]);
  }

  function randomSet(): PokemonSet {
    for (;;) {
      const species = dex.species.get(pick(data.species).name);
      if (!species.exists) continue;
      const learnt = Object.keys(dex.species.getLearnsetData?.(species.id)?.learnset ?? {}).filter((m) => moveIds.has(m));
      if (learnt.length < 4) continue;
      const moves: string[] = [];
      while (moves.length < 4) {
        const move = dex.moves.get(pick(learnt)).name;
        if (!moves.includes(move)) moves.push(move);
      }
      const stone = stones.get(species.name);
      const item = stone && next() < 0.5 ? pick(stone) : pick(data.items).name;
      return {
        name: "",
        species: species.name,
        item,
        ability: pick(Object.values(species.abilities)),
        moves,
        nature: "Serious",
        gender: "",
        evs: { hp: 4, atk: 0, def: 0, spa: 0, spd: 0, spe: 4 },
        ivs: { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 },
        level: 50,
      };
    }
  }

  /** A set whose species is none of `taken`'s (only when `distinctSpecies`). */
  function freshSet(taken: PokemonSet[]): PokemonSet {
    for (;;) {
      const set = randomSet();
      if (!distinctSpecies || !taken.some((t) => t.species === set.species)) return set;
    }
  }

  function team(): PokemonSet[] {
    for (let attempt = 0; attempt < 2000; attempt++) {
      const drawn: PokemonSet[] = [];
      for (let i = 0; i < 6; i++) drawn.push(freshSet(drawn));
      for (let repair = 0; repair < 40; repair++) {
        const problems = validator.validateTeam(drawn);
        if (!problems || problems.length === 0) return drawn;
        // Re-roll every Pokémon a problem names.
        let changed = false;
        drawn.forEach((set, i) => {
          if (problems.some((p) => p.includes(set.species))) {
            drawn[i] = freshSet(drawn.filter((_, j) => j !== i));
            changed = true;
          }
        });
        if (!changed) break;
      }
    }
    throw new Error("no valid random team found");
  }
  return { team, next };
}
