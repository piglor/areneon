// The battle-step level's entity and exercising rule (ADR-028 section 5, reviewed; ADR-026 slice F's carrier rule): what a
// compared step holds and what it read, from the trace (the oracle) alone. No list of game content is written here: every id is
// one the trace's teams or log lines name.
//
// Present at step k: every species, ability, item and move of both teams as brought, plus every entity an earlier or this step
// exercised. Exercised at step k (from its omniscient lines): the move of each `|move|` line; the shown species, the ability and
// the item of every Pokemon that acted (`|move|`, `|cant|`: the carrier rule); the species a switch, drag, replace or forme
// change shows; the ability, item, effect, status, weather, field or side condition a line names directly or in a `[from]` tag.
import type { BattleTrace, PokemonSet } from "@areneon/schema/types/v1/battle-trace.ts";
import { SEATS } from "./battle-backend.ts";
import type { FormTable } from "./form-table.ts";

/** Lower case, letters and digits only (how the engine names ids). */
export const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]/g, "");

const IDENT = /^(p[12])[a-c]?: (.+)$/;
const PREFIX = /^(move|ability|item): (.+)$/;

/** `<kind>:<id>` for an effect name: `move: X`, `ability: X` and `item: X` keep their kind, anything else is a volatile. */
function effect(name: string): string | null {
  const m = PREFIX.exec(name.trim());
  const id = toId(m === null ? name : (m[2] as string));
  if (id === "") return null;
  return `${m === null ? "volatile" : m[1]}:${id}`;
}

const setsOf = (trace: Pick<BattleTrace, "teams">): Map<string, PokemonSet> => {
  const out = new Map<string, PokemonSet>();
  for (const seat of SEATS) for (const set of trace.teams[seat]) out.set(`${seat}:${set.name === "" ? set.species : set.name}`, set);
  return out;
};

/** The entities of both teams as brought. */
export function teamEntities(trace: Pick<BattleTrace, "teams">): string[] {
  const out = new Set<string>();
  for (const set of setsOf(trace).values()) {
    out.add(`species:${toId(set.species)}`);
    if (set.ability !== "") out.add(`ability:${toId(set.ability)}`);
    if (set.item !== "") out.add(`item:${toId(set.item)}`);
    for (const move of set.moves) out.add(`move:${toId(move)}`);
  }
  return [...out];
}

const own = <T>(map: Readonly<Record<string, T>>, key: string): T | undefined => (Object.hasOwn(map, key) ? map[key] : undefined);

/** The routing entity that stands for a reach no team bounds: no ledger holds it, so the game is never routed native. */
export const unboundedEntity = (id: string): string => `unbounded:${id}`;

/**
 * The entities a game is routed on: the starting teams' (`teamEntities`) and everything a team can turn into or reach in the
 * battle by the `forms` table, to one fixed point: per set the formes its species reaches (a held item's forme; the battle formes of
 * a species with a forme-changing ability or a forme-changing move; the same again from each forme, so Zygarde reaches Complete and
 * its Mega), what any entity of the game sets by a literal (Simple Beam's Simple), and Struggle, which any battle can reach. An
 * entity whose reach no team bounds (Metronome) adds `unbounded:<id>`, which no ledger admits. Sorted and unique. The ledger's own
 * evidence keeps `teamEntities`.
 */
export function routingEntities(trace: Pick<BattleTrace, "teams">, forms: FormTable): string[] {
  const out = new Set(teamEntities(trace));
  out.add("move:struggle");
  const add = (species: string): void => {
    out.add(`species:${species}`);
    for (const ability of own(forms.abilities, species) ?? []) out.add(`ability:${ability}`);
  };
  const sets = [...setsOf(trace).values()].map((set) => ({ item: toId(set.item), ability: toId(set.ability), species: toId(set.species), changesForme: set.moves.some((move) => forms.move_changers.includes(toId(move))) }));
  for (let size = -1; size !== out.size; ) {
    size = out.size;
    for (const set of sets) {
      const seen = new Set<string>();
      const pending = [{ species: set.species, abilities: [set.ability] }];
      for (let next = pending.pop(); next !== undefined; next = pending.pop()) {
        if (seen.has(next.species)) continue;
        seen.add(next.species);
        const forme = own(own(forms.item_formes, set.item) ?? {}, next.species);
        const changes = set.changesForme || next.abilities.some((a) => forms.changers.includes(a));
        for (const found of [...(forme === undefined ? [] : [forme]), ...(changes ? (own(forms.battle_formes, next.species) ?? []) : [])]) {
          add(found);
          pending.push({ species: found, abilities: own(forms.abilities, found) ?? [] });
        }
      }
    }
    for (const id of [...out]) {
      for (const reached of own(forms.reached, id) ?? []) {
        out.add(reached);
        if (reached.startsWith("species:")) add(reached.slice("species:".length));
      }
      if (forms.unbounded.includes(id)) out.add(unboundedEntity(id));
    }
  }
  return [...out].sort();
}

/** The engine's shown-species table (`fixtures/showdown/<format>/shown-species.json`): species id -> the species id its details print. */
export interface ShownTable {
  shown_as: Readonly<Record<string, string>>;
}

/**
 * Per step of a trace: the sorted entities present and the sorted entities its lines exercised. With the engine's shown-species
 * table, a switch, drag or replace that shows the species the engine prints for the set's own species (a hidden forme: the
 * details print Greninja-Bond as Greninja) shows the set's species, which is what played; without it, the species as shown.
 */
export function stepFacts(trace: Pick<BattleTrace, "teams" | "steps">, table?: ShownTable): { entities: string[]; exercised: string[] }[] {
  const sets = setsOf(trace);
  // The engine names a Pokemon brought with no nickname (or its species as one) by its base species: with the table, such a set of a
  // hidden forme is found by the name the engine prints for it (a nameless Greninja-Bond is "Greninja" in every ident).
  const setOf = (seat: string, name: string): PokemonSet | undefined =>
    sets.get(`${seat}:${name}`) ??
    (table === undefined ? undefined : trace.teams[seat as (typeof SEATS)[number]].find((set) => (set.name === "" || set.name === set.species) && Object.hasOwn(table.shown_as, toId(set.species)) && table.shown_as[toId(set.species)] === toId(name)));
  const shown = new Map<string, string>();
  const present = new Set(teamEntities(trace));
  return trace.steps.map((step) => {
    const exercised = new Set<string>();
    const add = (id: string | null): void => {
      if (id !== null) exercised.add(id);
    };
    const carrier = (ident: string): void => {
      const m = IDENT.exec(ident);
      if (m === null) return;
      const key = `${m[1]}:${m[2]}`;
      const set = setOf(m[1] as string, m[2] as string);
      add(`species:${toId(shown.get(key) ?? set?.species ?? "")}`);
      if (set !== undefined && set.ability !== "") add(`ability:${toId(set.ability)}`);
      if (set !== undefined && set.item !== "") add(`item:${toId(set.item)}`);
    };
    for (const line of step.omniscient) {
      const [type, ...args] = line.slice(1).split("|");
      const arg = (i: number): string => args[i] ?? "";
      switch (type) {
        case "move":
          add(effect(`move: ${arg(1)}`));
          carrier(arg(0));
          break;
        case "cant":
          carrier(arg(0));
          break;
        case "switch":
        case "drag":
        case "replace":
        case "detailschange":
        case "-formechange": {
          const m = IDENT.exec(arg(0));
          const printed = arg(1).split(",")[0] as string;
          const own = m === null ? undefined : setOf(m[1] as string, m[2] as string)?.species;
          const hidden = table !== undefined && own !== undefined && type !== "detailschange" && type !== "-formechange" && Object.hasOwn(table.shown_as, toId(own)) && table.shown_as[toId(own)] === toId(printed);
          const species = hidden ? (own as string) : printed;
          if (m !== null) shown.set(`${m[1]}:${m[2]}`, species);
          add(`species:${toId(species)}`);
          break;
        }
        case "-mega":
          add(effect(`item: ${arg(2)}`));
          break;
        case "-ability":
          add(effect(`ability: ${arg(1)}`));
          break;
        case "-item":
        case "-enditem":
          add(effect(`item: ${arg(1)}`));
          break;
        case "-start":
        case "-end":
        case "-activate":
        case "-singleturn":
        case "-singlemove":
          add(effect(arg(1)));
          break;
        case "-sidestart":
        case "-sideend":
          add(effect(arg(1))?.replace(/^(move|volatile):/, "side:") ?? null);
          break;
        case "-fieldstart":
        case "-fieldend":
          add(effect(arg(0))?.replace(/^(move|volatile):/, "field:") ?? null);
          break;
        case "-weather": {
          const weather = toId(arg(0));
          if (weather !== "" && weather !== "none") add(`weather:${weather}`);
          break;
        }
        case "-status":
        case "-curestatus":
          add(`status:${toId(arg(1))}`);
          break;
      }
      for (const field of args) if (field.startsWith("[from] ")) add(effect(field.slice("[from] ".length)));
    }
    exercised.delete("species:");
    for (const id of exercised) present.add(id);
    return { entities: [...present].sort(), exercised: [...exercised].sort() };
  });
}
