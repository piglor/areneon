// The hand-named test cases of the vendored fork's declared-state layer beside the generated ones: moves stopped before the damage step
// (`cases_blocked_moves.jsonl`) and the ability in force a damage query declares (`cases_declared_ability.jsonl`). Each line holds a query in
// the layer's own form with the answer of the pinned probe, so both files can be made again at any pin (`scripts/native-probe-cases.ts --named`).
import { ACTIVE_FORMAT, type Engine, exportPaste, type MechanicsConfig, NO_ABILITY, nativeCase, type ParsedMechanicsQuery, type PokemonSet, probeBackend, readMechanicsQuery, type RulesSnapshot, type Settled } from "@areneon/showdown-bridge";

export const NAMED_CASES = { "blocked-moves": "cases_blocked_moves.jsonl", "declared-ability": "cases_declared_ability.jsonl" } as const;
export type NamedCases = keyof typeof NAMED_CASES;

const POINTS = { hp: 11, atk: 11, def: 11, spa: 11, spd: 11, spe: 11 };
const FULL = { hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 };
const mon = (species: string, ability: string, moves: string[], item = ""): PokemonSet => ({ name: "", species, item, ability, moves, nature: "Hardy", gender: "", evs: POINTS, ivs: FULL, level: 50 }) as unknown as PokemonSet;

interface Declared {
  ability?: string;
  mega?: boolean;
  status?: string;
}
interface Case {
  id: string;
  user: PokemonSet;
  target: PokemonSet;
  move: string;
  ours?: Declared;
  theirs?: Declared;
  terrain?: string;
}

// Targets a Fighting or Normal move, and an Electric one, has no effect on, and one that all of them reach.
const GHOST = mon("Aegislash", "Stance Change", ["Aerial Ace"]);
const GROUND = mon("Camerupt", "Anger Point", ["Amnesia"]);
const REACHED = mon("Abomasnow", "Snow Warning", ["Aurora Veil"]);

function blockedMoves(): Case[] {
  const kicks: [move: string, name: string, species: string, ability: string, immune: PokemonSet][] = [
    ["axekick", "Axe Kick", "Medicham", "Pure Power", GHOST],
    ["highjumpkick", "High Jump Kick", "Blaziken", "Blaze", GHOST],
    ["supercellslam", "Supercell Slam", "Ampharos", "Plus", GROUND],
  ];
  const kangaskhan = { user: mon("Kangaskhan", "Early Bird", ["Fake Out"], "Kangaskhanite"), move: "fakeout", ours: { mega: true } };
  return [
    ...kicks.flatMap(([move, name, species, ability, immune]) => [
      { id: `crash:${move}:focus-band:no-effect`, user: mon(species, ability, [name], "Focus Band"), target: immune, move },
      { id: `crash:${move}:focus-band:reached`, user: mon(species, ability, [name], "Focus Band"), target: REACHED, move },
      { id: `crash:${move}:other-item:no-effect`, user: mon(species, ability, [name], "Leftovers"), target: immune, move },
    ]),
    { id: "parental-bond:fakeout:no-effect", ...kangaskhan, target: GHOST },
    { id: "parental-bond:fakeout:reached", ...kangaskhan, target: REACHED },
    { id: "parental-bond:fakeout:psychic-terrain", ...kangaskhan, target: REACHED, terrain: "psychicterrain" },
    { id: "crash:highjumpkick:focus-band-ignored:no-effect", user: mon("Lopunny", "Klutz", ["High Jump Kick"], "Focus Band"), target: GHOST, move: "highjumpkick" },
  ];
}

function declaredAbility(): Case[] {
  const garchomp = mon("Garchomp", "Rough Skin", ["Earthquake", "Dragon Claw", "Protect"]);
  const clefable = mon("Clefable", "Magic Guard", ["Protect"]);
  const milotic = mon("Milotic", "Marvel Scale", ["Surf"]);
  const rotom = mon("Rotom", "Levitate", ["Protect"]);
  const burning = mon("Charizard", "Blaze", ["Flamethrower"]);
  const megaX = mon("Charizard", "Blaze", ["Dragon Claw"], "Charizardite X");
  const scizor = mon("Scizor", "Technician", ["Bullet Punch"]);
  const kicker = mon("Medicham", "Pure Power", ["High Jump Kick"], "Focus Band");
  const gengar = mon("Gengar", "Cursed Body", ["Protect"]);
  const none = { ability: NO_ABILITY };
  return [
    { id: "gained:levitate", user: garchomp, target: milotic, move: "earthquake", theirs: { ability: "levitate" } },
    { id: "gained:thickfat", user: burning, target: clefable, move: "flamethrower", theirs: { ability: "thickfat" } },
    { id: "gained:multiscale", user: garchomp, target: clefable, move: "earthquake", theirs: { ability: "multiscale" } },
    { id: "gained:hugepower", user: garchomp, target: clefable, move: "earthquake", ours: { ability: "hugepower" } },
    { id: "gained:adaptability", user: garchomp, target: clefable, move: "earthquake", ours: { ability: "adaptability" } },
    { id: "gained:pixilate", user: mon("Snorlax", "Thick Fat", ["Body Slam"]), target: garchomp, move: "bodyslam", ours: { ability: "pixilate" } },
    { id: "gained:moldbreaker:into-levitate", user: garchomp, target: rotom, move: "earthquake", ours: { ability: "moldbreaker" } },
    { id: "suppressed:levitate", user: garchomp, target: rotom, move: "earthquake", theirs: none },
    { id: "suppressed:thickfat", user: burning, target: mon("Snorlax", "Thick Fat", ["Protect"]), move: "flamethrower", theirs: none },
    { id: "suppressed:multiscale", user: burning, target: mon("Dragonite", "Multiscale", ["Protect"]), move: "flamethrower", theirs: none },
    { id: "suppressed:hugepower", user: mon("Azumarill", "Huge Power", ["Aqua Tail"]), target: clefable, move: "aquatail", ours: none },
    { id: "suppressed:technician", user: scizor, target: clefable, move: "bulletpunch", ours: none },
    { id: "suppressed:moldbreaker:into-levitate", user: mon("Excadrill", "Mold Breaker", ["Earthquake"]), target: rotom, move: "earthquake", ours: none },
    { id: "mega:gained:hugepower", user: megaX, target: garchomp, move: "dragonclaw", ours: { mega: true, ability: "hugepower" } },
    { id: "mega:suppressed", user: megaX, target: garchomp, move: "dragonclaw", ours: { mega: true, ...none } },
    { id: "mega:target:suppressed", user: garchomp, target: mon("Charizard", "Blaze", ["Protect"], "Charizardite Y"), move: "dragonclaw", theirs: { mega: true, ...none } },
    { id: "parental-bond:suppressed", user: mon("Kangaskhan", "Scrappy", ["Fake Out"], "Kangaskhanite"), target: garchomp, move: "fakeout", ours: { mega: true, ...none } },
    { id: "parental-bond:gained", user: garchomp, target: milotic, move: "dragonclaw", ours: { ability: "parentalbond" } },
    // What an ability does on entering has happened already, or never: neither a declared one nor the set's own does it here.
    { id: "no-entry:intimidate", user: garchomp, target: milotic, move: "dragonclaw", theirs: { ability: "intimidate" } },
    { id: "no-entry:drizzle", user: milotic, target: garchomp, move: "surf", ours: { ability: "drizzle" } },
    { id: "own-entry-gone:drizzle", user: mon("Politoed", "Drizzle", ["Surf"]), target: garchomp, move: "surf", ours: none },
    { id: "own-entry-gone:intimidate", user: garchomp, target: mon("Gyarados", "Intimidate", ["Protect"]), move: "dragonclaw", theirs: none },
    { id: "status:gained:guts", user: garchomp, target: clefable, move: "earthquake", ours: { ability: "guts", status: "brn" } },
    { id: "status:suppressed:limber", user: garchomp, target: mon("Ditto", "Limber", ["Transform"]), move: "earthquake", theirs: { ...none, status: "par" } },
    { id: "priority:gained:armortail", user: scizor, target: clefable, move: "bulletpunch", theirs: { ability: "armortail" } },
    { id: "protean:gained", user: garchomp, target: clefable, move: "earthquake", ours: { ability: "protean" } },
    { id: "both:gained", user: garchomp, target: clefable, move: "earthquake", ours: { ability: "hugepower" }, theirs: { ability: "multiscale" } },
    { id: "crash:focus-band:no-effect", user: kicker, target: gengar, move: "highjumpkick" },
    { id: "crash:focus-band:gained:magicguard:no-effect", user: kicker, target: gengar, move: "highjumpkick", ours: { ability: "magicguard" } },
  ];
}

const SIDE = { aurora_veil: false, light_screen: false, reflect: false, tailwind: false };
const ZERO = { atk: 0, def: 0, spa: 0, spd: 0, spe: 0 };

/** The file `which` as the pinned probe answers it now, one case a line. Refused: a case it refuses. */
export function namedCaseLines(context: { engine: Engine; config: MechanicsConfig; snapshot?: RulesSnapshot }, which: NamedCases): string {
  const { engine, ...options } = context;
  const probe = probeBackend(engine, options);
  const combatant = (set: PokemonSet, { ability, mega = false, status = null }: Omit<Declared, "status"> & { status?: string | null } = {}) => ({ set: exportPaste(engine, [set]), boosts: ZERO, status, hp: null, mega, ...(ability === undefined ? {} : { ability }) });
  return (which === "blocked-moves" ? blockedMoves() : declaredAbility())
    .map(({ id, user, target, move, ours, theirs, terrain = null }) => {
      const query: ParsedMechanicsQuery = readMechanicsQuery({ schema_version: 1, data_class: "synthetic", format_id: ACTIVE_FORMAT, query: { kind: "damage", attacker: combatant(user, ours), defender: combatant(target, theirs), move, state: { weather: null, terrain, trick_room: false, sides: [SIDE, SIDE] } } });
      const answer = probe.run([query])[0] as Settled;
      const wire = nativeCase(context, query);
      if (!answer.ok || answer.result.kind === "refused" || wire === null) throw new Error(`${id}: the pinned probe refuses this case`);
      const { kind, ...rest } = answer.result as unknown as { kind: string; answer?: unknown; reason?: string; position?: number | null };
      const expected = kind === "computed" ? { kind, answer: rest.answer } : { kind, reason: rest.reason, position: rest.position ?? null };
      return `${JSON.stringify({ id, sets: wire.sets, query: wire.query, expected })}\n`;
    })
    .join("");
}
