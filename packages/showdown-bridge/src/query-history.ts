// Whether a mechanics query declares history. Kept apart from `mechanics-query.ts`, which is a damage-kernel input (its bytes are
// frozen with the kernel's admission ledger), and from the native-probe files, which the differential probe must not import.
import type { MechanicsQuery } from "./mechanics-query.ts";

type Kind = MechanicsQuery["query"];

/** Whether a query carries a history block (any fact the declared history declares), which the native layer does not implement. */
export function hasHistory(query: Kind): boolean {
  if (query.kind === "stats") return false;
  if (query.history !== undefined) return true;
  if (query.kind === "damage") return query.attacker.history !== undefined || query.defender.history !== undefined;
  if (query.kind === "speed_order") return query.sides.some((side) => side.some((c) => c.history !== undefined));
  // A kind the layer never answers (`move_outcome`) is no history block: the caller abstains on its kind.
  return false;
}

/** Whether a query declares an ability in force that its set does not give, which the native layer does not implement and no admission corpus holds. */
export function declaresAbility(query: Kind): boolean {
  if (query.kind === "stats") return false;
  const declared = query.kind === "damage" ? [query.attacker, query.defender] : query.sides.flat();
  return declared.some((combatant) => combatant.ability !== undefined);
}

/** Whether a query asks for the damage after the steps the hit loop runs before it. */
export const asksHitSteps = (query: Kind): boolean => query.kind === "damage" && query.hit_steps === true;
