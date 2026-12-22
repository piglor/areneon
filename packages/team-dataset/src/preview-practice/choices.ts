// The eight Team Preview choices of one decision: the network's most likely groups and random other groups. A GROUP is a pair of leads
// and a back pair, whatever the order inside each, so there are 90. Pure: the network's prior and the decision's stream are the inputs.

import { digest, PracticeError } from "./design.ts";

export interface PreviewChoice {
  /** Positions in our own team, leads first, as in `team 1234`. */
  readonly order: string;
  readonly source: "network" | "random";
  /** The network's probability of the whole group, in parts per million. */
  readonly prior_ppm: number;
}

/** The group of an order such as `2135`: `12|35`. */
export const groupOf = (order: string): string => `${[...order.slice(0, 2)].sort().join("")}|${[...order.slice(2)].sort().join("")}`;

const before = (a: string, b: string): number => (a < b ? -1 : 1);

const swapLeads = (order: string): string => `${order[1]}${order[0]}${order.slice(2)}`;

/**
 * `prior` holds every order of four out of six with its probability (ppm). A group is played with its more likely lead order, and
 * within that with the more likely back order. With `leads` "drawn", the random groups are played in a lead order the stream draws.
 */
export function pickChoices(prior: ReadonlyMap<string, number>, stream: Uint8Array, network: number, random: number, leads: "likely" | "drawn" = "likely"): PreviewChoice[] {
  const groups = new Map<string, Map<string, number>>();
  for (const [order, ppm] of prior) {
    if (!/^([1-6])(?!\1)([1-6])(?!\1|\2)([1-6])(?!\1|\2|\3)[1-6]$/.test(order)) throw new PracticeError(`${order} is not an order of four out of six`);
    const group = groups.get(groupOf(order)) ?? new Map<string, number>();
    groups.set(groupOf(order), group.set(order, ppm));
  }
  if (prior.size !== 360 || groups.size !== 90) throw new PracticeError(`the prior holds ${prior.size} orders, not 360`);
  const ranked = [...groups]
    .map(([key, orders]) => {
      const mass = (order: string): number => [...orders].reduce((sum, [o, ppm]) => (o.startsWith(order.slice(0, 2)) ? sum + ppm : sum), 0);
      const best = [...orders].sort(([a, x], [b, y]) => mass(b) - mass(a) || y - x || before(a, b))[0] as [string, number];
      return { key, order: best[0], prior_ppm: [...orders.values()].reduce((sum, ppm) => sum + ppm, 0) };
    })
    .sort((a, b) => b.prior_ppm - a.prior_ppm || before(a.key, b.key));
  const draw = (key: string): string => digest({ stream: Buffer.from(stream).toString("hex"), group: key, purpose: "random-choice" });
  const others = ranked.slice(network).sort((a, b) => before(draw(a.key), draw(b.key)));
  const played = (entry: (typeof ranked)[number]): (typeof ranked)[number] =>
    leads === "drawn" && Number.parseInt(digest({ draw: draw(entry.key), purpose: "lead-order" }).slice(0, 2), 16) % 2 === 1 ? { ...entry, order: swapLeads(entry.order) } : entry;
  const as = (source: PreviewChoice["source"]) => ({ order, prior_ppm }: (typeof ranked)[number]): PreviewChoice => ({ order, source, prior_ppm });
  return [...ranked.slice(0, network).map(as("network")), ...others.slice(0, random).map(played).map(as("random"))];
}
