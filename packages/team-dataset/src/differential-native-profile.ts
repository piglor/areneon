// What a fresh corpus of the native probe holds, closed-sheet and open-sheet games apart: the counts a campaign's report states beside the
// ledger (the ledger itself names entities, not sides). Counts of queries only; nothing here decides an admission.
import { type Engine, exportFormTable, type ParsedMechanicsQuery, queryFacts, type TeamSheets } from "@areneon/showdown-bridge";

export interface SheetsProfile {
  battles: number;
  /** Distinct queries the builders issued, the declared-ability ones among them (the native probe never answers those). */
  issued: number;
  declared_ability: number;
  /** The queries the ledger took, and those of them the pinned probe refused (the native refusal must be the same). */
  taken: number;
  refused: number;
  /** Damage queries: a Mega Evolved defender, a defender with a status, and the defenders' distinct items and abilities. */
  mega_defenders: number;
  defenders_with_status: number;
  defender_items: number;
  defender_abilities: number;
  /** Every battle-only form of the format, with the damage queries that have it on each side (zero when never reached). */
  forms: Record<string, { attacker: number; defender: number }>;
}

export interface CorpusProfile {
  report: Record<TeamSheets, SheetsProfile>;
  battle(sheets: TeamSheets, issued: number, declaredAbility: number): void;
  query(sheets: TeamSheets, query: ParsedMechanicsQuery, answered: boolean): void;
}

export function newProfile(engine: Engine, formatId: string): CorpusProfile {
  const facts = queryFacts(engine);
  const toId = (name: string): string => name.toLowerCase().replace(/[^a-z0-9]+/g, "");
  const forms = Object.values(exportFormTable(engine, formatId).battle_formes).flat().map(toId).sort();
  const empty = (): SheetsProfile => ({
    ...{ battles: 0, issued: 0, declared_ability: 0, taken: 0, refused: 0, mega_defenders: 0, defenders_with_status: 0, defender_items: 0, defender_abilities: 0 },
    forms: Object.fromEntries(forms.map((form) => [form, { attacker: 0, defender: 0 }])),
  });
  const report = { closed: empty(), open: empty() };
  const seen = { closed: { items: new Set<string>(), abilities: new Set<string>() }, open: { items: new Set<string>(), abilities: new Set<string>() } };
  return {
    report,
    battle(sheets, issued, declaredAbility) {
      const p = report[sheets];
      p.battles++;
      p.issued += issued;
      p.declared_ability += declaredAbility;
    },
    query(sheets, query, answered) {
      const p = report[sheets];
      p.taken++;
      if (!answered) p.refused++;
      const q = query.query;
      if (q.kind !== "damage") return;
      const { mons } = facts.describe(query);
      (["attacker", "defender"] as const).forEach((side, i) => {
        const form = p.forms[mons[i]?.species as string];
        if (form !== undefined) form[side]++;
      });
      const defender = mons[1] as (typeof mons)[number];
      if (q.defender.mega === true) p.mega_defenders++;
      if (defender.status !== null) p.defenders_with_status++;
      if (defender.item !== null) p.defender_items = seen[sheets].items.add(defender.item).size;
      p.defender_abilities = seen[sheets].abilities.add(defender.ability).size;
    },
  };
}
