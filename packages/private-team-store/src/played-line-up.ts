// The line-up a battle starts with. The validator may give a Pokemon another forme name than the text has, so a team that is compared as
// written with one that is compared as played can look less alike than it is.

import { type Engine, importPaste, type PrivateTeamRecord, resolveFormat, validateTeam } from "@areneon/showdown-bridge";
import { type LineUp, lineUp } from "@areneon/team-dataset";

/** The line-up of a record of a snapshot, or of any pasted team. */
export function playedLineUps(engine: Engine, formatId: string): (team: Pick<PrivateTeamRecord, "paste">) => LineUp {
  const format = resolveFormat(engine, formatId);
  const { mod } = engine.sim.Dex.formats.get(formatId);
  return ({ paste }) => {
    const sets = importPaste(engine, paste);
    validateTeam(engine, format, sets);
    return lineUp(engine, mod, sets);
  };
}
