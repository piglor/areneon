import { channelFromFrames } from "@areneon/local-server/harness";
import { ACTIVE_FORMAT, type OwnChoice, type PlayerChannel, type PokemonSet } from "@areneon/showdown-bridge";
import { readFixture } from "../a1-a2-equality.ts";

export interface RecordedQuestion {
  channel: PlayerChannel;
  team: PokemonSet[];
  own_choices: OwnChoice[];
}

/** Every request p1 had to answer in the recorded server battle, each with p1's channel as it stood. */
export function recordedQuestions(): RecordedQuestion[] {
  const fixture = readFixture(`${ACTIVE_FORMAT}/bot-vs-bot-1.json`);
  const { channel } = channelFromFrames(fixture.frames.p1[0] as string[], fixture.room, "p1", "synthetic");
  return channel.lines.flatMap((line, i) =>
    line.startsWith("|request|") && !line.includes('"wait":true')
      ? [{ channel: { ...channel, lines: channel.lines.slice(0, i + 1) } as PlayerChannel, team: structuredClone(fixture.teams.p1), own_choices: [] }]
      : [],
  );
}
