// One inference service for two rounds of a run that are in play at once (`--next-round-early`): the later round starts when the last game of the earlier one
// is written, while the earlier one is still checked. The service holds one pair at a time, so the rounds take turns, and a wave is played only on the pair of
// its own round. A round whose checks fail may play once more: it waits for the other round's wave, loads its own pair again, and the other round does the same
// when it is its turn. A reload brings back the same weights, so a round plays the same games whoever had the service before it.
import type { NativeRunHost } from "@areneon/showdown-bridge";
import type { RecordReader } from "./held-record.ts";
import type { WaveEvent, WaveHost } from "./native-wave-host.ts";
import type { WaveRequest } from "./native-wave-request.ts";
import { RunHostError, type RunRingHost } from "./native-wave-run-ring.ts";

type Round = Parameters<NativeRunHost["begin"]>[0];
type Served = { preview: string; battle: string };

/** The `begin` of a run's host whose rounds take turns: each gets a wave host of its own. */
export function roundTurns(host: RunRingHost): NativeRunHost["begin"] {
  let last: Promise<void> = Promise.resolve();
  let loaded: Round | undefined;
  /** Waits for its turn, in the order of the calls; the answer ends it. */
  const turn = async (): Promise<() => void> => {
    const before = last;
    const mine = Promise.withResolvers<undefined>();
    last = mine.promise;
    await before;
    return () => mine.resolve(undefined);
  };
  const load = async (round: Round): Promise<Served> => {
    loaded = undefined; // a reload that fails leaves nobody's pair
    const served = await host.begin(round);
    loaded = round;
    return served;
  };
  const serves = (): boolean => {
    try {
      host.check();
      return true;
    } catch {
      return false;
    }
  };
  return async (round) => {
    const end = await turn();
    let served: Served | undefined;
    try {
      // After a service that was lost in play the run is on Showdown: there is nothing to reload.
      if (!host.lost_in_play) served = await load(round);
    } finally {
      end();
    }
    const handle: WaveHost = {
      ...host.wave,
      async *play(request: WaveRequest, read?: RecordReader): AsyncGenerator<WaveEvent> {
        const done = await turn();
        try {
          // A host that has ended says so itself when it is asked for the wave.
          if (loaded !== round && serves()) {
            const again = await load(round);
            if (again.preview !== served?.preview || again.battle !== served.battle) throw new RunHostError("protocol", "the inference service serves other weights for a round than before");
          }
          yield* host.wave.play(request, read);
        } finally {
          done();
        }
      },
    };
    return served === undefined ? { handle } : { handle, served };
  };
}
