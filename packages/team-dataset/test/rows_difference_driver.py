"""The training loop's side of ``rows-difference.python.test.ts``: the real driver, whose third
generation is the real attempt machine over Node, with a damage row planted wrong.

It plays two generations natively, the third (which Node halts) and a fourth, and prints what the
run then holds and what the adoption gate says of each pair.
"""

import json
import subprocess
from pathlib import Path
from typing import Any

from areneon_ml.checkpoint.binding import ADOPTION_NAME
from areneon_ml.loop import layout
from areneon_ml.loop.adoption import adoption_answer, export_run
from areneon_ml.loop.backend_events import read_run_log
from areneon_ml.loop.play import PlayRequest
from own_model_check_driver import REPO, Player, start, stdin_setup

#: The generation whose native attempt has the wrong row.
PLANTED = 3


class RowsDiffer(Player):
    def _report(self, request: PlayRequest, native: Any, games: int) -> None:
        # The attempt that commits this generation plays on Showdown: no game of it is native.
        planted = request.generation == PLANTED
        super()._report(request, native, 0 if planted else games)
        if planted:
            script = REPO / "packages/team-dataset/test/support/rows-difference-generation.ts"
            paths = [str(native.state_path), str(request.generation), str(native.summary_path)]
            subprocess.run([self.setup.node, str(script), *paths], check=True)


def main() -> None:
    _, setup = stdin_setup()
    start(setup, 4, RowsDiffer)
    generations = range(1, 5)

    def league(generation: int) -> Any:
        path: Path = layout.generation_dir(setup.run, generation) / "league-run.json"
        return layout.read_json(path)["native"]["native_games"]

    # A copy of the run is made all the same, and says that it is no evidence.
    export_run(setup.run, setup.directory / "export", mark_refused=True)
    exported = json.loads((setup.directory / "export" / ADOPTION_NAME).read_bytes())
    print(
        json.dumps(
            {
                "exported": [exported["adoptable"], exported["not_for_adoption"]],
                "events": read_run_log(setup.run),
                "native_games": [league(g) for g in generations],
                "reasons": [adoption_answer(setup.run, g)["reasons"] for g in range(5)],
                "last_state": layout.read_json(setup.directory / "state-4.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
