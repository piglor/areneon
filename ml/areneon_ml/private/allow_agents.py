"""Allow AI agents to work with the owner's own teams, and to start rented sessions with them.

``python -m areneon_ml.private.allow_agents``, in the owner's own terminal. It says what is allowed
and asks for one yes. An agent runs it with ``--owner-said-yes``, and only after the owner has told
it to in their own words; the program cannot check that. Without the option it refuses an agent's
session. What it writes is in ``agent_permission.py``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence

from areneon_ml.private import agent_permission
from areneon_ml.private.agent_permission import OWN_TEAMS, RENTED_SESSION
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError, assert_owner_session
from areneon_ml.private.private_root import PrivateRootError, write_private_file

WHAT = """\
With your yes, AI agents may do two things from this checkout:

1. Your teams on this computer: read them, and start commands and runs on them.
   What an agent reads becomes part of the chat, so it goes to the company that runs the AI model.
2. Rented sessions (such as Colab): send your training teams to the rented machine, play the run
   there and follow it. This costs money or units. Before each run an agent has to ask you for its
   card, its last round, its number of sessions, its latest end and the most it may cost. The
   program refuses a start without these limits and keeps them in private-data/agent-sessions.
   It cannot check that you were asked.
   The teams are deleted on the machine at the end of each session.

Still yours alone: this permission, going on after a safety stop, and every key.
Your test teams are never sent to such a machine and never trained on.
"""


def main(
    argv: Sequence[str] | None = None,
    *,
    session: OwnerSession | None = None,
    ask: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m areneon_ml.private.allow_agents",
        description="Allow AI agents to work with your own teams and to start rented sessions.",
    )
    parser.add_argument(
        "--owner-said-yes",
        action="store_true",
        help="for an agent whose owner has told it, in their own words, to record this permission",
    )
    told = parser.parse_args(argv).owner_said_yes
    place = agent_permission.PLACE
    try:
        if not told:
            assert_owner_session(session)
        own, rented = (agent_permission.permits(word) for word in (OWN_TEAMS, RENTED_SESSION))
        if own and rented:
            print("allow-agents: both are allowed already.")
        else:
            print(WHAT)
            if not told and ask("Type yes to allow both: ").strip().lower() != "yes":
                print("allow-agents: nothing was changed.")
                return 1
            if own:  # allowed with the first word alone: replaced after the yes
                (place / agent_permission.NAME).unlink()
            write_private_file(place, agent_permission.NAME, agent_permission.WRITTEN)
            print("allow-agents: allowed, in this checkout.")
    except EOFError:
        print("\nallow-agents: nothing was changed.")
        return 1
    except (OwnerSessionError, PrivateRootError) as error:
        print(f"allow-agents: {error}", file=sys.stderr)
        return 2
    print(f"To take it back: rm {place / agent_permission.NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
