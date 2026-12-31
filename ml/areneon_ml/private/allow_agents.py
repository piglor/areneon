"""Allow AI agents to work with the owner's own teams on this computer.

``python -m areneon_ml.private.allow_agents``, in the owner's own terminal. It refuses an agent's
session whatever is allowed already. What it writes is in ``agent_permission.py``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from areneon_ml.private import agent_permission
from areneon_ml.private.owner_session import OwnerSession, OwnerSessionError, assert_owner_session
from areneon_ml.private.private_root import PrivateRootError, write_private_file


def main(argv: Sequence[str] | None = None, *, session: OwnerSession | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m areneon_ml.private.allow_agents",
        description="Allow AI agents to read your own teams and to start runs on them.",
    ).parse_args(argv)
    place = agent_permission.PLACE
    try:
        assert_owner_session(session)
        there = agent_permission.permits(agent_permission.OWN_TEAMS)
        if not there:
            write_private_file(place, agent_permission.NAME, agent_permission.WRITTEN)
    except (OwnerSessionError, PrivateRootError) as error:
        print(f"allow-agents: {error}", file=sys.stderr)
        return 2
    print(
        f"allow-agents: AI agents may {'already ' if there else ''}read your own teams and start "
        "commands and runs on them, in this checkout.\n"
        "What an agent reads becomes part of the chat, so it goes to the company that runs the "
        "AI model.\n"
        f"To take it back: rm {place / agent_permission.NAME}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
