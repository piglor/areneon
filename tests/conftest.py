"""For every test, and every process one starts."""

import os

from areneon_ml.private.agent_permission import IGNORE

# The owner's permission for agents that may lie in this checkout is not what a test is about.
os.environ[IGNORE] = "1"
