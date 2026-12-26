"""The flags every Node process gets that plays games for training or measures them.

They stand in ``config/node/flags.json``, with the reason and when they can go; vitest reads the
same file. They come before the script's name, and Node hands them on to its threads; a script
that starts itself again passes them on (``process.execArgv``).
"""

from __future__ import annotations

import json
from pathlib import Path

_FILE = Path(__file__).resolve().parents[2] / "config/node/flags.json"

NODE_FLAGS: tuple[str, ...] = tuple(json.loads(_FILE.read_text(encoding="utf-8"))["flags"])
