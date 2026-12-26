"""Run one command with the credentials of a file in its environment (standard library only).

  .venv/bin/python -m scripts.with_credentials FILE COMMAND [ARGUMENT ...]

The file holds one `NAME='value'` to a line; empty lines and lines that begin with `#` are allowed. The names are those of
the object store's client. Nobody but its owner may read it. Anything else is refused before the
command starts, and the message names the rule and the line's number, never what the line holds. A shell or systemd would
print a line it cannot read, a key with it.

The program becomes the command, so its process number, signals and exit code are the command's. Exit code 2: refused.
"""

# ruff: noqa: E501  (rule messages read better unwrapped)
from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NoReturn

NAMES = frozenset(
    (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_ENDPOINT_URL",
        "AWS_DEFAULT_REGION",
    )
)
#: No quote, backslash, dollar sign, space or control character: no shell reads such a value in another way.
VALUE = r"[A-Za-z0-9+/=_.:~%@,-]+"
LINE = re.compile(rf"([A-Z_]+)=(?:'({VALUE})'|\"({VALUE})\"|({VALUE}))")


class Refused(Exception):
    """The file is not one to use; the message states the rule and never a value."""


def credentials(path: Path) -> dict[str, str]:
    """The names and values of a credential file."""
    try:
        mode = path.stat().st_mode
        text = path.read_bytes().decode("latin-1")
    except OSError:
        raise Refused(f"the credential file is not there or cannot be read: {path}") from None
    if mode & 0o077:
        raise Refused(f"others can read the credential file: chmod 600 {path}")
    found: dict[str, str] = {}
    for number, line in enumerate(text.split("\n"), start=1):
        if line.strip() == "" or line.startswith("#"):
            continue
        where = f"line {number} of {path}"
        if line.endswith("\r"):
            raise Refused(f"{where} has a Windows line ending: write the file on this machine")
        if line.startswith("export "):
            raise Refused(f"{where} begins with `export`: write only NAME='value'")
        match = LINE.fullmatch(line)
        if match is None:
            raise Refused(f"{where} is not one NAME='value' alone on its line, without spaces")
        name, *values = match.groups()
        if name not in NAMES:
            raise Refused(f"{where} sets another name than {', '.join(sorted(NAMES))}")
        if name in found:
            raise Refused(f"{where} sets a name a second time")
        found[name] = next(value for value in values if value is not None)
    if missing := NAMES - {"AWS_SESSION_TOKEN"} - found.keys():
        raise Refused(f"{path} does not set {', '.join(sorted(missing))}")
    return found


def become(argv: Sequence[str], env: Mapping[str, str]) -> NoReturn:
    os.execvpe(argv[0], list(argv), dict(env))


def main(
    argv: Sequence[str] | None = None,
    *,
    start: Callable[[Sequence[str], Mapping[str, str]], int] = become,
) -> int:
    words = list(sys.argv[1:] if argv is None else argv)
    if len(words) < 2:  # noqa: PLR2004
        print(
            "with-credentials: usage: with_credentials FILE COMMAND [ARGUMENT ...]", file=sys.stderr
        )
        return 2
    try:
        found = credentials(Path(words[0]))
    except Refused as exc:
        print(f"with-credentials: refused: {exc}", file=sys.stderr)
        return 2
    return start(words[1:], {**os.environ, **found})


if __name__ == "__main__":
    raise SystemExit(main())
