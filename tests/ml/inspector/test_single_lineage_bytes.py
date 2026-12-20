"""The single-lineage pages keep their bytes (slice 12b added the population pages beside them).

The digests are those of the committed ``inspector-run`` fixture's pages as built before the
population readers existed. A deliberate change to a page (the template, the style, a column)
changes them: print the new ones with ``ARENEON_PRINT_PAGE_DIGESTS=1`` and ``pytest -s`` on this
file, and review the diff.
"""

from __future__ import annotations

import hashlib
import os

from areneon_ml.inspector import render, replay, replay_page
from areneon_ml.regulation import ACTIVE_FORMAT

from tests.ml.inspector.support import FIXTURE, ROOT, fixture_model
from tests.ml.inspector.test_replay_pages import table

PAGES = {
    "index.html": "b98f095cf8c6eb33cb49fd458ac1693bf59f1bf7b3757ebca090e27c2e295c23",
    "distributions.html": "5d2130864ca938a52651091757639c11f6bbd63bbc921fc55b135a315ea8f6b2",
    "games-g000001.html": "caf9059d7e08bcc8c463d1a9db1e5ee9c0e46aa58fd170078f00540a4e29c851",
    "games-g000002.html": "0f37f3ec893371a37169a5e622f90f0b3dc101fccc13ec98368adad33ad199fa",
    "drawn-g000001.html": "5dd695cf2b86c675c0799c1911d99ac5d8484ce31bf3b5b268bd7d10e0a5dfc3",
    "drawn-g000002.html": "751a8e00e4bba96cf86b1d10d485425fe859f5427dba9dfd3aab886dabe0da27",
    "teams-0001.html": "f8d617948de1bf14efc0beb56727f58b638adda8f7c140cb783c44ad852f3f50",
    "replays/g000001/game-000000.html": (
        "e1ce9c28a59789a8c4d81f3bbe539ce965cdf60deb29fbacedd2f340d4e80738"
    ),
    "replays/index.html": "edee6dde38b43b82a4d7d95c89184272ea88a99b142069c5d39afb090a3eb066",
}


def built() -> dict[str, str]:
    pages = render.build_pages(fixture_model(), {(1, 0), (2, 3)})
    (game,) = replay.read_games(FIXTURE, 1, [0])[1]
    pages["replays/g000001/game-000000.html"] = replay_page.replay_page(
        game, replay_page.dex_for(table(), game)
    )
    pages["replays/index.html"] = replay_page.index_page({(1, 0), (2, 3)}, "inspector-fixture")
    return pages


def test_the_single_lineage_pages_are_byte_for_byte_what_they_were() -> None:
    pages = built()
    digests = {name: hashlib.sha256(pages[name].encode()).hexdigest() for name in PAGES}
    if os.environ.get("ARENEON_PRINT_PAGE_DIGESTS") == "1":
        for name, digest in digests.items():
            print(f'    "{name}": "{digest}",')
    assert digests == PAGES
    assert (ROOT / "fixtures" / "loop" / ACTIVE_FORMAT / "inspector-run").is_dir()
