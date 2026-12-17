"""No source file hardcodes the live format id: it comes from the active regulation record."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LITERAL = "gen9championsvgc2026reg"
CODE = (".ts", ".cts", ".mts", ".cjs", ".mjs", ".js", ".py", ".rs")
SCANNED = re.compile(r"^(packages/[^/]+/(src|scripts)/|crates/[^/]+/src/|ml/|scripts/)")

SAMPLE_CORPUS = (
    "A generator of the shared contract sample corpus: the format id is part of the "
    "committed sample's own data (fixtures/contracts), so it must not move with the "
    "active regulation"
)
REBIND = (
    "A rebind of old records: it names the committed files and hashes of one past "
    "regulation, which stay valid after the active regulation changes"
)
HASHED_CRATE = (
    "In a crate whose git tree hash is listed in config/native-observation/"
    "bit-equality.json: any edit makes a release change that must regenerate that "
    "record, so this site moves in its own release change"
)

# Exact path -> why the literal stays (data the format id belongs to, or a pending move).
ALLOWED = {
    "packages/showdown-bridge/src/best-response-samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/evaluation-samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/mechanics-samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/private-test-samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/progress-samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/scripted-h2h-samples.ts": SAMPLE_CORPUS,
    "packages/showdown-bridge/src/dataset-rebind-samples.ts": REBIND,
    "packages/showdown-bridge/src/feature-set-rebind-samples.ts": REBIND,
    "packages/team-dataset/src/feature-set-rebind-facts.ts": REBIND,
    "packages/team-dataset/src/feature-set-rebind-verify.ts": REBIND,
    "scripts/verify_encoder_rebind.py": REBIND,
    "crates/areneon-observe/src/corpus.rs": HASHED_CRATE,
    "crates/areneon-observe/src/assumed_driver.rs": HASHED_CRATE,
    "crates/areneon-observe/src/reducer_driver.rs": HASHED_CRATE,
    "crates/areneon-observe/src/rows_driver.rs": HASHED_CRATE,
    "crates/areneon-observe-core/src/assumed.rs": HASHED_CRATE,
}


def scanned_files() -> list[str]:
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return [f for f in tracked if SCANNED.match(f) and f.endswith(CODE) and (REPO / f).is_file()]


def offenders(files: dict[str, str], allowed: dict[str, str]) -> list[str]:
    """The files whose text has the literal and that no allowance covers."""
    return sorted(f for f, text in files.items() if LITERAL in text and f not in allowed)


def contents() -> dict[str, str]:
    return {f: (REPO / f).read_text(encoding="utf-8") for f in scanned_files()}


def test_no_source_file_hardcodes_the_format_id() -> None:
    assert offenders(contents(), ALLOWED) == []


def test_every_allowance_is_justified_and_still_needed() -> None:
    files = contents()
    for path, why in ALLOWED.items():
        assert len(why) > 40, path
        assert LITERAL in files.get(path, ""), f"{path} no longer needs its allowance"


def test_the_scan_flags_a_planted_literal() -> None:
    # Negative control: a file with the literal is flagged, and only its allowance clears it.
    planted = {
        "packages/x/src/a.ts": f'const F = "{LITERAL}mc";',
        "packages/x/src/b.ts": "const F = 1;",
    }
    assert offenders(planted, {}) == ["packages/x/src/a.ts"]
    assert offenders(planted, {"packages/x/src/a.ts": "why"}) == []
