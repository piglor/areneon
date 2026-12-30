"""The BackendAdmission reader (ADR-030 groundwork G1; #1461).

The Python reader refuses exactly what the TS one does: every reader-invalid corpus sample with the
rule it names, the schema-invalid ones, and a ledger of another pin. The valid samples hash to the
digests the TS side recorded, and the fresh seed is the TS one.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import rfc8785
from areneon_contracts.backend_admission import (
    AdmissionError,
    admission_hash,
    check_routing,
    fresh_seed,
    read_backend_admission,
)
from areneon_ml.regulation import ACTIVE_FORMAT

SAMPLES = Path(__file__).resolve().parents[2] / "fixtures/contracts"
HASHES: dict[str, str] = json.loads((SAMPLES / "hashes.json").read_text(encoding="utf-8"))
PIN = "27c735b68cf257c2c0c2d369c098d6a35ce7bdfa"
DIR = "v1/backend-admission"


def load(path: str) -> Any:
    return json.loads((SAMPLES / path).read_text(encoding="utf-8"))


READER_INVALID = {
    "unsorted-actor-mix": "actor_mix must be sorted",
    "query-level-actor-mix": "only a battle-step ledger",
    "battle-step-no-battles": "counts its battles",
    "battle-step-no-tier": "names its tier",
    "battles-above-items": "at most one battle per item",
    "count-mismatch": "count mismatch",
    "counts-not-nested": "must nest",
    "exception-at-the-mark": "below the mark",
    "exception-of-another-pair": "the pair that played the fresh corpus",
    "exception-provisional": "only a full battle-step ledger",
    "exception-query-level": "only a full battle-step ledger",
    "fresh-below-minimum": "minimum size",
    "fresh-repeated-items": "each item once",
    "full-short-battles": "the tier's battles",
    "kinds-not-query-kind": "sorted and unique",
    "kinds-on-query-kind": "only an entity the fresh corpus holds",
    "made-with-query-level": "only a battle-step ledger",
    "made-with-unsorted-builds": "builds must be sorted and unique",
    "missing-revocation": "revoked exactly when",
    "nineteen-exercising": "admitted flag",
    "other-pin": "another pinned engine",
    "pair-flag": "pair's admitted flag",
    "pair-not-admitted-entity": "two admitted entities",
    "provisional-short-battles": "the tier's battles",
    "query-level-tier": "only a battle-step ledger",
    "rare-pair": "1 in 10\\^4",
    "regression-evidence": "must come from the fresh corpus",
    "regression-unplayable": "only the fresh corpus",
    "revocation-past-corpus": "within its corpus",
    "two-audits": "the tier's battles",
    "two-fresh": "at most one fresh",
    "unsorted-audits": "audits must be sorted",
    "unsorted-entities": "entities must be sorted",
    "unsorted-unplayable": "unplayable must be sorted",
    "wrong-fresh-seed": "fresh seed",
}


def test_every_reader_invalid_sample_is_listed() -> None:
    found = sorted(
        p.split("/")[-1].removesuffix(".json")
        for p in HASHES
        if p.startswith(f"{DIR}/reader-invalid/")
    )
    assert found == sorted(READER_INVALID)


@pytest.mark.parametrize("name", sorted(READER_INVALID))
def test_reader_invalid_samples_are_refused(name: str) -> None:
    with pytest.raises(AdmissionError, match=READER_INVALID[name]):
        read_backend_admission(load(f"{DIR}/reader-invalid/{name}.json"), PIN)


@pytest.mark.parametrize("path", sorted(p for p in HASHES if p.startswith(f"{DIR}/valid/")))
def test_valid_samples_are_read_and_hash_as_on_the_ts_side(path: str) -> None:
    ledger = load(path)
    assert read_backend_admission(ledger, PIN) == ledger
    assert admission_hash(ledger) == HASHES[path]


@pytest.mark.parametrize("path", sorted(p for p in HASHES if p.startswith(f"{DIR}/invalid/")))
def test_invalid_samples_are_refused_by_the_schema(path: str) -> None:
    with pytest.raises(AdmissionError, match="backend-admission"):
        read_backend_admission(load(path), PIN)


def test_the_fresh_seed_is_the_ts_one() -> None:
    ledger = load(f"{DIR}/valid/admitted.json")
    fresh = next(c for c in ledger["corpora"] if c["kind"] == "fresh")
    assert fresh["seed"] == fresh_seed(
        ledger["backend"]["backend_commit"], ledger["backend"]["backend_format"]
    )
    assert fresh["id"] == f"fresh-{fresh['seed'][:16]}"


def _doctor(change: Any) -> dict[str, Any]:
    ledger: dict[str, Any] = copy.deepcopy(load(f"{DIR}/valid/shadow-revoked.json"))
    change(ledger)
    return ledger


def _entity(ledger: dict[str, Any], entity_id: str) -> dict[str, Any]:
    found: dict[str, Any] = next(e for e in ledger["entities"] if e["id"] == entity_id)
    return found


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda lg: lg["corpora"].reverse(), "corpora must be sorted"),
        (lambda lg: lg["revoked"].append(dict(lg["revoked"][0])), "revocations must be sorted"),
        (
            lambda lg: lg["revoked"].append(
                {"id": "move:zzz", "corpus": lg["corpora"][0]["id"], "position": 0}
            ),
            "known entity",
        ),
        (
            lambda lg: _entity(lg, "move:protect")["counts"][0].update(corpus="nope"),
            "known corpora",
        ),
        (
            lambda lg: _entity(lg, "move:protect")["counts"][0].update(present=0),
            "present in at least one",
        ),
        (
            lambda lg: _entity(lg, "move:protect")["counts"][0].update(exercised=1),
            "unequal exercising",
        ),
        (lambda lg: lg["pairs"].append(dict(lg["pairs"][0])), "sorted and unique"),
        (lambda lg: lg["pairs"][0].update(co_equal=30), "must nest"),
        (
            lambda lg: _entity(lg, "species:garchomp")["kinds"][0].update(co_exercised=22),
            "kind counts must nest",
        ),
    ],
)
def test_doctored_ledgers_are_refused(change: Any, message: str) -> None:
    with pytest.raises(AdmissionError, match=message):
        read_backend_admission(_doctor(change), PIN)


def test_an_empty_ledger_admits_nothing() -> None:
    ledger = load(f"{DIR}/valid/empty-after-pin-bump.json")
    assert read_backend_admission(ledger, PIN)["entities"] == []


# ---------------------------------------------------------------- the committed lines form (#1457)

from areneon_contracts import backend_admission as module  # noqa: E402
from areneon_contracts.backend_admission import (  # noqa: E402
    backend_admission_lines,
    read_backend_admission_lines,
    read_backend_admission_lines_hashed,
)
from areneon_contracts.contracts import CanonicalError, jcs  # noqa: E402


@pytest.mark.parametrize("name", sorted(p.name for p in (SAMPLES / DIR / "valid").iterdir()))
def test_lines_round_trip(name: str) -> None:
    ledger = read_backend_admission(load(f"{DIR}/valid/{name}"), PIN)
    text = backend_admission_lines(ledger)
    assert text.endswith("\n")
    assert read_backend_admission_lines(text, PIN) == ledger
    assert admission_hash(read_backend_admission_lines(text, PIN)) == admission_hash(ledger)


def test_lines_refusals() -> None:
    name = sorted(p.name for p in (SAMPLES / DIR / "valid").iterdir())[0]
    ledger = read_backend_admission(load(f"{DIR}/valid/{name}"), PIN)
    lines = backend_admission_lines(ledger).splitlines()

    def read(ls: list[str]) -> Any:
        return read_backend_admission_lines("".join(f"{line}\n" for line in ls), PIN)

    with pytest.raises(AdmissionError):
        read([])
    with pytest.raises(AdmissionError, match="header"):
        read(lines[1:])
    with pytest.raises(AdmissionError, match="one kind"):
        read([lines[0], lines[0]])
    with pytest.raises(AdmissionError, match="one kind"):
        read([*lines, '{"other":{}}'])
    with pytest.raises(AdmissionError):
        read([*lines, "not json"])
    with pytest.raises(AdmissionError, match="canonical"):
        read([*lines[:-1], " " + lines[-1]])
    with pytest.raises(AdmissionError, match="newline"):
        read_backend_admission_lines(backend_admission_lines(ledger).rstrip("\n"), PIN)


@pytest.mark.parametrize("name", sorted(p.name for p in (SAMPLES / DIR / "valid").iterdir()))
def test_the_hashed_reader_gives_the_hash_of_the_full_jcs(name: str) -> None:
    ledger = read_backend_admission(load(f"{DIR}/valid/{name}"), PIN)
    got, digest = read_backend_admission_lines_hashed(backend_admission_lines(ledger), PIN)
    assert got == ledger
    assert digest == admission_hash(ledger)


@pytest.mark.parametrize(
    "value",
    [
        {"entity": {"id": "a", "n": 3, "ok": True, "none": None, "list": [1, -2, 0]}},
        {"entity": {"b": 1, "a": 2, "B": 3, "_": 4}},
        {"entity": {"s": 'quote " back \\ tab \t nl \n bell \x07 del \x7f \x1f'}},
        {"entity": {"big": 9007199254740991}},
        {"entity": {"unicode": "caf\u00e9 \u2028 \ufffd"}},
        {"entity": {"\U00010000": 1, "\uffff": 2}},
        {"entity": {"f": 1.5}},
        {"entity": {"f": 1.0}},
        {"entity": {"f": 1e21}},
        {"entity": {"f": float("nan")}},
        {"entity": {"i": 12345678901234567}},
        {"entity": {"s": "\ud800"}},
    ],
)
def test_the_simple_line_check_agrees_with_jcs_on_every_line_it_accepts(value: Any) -> None:
    try:
        canonical = jcs(value).decode("utf-8")
    except CanonicalError:
        return  # JCS refuses the value; no line holds it
    parsed, plain = module._parse_line(canonical)
    assert parsed == value
    if plain:
        assert module._simple_json(parsed) == canonical
    # a line that is not the canonical one is not accepted by either check
    spaced = canonical.replace(":", ": ", 1)
    parsed, plain = module._parse_line(spaced)
    if plain:
        assert module._simple_json(parsed) != spaced


def test_the_simple_check_is_used_only_for_ascii_lines_without_floats_or_long_numbers() -> None:
    assert module._parse_line('{"a":1}')[1] is True
    assert module._parse_line('{"a":-123456789012345}')[1] is True
    assert module._parse_line('{"a":"4339223194326325"}')[1] is True  # digits in a string
    for line in (
        '{"a":1.5}',
        '{"a":1e2}',
        '{"a":NaN}',
        '{"a":"\u00e9"}',
        '{"a":1234567890123456}',
        '{"a":-1234567890123456}',
    ):
        assert module._parse_line(line)[1] is False, line
    assert module._parse_line('{"\u00e9":1}')[1] is False


def test_the_kernel_ledger_has_its_pinned_hash_through_the_hashed_reader() -> None:
    text = KERNEL_LEDGER.read_text(encoding="utf-8")
    ledger, digest = read_backend_admission_lines_hashed(text, KERNEL_PIN)
    assert digest == KERNEL_ADMISSION_HASH == admission_hash(ledger)


# The kernel version's committed ledger (ADR-030 step 3): its lines form, read by the
# Python reader, has the pinned hash.
KERNEL_LEDGER = (
    Path(__file__).resolve().parents[2]
    / f"config/backends/{ACTIVE_FORMAT}.damage-kernel.admission.a2eddd7d.jsonl"
)
KERNEL_ADMISSION_HASH = "6033b01bed5e75c3185c8ff7272693b92a98cd5d63f96abd2e475aca79ed3d4c"
# The Showdown pin the regmd kernel ledger is bound to.
KERNEL_PIN = "a2eddd7d8df75e8b163cebbabb8d187a1c790d16"
# The kernel ledger of the pin before #1636 stays beside it as history (built at Showdown 7244fe8e);
# the live pin refuses it.
KERNEL_HISTORY_LEDGER = (
    Path(__file__).resolve().parents[2]
    / "config/backends/gen9championsvgc2026regmc.damage-kernel.admission.jsonl"
)
KERNEL_HISTORY_PIN = "7244fe8e28fa8bc4d0809ae30d183c608b62bb2b"


def test_the_committed_kernel_ledger_has_the_pinned_hash() -> None:
    text = KERNEL_LEDGER.read_text(encoding="utf-8")
    ledger = read_backend_admission_lines(text, KERNEL_PIN)
    assert backend_admission_lines(ledger) == text
    assert admission_hash(ledger) == KERNEL_ADMISSION_HASH
    assert ledger["backend"]["kind"] == "damage-kernel"
    fresh = [c for c in ledger["corpora"] if c["kind"] == "fresh"]
    assert len(fresh) == 1
    assert fresh[0]["distinct_items"] >= 200_000
    backend = ledger["backend"]
    assert fresh[0]["seed"] == fresh_seed(backend["backend_commit"], backend["backend_format"])
    assert ledger["revoked"] == []


def test_the_kernel_ledger_before_1636_is_history_and_admits_nothing_at_the_live_pin() -> None:
    text = KERNEL_HISTORY_LEDGER.read_text(encoding="utf-8")
    with pytest.raises(AdmissionError, match="another pinned engine"):
        read_backend_admission_lines(text, KERNEL_PIN)
    history = read_backend_admission_lines(text, KERNEL_HISTORY_PIN)
    assert admission_hash(history) != KERNEL_ADMISSION_HASH


def routing_ledger(tier: str, mix: list[str] | None) -> dict[str, Any]:
    ledger = copy.deepcopy(load(f"{DIR}/valid/battle-step-provisional.json"))
    ledger["tier"] = tier
    fresh = next(c for c in ledger["corpora"] if c["kind"] == "fresh")
    if mix is not None:
        fresh["actor_mix"] = mix
    return ledger  # type: ignore[no-any-return]


def test_actor_mix_is_part_of_the_hash_and_check_routing_follows_the_ts_rules() -> None:
    sample = load(f"{DIR}/valid/battle-step-actor-mix.json")
    assert read_backend_admission(sample, showdown_commit=PIN) == sample
    learned = ["policy:" + "a" * 64, "uniform-all"]
    check_routing(
        routing_ledger("provisional", None),
        routing_format=1,
        tier="provisional",
        experiment_arm=False,
    )
    check_routing(
        routing_ledger("provisional", None),
        routing_format=2,
        tier="provisional",
        experiment_arm=True,
    )
    check_routing(
        routing_ledger("full", learned), routing_format=2, tier="full", experiment_arm=False
    )
    check_routing(
        routing_ledger("full", ["uniform-all"]), routing_format=2, tier="full", experiment_arm=True
    )
    for ledger, kwargs, message in (
        (
            routing_ledger("provisional", None),
            dict(routing_format=1, tier="full", experiment_arm=False),
            "declares tier full",
        ),
        (
            routing_ledger("provisional", None),
            dict(routing_format=2, tier="provisional", experiment_arm=False),
            "experiment arm",
        ),
        (
            routing_ledger("full", None),
            dict(routing_format=2, tier="full", experiment_arm=False),
            "learned pair",
        ),
        (
            routing_ledger("full", ["uniform-all"]),
            dict(routing_format=2, tier="full", experiment_arm=False),
            "learned pair",
        ),
    ):
        with pytest.raises(AdmissionError, match=message):
            check_routing(ledger, **kwargs)  # type: ignore[arg-type]
    query = copy.deepcopy(load(f"{DIR}/valid/admitted.json"))
    with pytest.raises(AdmissionError, match="battle-step"):
        check_routing(query, routing_format=1, tier="full", experiment_arm=False)


def test_a_simple_ledger_is_read_and_hashed_without_a_call_of_the_rfc8785_module_per_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cost of the once-per-run check, as a count: the full JCS ran once per line and once
    over the whole ledger (every call a pure-Python walk plus the pure-Python canonicaliser);
    for a ledger of simple lines it runs for none."""
    calls = 0
    real = rfc8785.dumps

    def counted(value: Any) -> bytes:
        nonlocal calls
        calls += 1
        return real(value)

    monkeypatch.setattr(rfc8785, "dumps", counted)
    text = KERNEL_LEDGER.read_text(encoding="utf-8")
    _, digest = read_backend_admission_lines_hashed(text, KERNEL_PIN)
    assert digest == KERNEL_ADMISSION_HASH
    assert calls <= 1  # the fresh corpus's seed, a four-key object; no line, no whole ledger
    # the full check, for comparison, calls it once per line and once for the whole ledger
    lines = text.count("\n")
    for line in text[:-1].split("\n"):
        jcs(json.loads(line))
    admission_hash(read_backend_admission_lines(text, KERNEL_PIN))
    assert calls >= lines + 1 + 1


def _each_line(text: str, pin: str = PIN) -> tuple[dict[str, Any], bool]:
    """The reader with the whole-file check left out: every line checked on its own."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_parse_whole", lambda _lines, _text: None)
        return module._read_lines(text, pin)


def _sample_text() -> str:
    name = sorted(p.name for p in (SAMPLES / DIR / "valid").iterdir())[0]
    return backend_admission_lines(read_backend_admission(load(f"{DIR}/valid/{name}"), PIN))


@pytest.mark.parametrize("name", sorted(p.name for p in (SAMPLES / DIR / "valid").iterdir()))
def test_the_whole_file_check_reads_what_the_line_check_reads(name: str) -> None:
    text = backend_admission_lines(read_backend_admission(load(f"{DIR}/valid/{name}"), PIN))
    assert module._read_lines(text, PIN) == _each_line(text)
    kernel = KERNEL_LEDGER.read_text(encoding="utf-8")
    assert module._read_lines(kernel, KERNEL_PIN) == _each_line(kernel, KERNEL_PIN)


def test_the_whole_file_check_takes_a_simple_file() -> None:
    text = _sample_text()
    assert module._parse_whole(text[:-1].split("\n"), text) is not None


def test_the_whole_file_check_hands_every_other_file_to_the_line_check() -> None:
    """Anything it cannot vouch for line by line goes to the per-line reader, so the refusal
    (and its message) is the same one."""
    text = _sample_text()
    lines = text[:-1].split("\n")
    header, *rest = lines
    for other in (
        # one value split over two lines and two values on one line: the lines joined still
        # read as the same number of values, each dumped as the lines joined
        [header, '{"entity":[1', "2]}", '{"pair":1},{"pair":2}'],
        [header, *rest[:-1], " " + rest[-1]],  # not canonical
        [header, *rest, "not json"],
        [header, *rest, "[]"],
        [header, *rest, ""],
        [header, *rest[:-1], rest[-1].replace("}", ',"x":1.5}', 1)],  # a float
        [header, *rest[:-1], rest[-1].replace("}", ',"x":1234567890123456}', 1)],  # long
        [header, *rest[:-1], rest[-1].replace("}", ',"x":[1,-1234567890123456]}', 1)],
        [header, *rest[:-1], rest[-1].replace("}", ',"x":[-1234567890123456]}', 1)],
        [header, *rest[:-1], rest[-1].replace("}", ',"x":"\u00e9"}', 1)],  # not ASCII
    ):
        assert module._parse_whole(other, "\n".join(other) + "\n") is None, other[1:3]
    with pytest.raises(AdmissionError, match="not JSON"):
        read_backend_admission_lines(f'{header}\n{{"entity":[1\n2]}}\n', PIN)
    with pytest.raises(AdmissionError, match=r"holds one kind of value$"):
        read_backend_admission_lines(f"{header}\n[]\n", PIN)
