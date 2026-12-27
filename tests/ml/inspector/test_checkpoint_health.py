"""The checkpoint health check: a collapsed network alarms, a healthy one does not, it is
deterministic, a swap touches only the rows it names, and bad input fails with a typed error."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
from areneon_contracts.opponent_sheet import engine_sheet_hash
from areneon_ml.checkpoint.files import checkpoint_bytes, checkpoint_id
from areneon_ml.inspector import checkpoint_health as health
from areneon_ml.inspector.checkpoint_health import HealthError, Thresholds
from areneon_ml.loop import layout
from areneon_ml.model.encoder import Encoder, EncodingError
from areneon_ml.model.network import (
    ModelConfig,
    PolicyNetwork,
    init_network,
    shared_trunk_of,
    tie_trunk,
)
from areneon_ml.reducer.errors import ReducerError
from areneon_ml.regulation import ACTIVE_FORMAT
from areneon_ml.worker.view import encoder_input

from tests.ml.helpers import game, preview_query
from tests.ml.model.support import FORMAT_DIR, TINY_MODEL, observation
from tests.ml.model.test_sheet import HASH as SHEET_HASH
from tests.ml.model.test_sheet import ON_MODEL
from tests.ml.model.test_sheet import block as sheet_block

FORMAT = ACTIVE_FORMAT
SIZE = 16
ITEMS = (
    ("Leftovers", "leftovers"),
    ("Charcoal", "charcoal"),
    ("Mystic Water", "mysticwater"),
    ("Light Ball", "lightball"),
    ("Sitrus Berry", "sitrusberry"),
    ("Focus Sash", "focussash"),
)
PAIRS = json.loads((FORMAT_DIR / "a2-pairs.json").read_text())


def battle_decisions() -> list[dict[str, Any]]:
    """Real Battle decision points of the committed synthetic fixtures (the A1 channel)."""
    found = []
    for decision in PAIRS["decisions"]:
        if decision["kind"] != "battle":
            continue
        shown = decision["a1"]
        log = PAIRS["streams"]["a1"][shown["stream"]][: shown["length"]]
        seen = observation(decision["seat"], log, PAIRS["teams"][decision["team"]], "battle")
        seen["identity"] = shown["identity"]
        found.append(
            {
                "observation": seen,
                "candidates": [{"choice": c, "pending": p} for c, p in decision["candidates"]],
            }
        )
    return found[:12]


def preview_decision(i: int) -> dict[str, Any]:
    """A Preview decision: the own team and the opposing six vary with ``i``."""
    query = copy.deepcopy(preview_query())
    team = query["observation"]["team"]["team"]
    log = query["observation"]["log"]
    request = next(k for k, line in enumerate(log) if line.startswith("|request|"))
    body = json.loads(log[request][len("|request|") :])
    for slot in (0, 1):  # the own six: the items of the first two Pokémon
        name, ident = ITEMS[(i // 6**slot) % 6]
        team[slot]["item"] = name
        body["side"]["pokemon"][slot]["item"] = ident
    log[request] = "|request|" + json.dumps(body, separators=(",", ":"))
    bit = 0
    for k, line in enumerate(log):
        if line.startswith("|poke|p2|"):
            # the last of the six changes species too, as real teams do
            text = line.replace("Gengar", ("Gengar", "Garchomp", "Dragonite")[i % 3])
            sex = "M" if (i >> bit) & 1 else "F"
            log[k] = text.replace(", M|", f", {sex}|").replace(", F|", f", {sex}|")
            bit += 1
    return query


def collapse(net: PolicyNetwork) -> PolicyNetwork:
    """Make every input embed alike, so the state token is the same for every decision."""
    for module in (net.mon_cat, net.mon_num, net.side, net.field_cat, net.field_num):
        for parameter in module.parameters():
            parameter.data.zero_()
    return net


def lively(net: PolicyNetwork) -> PolicyNetwork:
    """Widen a seeded init (its state spread and value spread sit under the floors) the way
    training does: stronger attention mixing and a value head that reads the state."""
    for block in net.blocks:
        for name, parameter in block.named_parameters():
            if name.startswith(("attention.value.", "attention.out.")):
                parameter.data.mul_(3.0)
    for module in (net.side, net.field_cat, net.field_num):  # constants shared by every decision
        for parameter in module.parameters():
            parameter.data.mul_(0.1)
    for parameter in net.value.parameters():
        parameter.data.mul_(10.0)
    return net


def sheet_for(decision: dict[str, Any], *, open_game: bool, variant: int = 0) -> dict[str, Any]:
    """The decision's ``opponent_sheet`` block: closed (a belief) or open (the engine's sheet).

    ``variant`` changes the invented numbers, as real sheets differ from game to game."""
    made = sheet_block(decision)
    items = sorted(game().items.ids)
    for k, slot in enumerate(made["slots"]):
        slot["item"]["entries"][0]["id"] = items[(variant + k) % 20]
        slot["item"]["entries"][0]["ppm"] = 100000 * (variant % 6 + 1)
    if open_game:
        made["source"].update(kind="engine-sheet", hash=engine_sheet_hash(SHEET_HASH))
    return made


def _packed(mon: dict[str, Any], name: str, gender: str) -> str:
    """One Pokémon as the engine shows it: the name, no nickname, no Stat Points and no IVs."""
    moves = ",".join(m.replace(" ", "") for m in mon["moves"])
    item, ability = (mon[k].replace(" ", "") for k in ("item", "ability"))
    return f"{name}||{item}|{ability}|{moves}|{mon['nature']}||{gender}|||{mon['level']}|"


def show_sheets(decision: dict[str, Any]) -> dict[str, Any]:
    """The same Preview decision in a game with open team sheets: the engine's two sheet lines."""
    log = decision["observation"]["log"]
    own = decision["observation"]["team"]["team"]
    lines = []
    for side in ("p1", "p2"):
        pokes = [
            line.split("|")[3].split(", ") for line in log if line.startswith(f"|poke|{side}|")
        ]
        sheet = [_packed(mon, poke[0], poke[2]) for mon, poke in zip(own, pokes, strict=True)]
        lines.append(f"|showteam|{side}|" + "]".join(sheet))
    at = next(k for k, line in enumerate(log) if line.startswith("|teampreview")) + 1
    log[at:at] = lines
    return decision


def write_run(  # noqa: PLR0913
    root: Path,
    *,
    collapsed: bool,
    warm: bool = False,
    previews: int = 40,
    sheets: str | None = None,
    damage: str | None = None,
    model: ModelConfig = TINY_MODEL,
) -> Path:
    """A run directory of generation 0 (seeded networks) and 1 (the same, collapsed or damaged).

    ``damage`` puts a NaN into generation 1's Preview network: into a block (``"trunk"``) or into
    the value head (``"value"``)."""
    run = root / "run"
    (run / "checkpoints").mkdir(parents=True)
    layout.write_json(run / layout.CONFIG, {"warm_start": {"battle": "0" * 64} if warm else None})
    for generation in (0, 1):
        nets = {
            role: lively(init_network(role, game(), model, seed=len(role) + 10))
            for role in health.ROLES
        }
        if shared_trunk_of(model):
            tie_trunk(nets["battle"], nets["preview"])
        if generation == 1 and collapsed:
            collapse(nets["preview"])
        hit = {"trunk": "blocks.0.ff.0.weight", "value": "value.2.bias"}.get(damage or "")
        if generation == 1 and hit is not None:
            dict(nets["preview"].named_parameters())[hit].data.view(-1)[0] = float("nan")
        for role, net in nets.items():
            data = checkpoint_bytes(net, game())
            ident = checkpoint_id(data)
            (run / "checkpoints" / f"{ident}.safetensors").write_bytes(data)
            layout.write_json(
                layout.generation_dir(run, generation) / "records" / f"{role}.json",
                {"checkpoint_id": ident, "manifest": {"format_id": FORMAT}},
            )
    lines = [preview_decision(i) for i in range(previews)] + battle_decisions()
    if sheets is not None:
        for n, line in enumerate(lines):
            open_game = sheets == "open" or (n % 2 == 1 and sheets == "mixed")
            line["opponent_sheet"] = sheet_for(line, open_game=open_game, variant=n)
            if open_game and n < previews:
                show_sheets(line)
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    stream.write_text(
        "".join(json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n" for line in lines),
        encoding="utf-8",
    )
    return run


def check(run: Path, **options: Any) -> health.Report:
    return health.check_run(run, 1, size=options.pop("size", SIZE), **options)


def roles(report: health.Report) -> dict[str, health.RoleReport]:
    return {r.role: r for r in report.roles}


# -- the verdict ---------------------------------------------------------------------------------


def test_a_collapsed_preview_network_alarms_and_the_healthy_battle_one_does_not(
    tmp_path: Path,
) -> None:
    report = check(write_run(tmp_path, collapsed=True), limits=Thresholds())
    by = roles(report)
    assert by["preview"].state_spread < 1e-4
    assert by["preview"].value_sd < 1e-4
    assert {a.check for a in by["preview"].alarms} == {
        "state_spread",
        "state_spread_vs_start",
        "value_sd",
    }
    assert by["battle"].alarms == ()
    assert report.exit_code == health.EXIT_ALARM
    assert "ALARM preview" in report.text()


def test_a_healthy_network_does_not_alarm(tmp_path: Path) -> None:
    report = check(write_run(tmp_path, collapsed=False))
    assert report.alarms == ()
    assert report.exit_code == health.EXIT_OK
    assert "no alarm" in report.text()
    assert report.as_dict()["status"] == "ok"
    for role in report.roles:
        assert role.state_spread > Thresholds().spread_floor
        assert role.value_sd > Thresholds().value_sd_floor


def test_a_warm_started_run_warns_and_exits_zero(tmp_path: Path) -> None:
    report = check(write_run(tmp_path, collapsed=True, warm=True))
    assert report.alarms
    assert report.exit_code == health.EXIT_OK
    assert "WARNING preview" in report.text()
    assert report.as_dict()["status"] == "warning"


def test_generation_zero_has_no_start_value_to_compare_with(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    report = health.check_run(run, 0, size=SIZE)
    assert all(r.start_spread is None for r in report.roles)
    assert report.alarms == ()


def test_the_thresholds_are_settings_not_logic(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    strict = Thresholds(spread_floor=10.0, spread_vs_start=0.0, value_sd_floor=10.0)
    report = check(run, limits=strict)
    assert {a.check for a in report.alarms} == {"state_spread", "value_sd"}


def test_the_relative_alarm_fires_when_the_spread_halves_but_stays_over_the_floor() -> None:
    assert health.alarms_of("preview", 0.05, 0.4, 0.1, Thresholds())[0].check == (
        "state_spread_vs_start"
    )
    assert health.alarms_of("preview", 0.05, 0.1, 0.1, Thresholds()) == ()


# -- determinism and the sample ------------------------------------------------------------------


def test_the_result_is_the_same_for_the_same_seed_and_changes_with_another(
    tmp_path: Path,
) -> None:
    run = write_run(tmp_path, collapsed=False)
    first, second = check(run, seed=3), check(run, seed=3)
    assert first == second
    assert check(run, seed=4).as_dict() != first.as_dict()


def test_the_sample_is_a_seeded_subset_in_stream_order(tmp_path: Path) -> None:
    stream = layout.generation_dir(write_run(tmp_path, collapsed=False), 1) / "stream.jsonl"
    a = health.read_decisions(stream, "preview", 8, 1)
    assert a == health.read_decisions(stream, "preview", 8, 1)
    assert len(a) == 8
    assert len(health.read_decisions(stream, "preview", 99, 1)) == 40
    assert len(health.read_decisions(stream, "battle", 99, 1)) == len(battle_decisions())


# -- the swaps -----------------------------------------------------------------------------------


def encode(decision: dict[str, Any]) -> Any:
    return Encoder(game(), TINY_MODEL.encoder).encode(encoder_input(decision))


def test_an_opponent_swap_changes_only_the_opponent_rows() -> None:
    base, other = preview_decision(0), preview_decision(21)
    assert health.foe_details(base) != health.foe_details(other)
    a, b = encode(base), encode(health.with_foes_of(base, other))
    for name in a.tensors():
        left, right = a.tensors()[name], b.tensors()[name]
        if name == "mon_cat":
            assert torch.equal(left[:6], right[:6])  # the own rows
            assert not torch.equal(left[6:], right[6:])  # the opponent rows
        else:
            assert torch.equal(left, right)


def test_a_swap_with_the_same_six_changes_nothing_and_an_own_swap_does(tmp_path: Path) -> None:
    """Negative control: the comparison sees no change when there is none, and sees an own one."""
    base, other = preview_decision(0), preview_decision(21)
    same = encode(health.with_foes_of(base, base))
    assert all(torch.equal(v, same.tensors()[k]) for k, v in encode(base).tensors().items())
    own = encode(health.with_foes_of(other, base))
    assert not torch.equal(encode(base).mon_cat[:6], own.mon_cat[:6])
    assert torch.equal(encode(base).mon_cat[6:], own.mon_cat[6:])


@pytest.mark.parametrize("open_games", [False, True])
def test_a_network_that_ignores_the_opponent_reads_no_sensitivity(open_games: bool) -> None:
    net = init_network("preview", game(), TINY_MODEL, seed=1)
    decisions = [preview_decision(i) for i in range(6)]
    if open_games:
        decisions = [show_sheets(d) for d in decisions]
    donors = [j for j in health.pick_donors(decisions) if j is not None]
    assert len(donors) == len(decisions)
    queries = [encode(d) for d in decisions]
    swapped = [
        encode(health.with_foes_of(d, decisions[j])) for d, j in zip(decisions, donors, strict=True)
    ]
    reads = health.sensitivity(health.score(net, queries), health.score(net, swapped))
    assert reads.total_variation > 0
    assert reads.logit_share > 0
    for module in (net.mon_cat, net.mon_num):  # nothing of any Pokémon reaches the trunk
        for parameter in module.parameters():
            parameter.data.zero_()
    result = health.sensitivity(health.score(net, queries), health.score(net, swapped))
    assert result == health.Sensitivity(0.0, 0.0)


def test_a_responsive_network_reads_a_sensitivity(tmp_path: Path) -> None:
    report = check(write_run(tmp_path, collapsed=False))
    preview = roles(report)["preview"]
    assert preview.opponent_swap is not None
    assert preview.own_swap is not None
    assert preview.opponent_swap.total_variation > 0
    assert preview.own_swap.logit_share > 0
    assert roles(report)["battle"].opponent_swap is None
    assert "opponent six swapped" in report.text()


def test_donors_differ_in_both_teams_and_never_point_at_themselves() -> None:
    decisions = [preview_decision(i) for i in range(8)]
    for i, j in enumerate(health.pick_donors(decisions)):
        assert j is not None
        assert i != j
        assert set(health.foe_details(decisions[i])) != set(health.foe_details(decisions[j]))
    assert health.pick_donors([preview_decision(0)] * 4) == [None] * 4


# -- bad input -----------------------------------------------------------------------------------


def test_bad_input_fails_with_a_typed_error(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    with pytest.raises(HealthError, match="generation is a number from 0"):
        health.check_run(run, -1)
    with pytest.raises(HealthError, match="at least two"):
        health.check_run(run, 1, size=1)
    with pytest.raises(HealthError, match="record cannot be read"):
        health.check_run(run, 7)
    with pytest.raises(HealthError, match="engine-data"):
        health.check_run(run, 1, engine_data=tmp_path / "nothing.json")
    with pytest.raises(HealthError, match="cannot be read"):
        health.read_decisions(tmp_path / "missing.jsonl", "preview", 8, 0)
    stream.write_text('{"observation":{"kind":"preview"}\n', encoding="utf-8")
    with pytest.raises(HealthError, match="not JSON"):
        health.read_decisions(stream, "preview", 8, 0)
    other = '{"observation":{"kind":"battle","x":{"kind":"preview"}}}\n[{"kind":"preview"}]\n'
    stream.write_text(other, encoding="utf-8")
    with pytest.raises(HealthError, match="fewer than two preview"):
        health.read_decisions(stream, "preview", 8, 0)


def test_a_stored_decision_that_cannot_be_encoded_is_refused(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    bad = "".join(
        json.dumps({"observation": {"kind": kind}, "candidates": []}, separators=(",", ":")) + "\n"
        for kind in ("battle", "battle", "preview", "preview")
    )
    stream.write_text(bad, encoding="utf-8")
    with pytest.raises(HealthError, match="cannot be encoded"):
        health.check_run(run, 1, size=2)


def test_a_log_without_six_opposing_lines_is_refused() -> None:
    short = preview_decision(0)
    short["observation"]["log"] = [
        line for line in short["observation"]["log"] if not line.startswith("|poke|p2|Gengar")
    ]
    with pytest.raises(HealthError, match="opponent's six"):
        health.foe_details(short)


def test_a_damaged_checkpoint_or_config_is_refused(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    record = layout.generation_dir(run, 1) / "records" / "preview.json"
    ident = json.loads(record.read_text())["checkpoint_id"]
    (run / "checkpoints" / f"{ident}.safetensors").write_bytes(b"damaged")
    with pytest.raises(HealthError, match="preview checkpoint"):
        check(run)
    (run / "checkpoints" / f"{ident}.safetensors").unlink()
    with pytest.raises(HealthError, match="preview checkpoint cannot be read"):
        check(run)
    run = write_run(tmp_path / "other", collapsed=False)
    (run / layout.CONFIG).write_text("[]\n", encoding="utf-8")
    with pytest.raises(HealthError, match="not a run configuration"):
        check(run)
    (run / layout.CONFIG).unlink()
    with pytest.raises(HealthError, match="cannot be read"):
        check(run)


def test_a_population_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = write_run(tmp_path, collapsed=False)
    monkeypatch.setattr(health, "run_is_population", lambda _run: True)
    with pytest.raises(HealthError, match="population"):
        check(run)


# -- the command ---------------------------------------------------------------------------------


def test_the_command_exits_one_on_an_alarm_and_prints_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = write_run(tmp_path, collapsed=True)
    args = ["--run-dir", str(run), "--generation", "1"]
    assert health.main(args) == health.EXIT_ALARM
    assert "ALARM preview" in capsys.readouterr().out
    assert health.main([*args, "--json", "--seed", "2"]) == health.EXIT_ALARM
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "alarm"
    assert printed["seed"] == 2
    assert printed["roles"]["preview"]["opponent_swap"] is not None
    assert printed["roles"]["battle"]["opponent_swap"] is None


def test_the_command_exits_two_with_the_reason_on_bad_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = health.main(["--run-dir", str(tmp_path), "--generation", "1"])
    assert code == health.EXIT_ERROR
    assert capsys.readouterr().err.startswith("error: ")


def test_a_policy_with_no_logit_spread_reads_no_share() -> None:
    flat = health.Scored((torch.zeros(5), torch.zeros(5)), torch.zeros(2), torch.zeros(2, 3))
    moved = health.Scored((torch.zeros(5), torch.zeros(5)), torch.zeros(2), torch.zeros(2, 3))
    assert health.sensitivity(flat, moved) == health.Sensitivity(0.0, 0.0)


def test_a_swap_that_changes_the_number_of_candidates_is_refused() -> None:
    short = health.Scored((torch.zeros(4),), torch.zeros(1), torch.zeros(1, 3))
    long = health.Scored((torch.zeros(5),), torch.zeros(1), torch.zeros(1, 3))
    with pytest.raises(HealthError, match="number of candidates"):
        health.sensitivity(short, long)


# -- a network that diverged ---------------------------------------------------------------------


@pytest.mark.parametrize("damage", ["trunk", "value"])
def test_a_network_with_a_nan_weight_alarms_and_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    run = write_run(tmp_path, collapsed=False, damage=damage)
    report = check(run)
    assert "non_finite" in {a.check for a in report.alarms}
    assert {a.role for a in report.alarms} == {"preview"}
    assert report.exit_code == health.EXIT_ALARM
    args = ["--run-dir", str(run), "--generation", "1", "--json"]
    assert health.main(args) == health.EXIT_ALARM
    out = capsys.readouterr().out

    def refuse(constant: str) -> None:
        raise AssertionError(f"{constant} is not JSON")

    printed = json.loads(out, parse_constant=refuse)
    assert printed["status"] == "alarm"
    assert any(a["check"] == "non_finite" for a in printed["roles"]["preview"]["alarms"])
    assert "non-finite" in report.text()


def test_the_healthy_twin_of_a_damaged_run_does_not_alarm(tmp_path: Path) -> None:
    assert check(write_run(tmp_path, collapsed=False)).alarms == ()


def test_a_non_finite_start_value_alarms_too() -> None:
    found = health.alarms_of("preview", 0.5, float("nan"), 0.5, Thresholds())
    assert [a.check for a in found] == ["non_finite"]


# -- a generation 0 that is gone -----------------------------------------------------------------


def test_a_missing_generation_zero_skips_only_the_comparison_with_it(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=True)
    shutil.rmtree(layout.generation_dir(run, 0))
    report = check(run)
    preview = roles(report)["preview"]
    assert preview.start_spread is None
    assert preview.start_skipped is True
    assert {a.check for a in preview.alarms} == {"state_spread", "value_sd"}
    assert "generation 0 is not available" in report.text()
    assert report.exit_code == health.EXIT_ALARM
    assert roles(report)["battle"].start_skipped is True


# -- the sample covers the whole stream ----------------------------------------------------------


def test_the_sample_spans_the_whole_stream_without_loading_it(tmp_path: Path) -> None:
    stream = tmp_path / "stream.jsonl"
    lines = []
    for n in range(3000):
        kind = "preview" if n % 3 == 0 else "battle"
        lines.append(json.dumps({"observation": {"kind": kind}, "n": n}, separators=(",", ":")))
    stream.write_text("\n".join(lines) + "\n", encoding="utf-8")
    picked = health.read_decisions(stream, "battle", 64, 5)
    numbers = [d["n"] for d in picked]
    assert numbers == sorted(numbers)
    assert len(set(numbers)) == 64
    assert all(n % 3 != 0 for n in numbers)
    assert max(numbers) > 2000
    assert min(numbers) < 1000
    assert picked == health.read_decisions(stream, "battle", 64, 5)
    assert picked != health.read_decisions(stream, "battle", 64, 6)


# -- messages state a rule, never a value --------------------------------------------------------


def test_an_encoding_refusal_names_the_type_and_never_the_value(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False)
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    secret = "SENTINEL-VALUE"
    bad = {"observation": {"kind": "battle", secret: 1}, "candidates": []}
    stream.write_text((json.dumps(bad, separators=(",", ":")) + "\n") * 4, encoding="utf-8")
    with pytest.raises(HealthError) as caught:
        health.check_run(run, 1, size=2)
    assert secret not in str(caught.value)
    assert str(caught.value).endswith("cannot be encoded (KeyError)")


# -- a shared trunk ------------------------------------------------------------------------------


def test_a_shared_trunk_run_is_checked_like_any_other(tmp_path: Path) -> None:
    shared = ModelConfig.from_dict({**TINY_MODEL.as_dict(), "options": {"shared_trunk": True}})
    assert shared_trunk_of(shared)
    healthy = check(write_run(tmp_path / "a", collapsed=False, model=shared))
    assert healthy.alarms == ()
    broken = check(write_run(tmp_path / "b", collapsed=True, model=shared))
    assert {a.role for a in broken.alarms} == {"preview", "battle"}  # one trunk collapsed


# -- runs that read the opponent's sheet ---------------------------------------------------------


@pytest.mark.parametrize("sheets", ["closed", "open", "mixed"])
def test_a_collapsed_network_alarms_and_a_healthy_one_does_not_on_a_run_with_sheets(
    tmp_path: Path, sheets: str
) -> None:
    healthy = check(write_run(tmp_path / "h", collapsed=False, sheets=sheets, model=ON_MODEL))
    assert healthy.alarms == ()
    broken = check(write_run(tmp_path / "c", collapsed=True, sheets=sheets, model=ON_MODEL))
    assert {a.check for a in broken.alarms} == {"state_spread", "state_spread_vs_start", "value_sd"}
    assert broken.exit_code == health.EXIT_ALARM
    preview = roles(healthy)["preview"]
    assert preview.swap_left_out == 0
    assert preview.opponent_swap is not None
    assert preview.opponent_swap.total_variation > 0


def test_a_swap_moves_the_opponents_six_and_their_sheet_together() -> None:
    closed = {
        **preview_decision(0),
        "opponent_sheet": sheet_for(preview_decision(0), open_game=False),
    }
    other = preview_decision(21)
    opened = {**other, "opponent_sheet": sheet_for(other, open_game=True)}
    moved = health.with_foes_of(closed, opened)
    assert moved["opponent_sheet"] == opened["opponent_sheet"]
    assert health.foe_details(moved) == health.foe_details(opened)
    assert moved["opponent_sheet"] is not opened["opponent_sheet"]
    assert closed["opponent_sheet"]["source"]["kind"] == "belief"  # the input is untouched
    encoder = Encoder(game(), ON_MODEL.encoder)
    assert encode_with(encoder, moved).mon_cat.shape[0] > 0  # the encoder reads the row
    bare = health.with_foes_of(closed, other)
    assert "opponent_sheet" not in bare


def test_a_swap_between_open_games_moves_the_sheet_the_engine_showed() -> None:
    """The reducer refuses a shown sheet that does not name the preview's six."""
    base, other = show_sheets(preview_decision(0)), show_sheets(preview_decision(22))
    moved = health.with_foes_of(base, other)

    def shown(decision: dict[str, Any], side: str) -> list[str]:
        log = decision["observation"]["log"]
        return [line for line in log if line.startswith(f"|showteam|{side}|")]

    assert shown(moved, "p2") == shown(other, "p2") != shown(base, "p2")
    assert shown(moved, "p1") == shown(base, "p1") != shown(other, "p1")
    assert torch.equal(encode(moved).mon_cat[:6], encode(base).mon_cat[:6])
    assert torch.equal(encode(moved).mon_cat[6:], encode(other).mon_cat[6:])
    log = moved["observation"]["log"]  # negative control: the six without the shown sheet
    log[log.index(*shown(moved, "p2"))] = shown(base, "p2")[0]
    with pytest.raises(ReducerError, match="not the team preview's"):
        encode(moved)


def test_an_open_and_a_closed_game_are_never_swapped() -> None:
    closed, opened = preview_decision(0), show_sheets(preview_decision(22))
    for one, two in ((closed, opened), (opened, closed)):
        with pytest.raises(HealthError, match="only one of the two games"):
            health.with_foes_of(one, two)
    decisions = [
        show_sheets(d) if i % 2 else d for i, d in enumerate(map(preview_decision, range(8)))
    ]
    donors = health.pick_donors(decisions)
    assert all(j is not None and (i - j) % 2 == 0 for i, j in enumerate(donors))
    assert health.pick_donors([closed, opened]) == [None, None]


def test_a_stored_decision_the_reducer_refuses_is_an_error_of_the_check() -> None:
    """The watchdog then notes a check that could not be made; it does not end on it."""
    broken = show_sheets(preview_decision(0))
    log = broken["observation"]["log"]
    log.append(next(line for line in log if line.startswith("|showteam|p2|")))
    with pytest.raises(HealthError, match=r"cannot be encoded \(MalformedLineError\)"):
        health._encode(Encoder(game(), TINY_MODEL.encoder), [broken])


def encode_with(encoder: Encoder, decision: dict[str, Any]) -> Any:
    return encoder.encode(encoder_input(decision))


def test_the_old_swap_of_the_six_alone_is_refused_by_the_encoder() -> None:
    """Negative control: the six moved without their sheet is the row the reader refuses."""
    a = {**preview_decision(0), "opponent_sheet": sheet_for(preview_decision(0), open_game=False)}
    b = preview_decision(22)
    mismatched = health.with_foes_of(a, b)
    mismatched["opponent_sheet"] = a["opponent_sheet"]
    with pytest.raises(EncodingError, match="another species"):
        encode_with(Encoder(game(), ON_MODEL.encoder), mismatched)


def test_decisions_that_cannot_be_swapped_faithfully_are_left_out_and_counted() -> None:
    decisions = [preview_decision(i) for i in range(8)]
    decisions[0]["opponent_sheet"] = sheet_for(decisions[0], open_game=False)
    donors = health.pick_donors(decisions)
    assert donors[0] is None  # the only one with a sheet has no donor with one
    assert all(j != 0 for j in donors)  # and nobody without a sheet is paired with it
    encoder = Encoder(game(), TINY_MODEL.encoder)
    kept, theirs, ours = health._swapped(encoder, decisions)
    assert 0 not in kept
    assert len(kept) == len(theirs) == len(ours) == 7


def test_a_swap_the_encoder_refuses_is_left_out_not_scored() -> None:
    decisions = [preview_decision(i) for i in range(4)]
    wrong = Encoder(game(), ON_MODEL.encoder)  # reads sheets, and these decisions carry none
    kept, _, _ = health._swapped(wrong, decisions)
    assert kept == []


def test_the_report_counts_the_decisions_left_out_of_the_swap(tmp_path: Path) -> None:
    run = write_run(tmp_path, collapsed=False, previews=40)
    stream = layout.generation_dir(run, 1) / "stream.jsonl"
    same = preview_decision(3)
    stream.write_text(
        "".join(
            json.dumps(d, sort_keys=True, separators=(",", ":")) + "\n"
            for d in [same] * 5 + battle_decisions()
        ),
        encoding="utf-8",
    )
    preview = roles(check(run))["preview"]
    assert preview.swap_left_out == 5
    assert preview.opponent_swap is None
    assert "5 decisions left out" in health.Report(1, 0, False, (preview,)).text()


def refusing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every swapped row of an open game keeps its old shown sheet: the reducer refuses it."""
    swap = health.with_foes_of

    def broken(decision: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
        moved = swap(decision, other)
        shown = health._shown_sheet(decision)
        if shown is not None:
            at, text = shown
            moved["observation"]["log"][at] = f"|showteam|p2|{text}"
        return moved

    monkeypatch.setattr(health, "with_foes_of", broken)


def test_a_check_whose_swapped_rows_are_refused_is_not_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = write_run(tmp_path, collapsed=False, sheets="mixed", model=ON_MODEL)
    refusing(monkeypatch)
    with pytest.raises(HealthError, match=r"\d+ of 16 swapped Preview decisions were refused"):
        check(run)
    assert health.main(["--run-dir", str(run), "--generation", "1"]) == health.EXIT_ERROR


def test_one_refused_row_in_a_hundred_is_counted_and_a_second_one_ends_the_check() -> None:
    decisions = [preview_decision(i) for i in range(100)]
    everyone = list(range(100))
    health._require_swaps(decisions, everyone[1:])
    with pytest.raises(HealthError, match="2 of 100 swapped"):
        health._require_swaps(decisions, everyone[2:])


def test_open_games_without_any_pair_are_not_judged() -> None:
    closed = [preview_decision(i) for i in range(20)]
    alike = [show_sheets(preview_decision(3)) for _ in range(5)]  # the same teams: no donor
    kept = [i for i, j in enumerate(health.pick_donors(closed + alike)) if j is not None]
    assert kept == list(range(20))
    with pytest.raises(HealthError, match="none of 5 Preview decisions with open sheets"):
        health._require_swaps(closed + alike, kept)
    health._require_swaps(closed + alike[:1], kept)  # a single one can have no pair
