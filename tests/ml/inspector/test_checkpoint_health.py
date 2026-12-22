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
from areneon_ml.checkpoint.files import checkpoint_bytes, checkpoint_id
from areneon_ml.inspector import checkpoint_health as health
from areneon_ml.inspector.checkpoint_health import HealthError, Thresholds
from areneon_ml.loop import layout
from areneon_ml.model.encoder import Encoder
from areneon_ml.model.network import (
    ModelConfig,
    PolicyNetwork,
    init_network,
    shared_trunk_of,
    tie_trunk,
)
from areneon_ml.regulation import ACTIVE_FORMAT
from areneon_ml.worker.view import encoder_input

from tests.ml.helpers import game, preview_query
from tests.ml.model.support import FORMAT_DIR, TINY_MODEL, observation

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
            sex = "M" if (i >> bit) & 1 else "F"
            log[k] = line.replace(", M|", f", {sex}|").replace(", F|", f", {sex}|")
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
    for parameter in net.value.parameters():
        parameter.data.mul_(10.0)
    return net


def write_run(  # noqa: PLR0913
    root: Path,
    *,
    collapsed: bool,
    warm: bool = False,
    previews: int = 40,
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
    a, b = encode(base), encode(health.with_foes(base, health.foe_details(other)))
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
    same = encode(health.with_foes(base, health.foe_details(base)))
    assert all(torch.equal(v, same.tensors()[k]) for k, v in encode(base).tensors().items())
    own = encode(health.with_foes(other, health.foe_details(base)))
    assert not torch.equal(encode(base).mon_cat[:6], own.mon_cat[:6])
    assert torch.equal(encode(base).mon_cat[6:], own.mon_cat[6:])


def test_a_network_that_ignores_the_opponent_reads_no_sensitivity() -> None:
    net = init_network("preview", game(), TINY_MODEL, seed=1)
    for module in (net.mon_cat, net.mon_num):  # nothing of any Pokémon reaches the trunk
        for parameter in module.parameters():
            parameter.data.zero_()
    decisions = [preview_decision(i) for i in range(6)]
    donors = health.pick_donors(decisions)
    queries = [encode(d) for d in decisions]
    swapped = [
        encode(health.with_foes(d, health.foe_details(decisions[j])))
        for d, j in zip(decisions, donors, strict=True)
    ]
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
        assert i != j
        assert set(health.foe_details(decisions[i])) != set(health.foe_details(decisions[j]))
    with pytest.raises(HealthError, match="too little variety"):
        health.pick_donors([preview_decision(0)] * 4)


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
