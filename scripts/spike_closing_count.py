"""Throwaway: the observation's item and ability of each foe, by the Python reducer, against the engine's state. Arguments: FILE."""

# ruff: noqa
# mypy: ignore-errors
import json
import sys
from collections import Counter

from areneon_ml.reducer import ChannelReducer, Vocabulary
from areneon_ml.reducer.vocab import to_id
from areneon_ml.regulation import ACTIVE_FORMAT, engine_data_path

vocab = Vocabulary.from_engine_data(json.loads(engine_data_path(ACTIVE_FORMAT).read_text()))
real_count, planted, examples = Counter(), Counter(), []
count = real_count


def wrong(what, note):
    count[f"WRONG {what}"] += 1
    if count is real_count and count[f"WRONG {what}"] <= 5:
        examples.append(f"{what} {note}")


def see(game, what, known, fact, truth, note):
    if not known:
        count[f"{what}: unknown"] += 1
        return
    count[f"{what}: known"] += 1
    if (fact or "") != truth:
        wrong(what, f"{note}: {fact} for {truth or 'none'}")


for text in open(sys.argv[1], encoding="utf-8"):
    one = json.loads(text)
    count = planted if one["plant"] else real_count
    reducer, fed = ChannelReducer(one["player"], one["team"], vocab), 0
    count["channels"] += 1
    for cut in one["cuts"]:
        for raw in one["lines"][fed : cut["end"]]:
            reducer.feed(raw)
        fed = cut["end"]
        count["requests"] += 1
        if cut["disguised"]:
            count["disguised, skipped"] += 1
            continue
        for mon in reducer.state.opponent.roster:
            note = f"@{one['game']}{one['player']} {mon.name}"
            if mon.phantom:
                count["phantom, skipped"] += 1
                continue
            real = next((p for p in cut["foes"] if p["name"] == mon.name), None) or next(
                (
                    p
                    for p in cut["foes"]
                    if to_id(mon.base_species) in (p["form"], to_id(p["base"]))
                ),
                None,
            )
            if real is None:
                wrong("no such foe", note)
                continue
            if real["name"] in cut["tainted"]:
                count["a name a disguised one was seen under, skipped"] += 1
                continue
            if real["fainted"]:
                continue
            place = "bench" if mon.active_slot is None else "active"
            see(
                one["game"],
                f"observation item, {place}",
                mon.item_known,
                mon.item,
                real["item"],
                note,
            )
            see(
                one["game"],
                f"observation ability, {place}",
                mon.ability is not None,
                mon.ability,
                real["ability"],
                note,
            )
            if mon.item_lost and real["item"]:
                wrong("item lost", note)
print(
    "RESULT "
    + json.dumps(
        {
            "input": "observation",
            "counts": dict(real_count),
            "planted": {k: v for k, v in planted.items() if k.startswith("WRONG")},
        }
    )
)
for line in examples:
    print("EX " + line[:500])
bad = any(name.startswith("WRONG") for name in real_count)
seen = all(
    any(name.startswith(f"WRONG observation {what}") for name in planted)
    for what in ("item", "ability")
)
sys.exit(1 if bad or not seen else 0)
