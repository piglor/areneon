"""For a time measurement only: the damage kind's evidence again under its hit-steps kind."""

import json
import sys

source, target = sys.argv[1:]
OLD, NEW = "kind:damage", "kind:damage_hit_steps"
with open(source) as lines, open(target, "w") as out:
    for line in lines:
        value = json.loads(line)
        entity, pair = value.get("entity"), value.get("pair")
        if entity:
            kinds = entity["kinds"]
            more = [{**kind, "kind": NEW} for kind in kinds if kind["kind"] == OLD]
            out.write(json.dumps({"entity": {**entity, "kinds": kinds + more}}) + "\n")
            if entity["id"] == OLD:
                out.write(json.dumps({"entity": {**entity, "id": NEW}}) + "\n")
            continue
        out.write(line)
        if pair and OLD in (pair["a"], pair["b"]):
            swap = {key: NEW if pair[key] == OLD else pair[key] for key in ("a", "b")}
            out.write(json.dumps({"pair": {**pair, **swap}}) + "\n")
