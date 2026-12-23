# ruff: noqa
"""THROWAWAY (trial branch only): the speed test's notebook from its first cell to its last at its own pins, in the full mode and not
the smoke, on a runner with no GPU. The service packs its batches as on an L4 (512 rows, 128 for the widest) and a tiny network
answers them row by row. Every change to what the owner runs is made here and printed as a PATCH line.

    python3 rehearsal.py NOTEBOOK     (in an empty directory, as root)
"""

import dataclasses, json, sys, time

T0 = time.monotonic()
cells = [
    "".join(c["source"]) for c in json.load(open(sys.argv[1]))["cells"] if c["cell_type"] == "code"
]
ns = {"__name__": "__main__"}


def patch(text, old, new, why):
    assert text.count(old) == 1, (text.count(old), old)
    print(
        "PATCH",
        why,
        "|",
        old.strip()[:110],
        "->",
        new.strip()[:110].replace("\n", " / "),
        flush=True,
    )
    return text.replace(old, new)


def after_checks():
    """Between the notebook's checks and its install."""
    st, root = ns["st"], ns["root"]
    service = root / "ml/areneon_ml/native_play/service.py"
    text = service.read_text()
    text = patch(
        text,
        "MIN_MIXED_ROWS = 2\n",
        "MIN_MIXED_ROWS = 2\n\n\ndef gpu_rows(width: int) -> int:\n    return 128 if width >= 1024 else 512\n\n\n",
        "the L4's rows per batch",
    )
    text = patch(
        text,
        "(b.max_candidates, b.rows) for b in",
        "(b.max_candidates, gpu_rows(b.max_candidates)) for b in",
        "the ring has the L4's rows",
    )
    text = patch(
        text,
        "        rows = self.inference.buckets[bucket].rows\n        batch: list",
        "        rows = gpu_rows(self.inference.buckets[bucket].max_candidates)\n        batch: list",
        "the packing has the L4's rows",
    )
    text = patch(
        text,
        "        _, _, probabilities = self.inference.forward_rows(role, bucket, queries)\n",
        "        each = [self.inference.forward_rows(role, bucket, [query])[2] for query in queries]\n        probabilities = torch.cat(each)\n",
        "the network answers row by row",
    )
    text = patch(
        text,
        '    if args.rows is not None:\n        out += ["--rows", str(args.rows)]\n',
        "",
        "the workers are not told the network's one row",
    )
    text = patch(
        text,
        '"--rows", type=int, default=None',
        '"--rows", type=int, default=1',
        "the network's own batch is one row",
    )
    text = patch(
        text,
        '"--rinv-checks", type=int, default=2_000',
        '"--rinv-checks", type=int, default=50',
        "fewer start checks, as in the smoke",
    )
    text = patch(
        text,
        '"--rinv-views", type=int, default=None',
        '"--rinv-views", type=int, default=4',
        "fewer start checks, as in the smoke",
    )
    service.write_text(text)
    loop = root / "ml/areneon_ml/loop/__main__.py"
    loop.write_text(
        patch(
            loop.read_text(),
            "            if on_gpu:\n                check_service_python(command)\n",
            "",
            "the loop does not ask the service's torch for a GPU; the service takes the CPU by itself",
        )
    )
    config = st.smoke_config(ns["config"], cpu=True)
    config["seeds"]["run_key"] = "speed-test-rehearsal"
    config["generation"]["games"] = 128
    for entry in config["generation"]["baseline_games"]:
        entry["games"] = 32
    print(
        "PATCH the config: tiny network, learner on the CPU, 128 + 32 games per opponent",
        flush=True,
    )
    ns["config"] = config
    plan = {**st.smoke_plan(ns["plan"]), "repeats": 3}
    print("PATCH the plan: the smoke's floors, with the three pairs of the real one", flush=True)
    ns["plan"] = plan
    step_of = st.checkpoint_step

    def checkpoint_step(stage):
        step = step_of(stage)
        return dataclasses.replace(step, argv=(*step.argv, "--no-memory-guard"))

    st.checkpoint_step = checkpoint_step
    print(
        "PATCH the training loop: --no-memory-guard, whose estimate is a real network's on a GPU",
        flush=True,
    )


for i, text in enumerate(cells):
    print(
        f"---- cell {i + 1} of {len(cells)}, minute {(time.monotonic() - T0) / 60:.1f}", flush=True
    )
    if i == 3 and "--skip-smoke" in sys.argv:
        print("PATCH the smoke cell is left out", flush=True)
        continue
    if i == 1:
        text = patch(
            text,
            "st.SMOKE_LIMITS if SMOKE_ONLY else st.FULL_LIMITS",
            "st.SMOKE_LIMITS",
            "a runner is smaller than the L4 machine",
        )
        text = patch(
            text,
            "st.gpu_index(np.shell, smoke_only=SMOKE_ONLY)",
            "st.gpu_index(np.shell, smoke_only=True)",
            "there is no GPU",
        )
    exec(compile(text, f"cell {i + 1}", "exec"), ns)
    if i == 0:
        ns["USE_DRIVE"] = False
        print("PATCH USE_DRIVE = False", flush=True)
    if i == 1:
        after_checks()

st, result = ns["st"], ns["result"]
found = result["both_regimes_together"] or {}
rows = found.get("pairs", [])
checks = {
    "a step failed": not ns["failures"],
    "three pairs": result["ratio"]["warm"]["pairs"] == 3,
    "compared, not refused": bool(found) and "refused" not in found,
    "together last, first, last": [p["together_first"] for p in rows] == [False, True, False],
    "every native run says its setting": sorted(str(r["regimes"]) for r in result["runs"])
    == ["None"] * 3 + ["apart"] * 3 + ["together"] * 3,
    "both extra runs": len(result["native_threads"] or {}) == 2
    and len(result["clock"]["showdown"]) == 2,
    "the workers' memory": all(found.get("workers_peak_mib", {"": 0}).values()),
    "phases of both ways": bool(result["native_phases"]) and bool(found.get("phases")),
    "no lost phase line": result["bad_phase_lines"] == 0,
    "no void run": result["void"] == {},
    "the load split": [len(m["load_seconds"]) for m in result["learner"].values()] == [2],
}
problems = [what for what, ok in checks.items() if not ok]
print(
    "REHEARSAL",
    json.dumps(
        {
            "problems": problems,
            "minutes": round((time.monotonic() - T0) / 60, 1),
            "characters": len(ns["text"]),
        }
    ),
    flush=True,
)
sys.exit(1 if problems else 0)
