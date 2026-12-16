"""A workflow dispatched by hand builds the commit it is dispatched on, and never writes a cache.

`native-module.yml`, `native-campaign.yml`, `native-seat-admission.yml` and `dataset-rebind.yml`
build exactly the commit they are dispatched on (`gh workflow run X --ref <branch or tag>`: no
`ref` input, a checkout with no `ref:`), so their jobs run in the dispatched ref's own cache scope
and no other branch's code can reach main's (CodeQL `actions/cache-poisoning/poisonable-step`
flags a checkout of a caller-chosen ref in a job that uses caches). They save no cache and run no
local action.

A workflow that did build a ref chosen by the caller (dispatched on main, checking out an input)
would run with main's cache scope, so code from an untrusted ref (a fork's pull request head)
could plant a cache entry that CI on main restores. No workflow does now; the guard below is kept
so one that comes back is held to two lines:

1. the ref is resolved and refused, before any checkout, unless it is on main or the head of a
   branch of this repository: the checkout takes the guarded commit, never the raw input;
2. no declared step can save a cache (only `actions/cache/restore`, no `cache` or
   `enable-cache` option, setup-node's package-manager cache off) and no local action runs
   (`uses: ./...` would be read from the ref).

Any workflow whose checkout names a `ref:` from its inputs, a step or a job it needs (a guard
job's output) is held to both; `test_no_workflow_builds_a_caller_chosen_ref` says there is none.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github/workflows").glob("*.y*ml"))
SAVING = ("actions/cache@", "actions/cache/save@")
CACHE_OPTIONS = ("cache", "enable-cache", "cache-dependency-path")


def steps_of(doc: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = doc.get("jobs") or {}
    return [step for job in jobs.values() for step in (job.get("steps") or [])]


def uses_of(step: dict[str, Any]) -> str:
    return str(step.get("uses") or "").strip().strip("'\"").lower()


def builds_a_caller_ref(doc: dict[str, Any]) -> bool:
    for step in steps_of(doc):
        ref = str((step.get("with") or {}).get("ref") or "")
        if uses_of(step).startswith("actions/checkout@") and any(
            m in ref for m in ("inputs.", "steps.", "needs.")
        ):
            return True
    return False


NATIVE_MODULE = ROOT / ".github/workflows/native-module.yml"
# The dispatched-commit workflows keep other inputs (counts, shards, a campaign), never a ref.
DISPATCHED_COMMIT = [
    ROOT / ".github/workflows" / name
    for name in ("native-campaign.yml", "native-seat-admission.yml", "dataset-rebind.yml")
]


def dispatched_commit_violations(doc: dict[str, Any]) -> list[str]:
    """A workflow that may take inputs but never a ref, and checks out the commit it runs on."""
    found = cache_scope_violations(doc, guarded=False)
    raw: dict[Any, Any] = doc
    trigger = raw.get("on", raw.get(True)) or {}
    inputs = (trigger.get("workflow_dispatch") or {}).get("inputs") or {}
    if "ref" in inputs:
        found.append("takes a ref input")
    checkouts = [s for s in steps_of(doc) if uses_of(s).startswith("actions/checkout@")]
    if not checkouts:
        found.append("checks out nothing")
    for step in checkouts:
        if "ref" in (step.get("with") or {}):
            found.append("checks out a named ref")
    if "inputs.ref" in yaml.safe_dump(doc):
        found.append("reads inputs.ref")
    return found


def own_commit_violations(doc: dict[str, Any]) -> list[str]:
    """A workflow that builds the commit it was dispatched on, and nothing a caller chooses."""
    found = cache_scope_violations(doc, guarded=False)
    # PyYAML reads the key `on` as True.
    raw: dict[Any, Any] = doc
    trigger = raw.get("on", raw.get(True)) or {}
    inputs = (trigger.get("workflow_dispatch") or {}).get("inputs") or {}
    if "ref" in inputs:
        found.append("takes a ref input")
    for step in steps_of(doc):
        if uses_of(step).startswith("actions/checkout@") and "ref" in (step.get("with") or {}):
            found.append("checks out a named ref")
    if any(name in str(step.get("run") or "") for step in steps_of(doc) for name in ("inputs.",)):
        found.append("reads an input in a script")
    jobs = doc.get("jobs") or {}
    scopes = [step.get("env") or {} for step in steps_of(doc)]
    scopes += [step.get("with") or {} for step in steps_of(doc)]
    scopes += [job.get("env") or {} for job in jobs.values()]
    scopes.append(doc.get("env") or {})
    if any("inputs." in str(v) for scope in scopes for v in scope.values()):
        found.append("reads an input in env or with")
    if inputs:
        found.append("declares inputs")
    return found


def cache_scope_violations(doc: dict[str, Any], *, guarded: bool = True) -> list[str]:
    found: list[str] = []
    checked_out = False
    need_guard = guarded
    guarded = not need_guard
    for step in steps_of(doc):
        target = uses_of(step)
        name = target.split("@")[0]
        options = step.get("with") or {}
        if target.startswith(("./", "../")):
            found.append(f"runs a local action {target}")
        if target.startswith(SAVING):
            found.append(f"can save a cache with {name}")
        for key in CACHE_OPTIONS:
            if key in options:
                found.append(f"{name} sets {key}")
        if (
            target.startswith("actions/setup-node@")
            and options.get("package-manager-cache") is not False
        ):
            found.append("actions/setup-node leaves package-manager-cache on")
        if target.startswith("actions/checkout@"):
            ref = str(options.get("ref") or "")
            if "inputs." in ref:
                found.append("checks out the raw input ref")
            if ("steps." in ref or "needs." in ref) and not guarded:
                found.append("checks out a guard output before the ref guard")
            checked_out = True
        if not checked_out and "branches-where-head" in str(step.get("run") or ""):
            guarded = True
    if need_guard and not guarded:
        found.append("has no ref guard before the checkout")
    return found


def load(path: Path) -> dict[str, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


REF_BUILDERS = [p for p in WORKFLOWS if builds_a_caller_ref(load(p))]
DISPATCHED = [*REF_BUILDERS, NATIVE_MODULE, *DISPATCHED_COMMIT]


def test_the_native_module_workflow_builds_only_its_own_commit() -> None:
    assert NATIVE_MODULE not in REF_BUILDERS
    assert own_commit_violations(load(NATIVE_MODULE)) == []
    # The cache-poisoning pattern is a checkout of a caller-chosen commit: none is left to name.
    steps = steps_of(load(NATIVE_MODULE))
    checkouts = [s for s in steps if uses_of(s).startswith("actions/checkout@")]
    assert len(checkouts) == 1
    assert checkouts[0]["with"] == {"submodules": True, "persist-credentials": False}


def test_no_workflow_builds_a_caller_chosen_ref() -> None:
    assert REF_BUILDERS == []


@pytest.mark.parametrize("path", DISPATCHED_COMMIT, ids=lambda p: p.name)
def test_a_dispatched_commit_workflow_takes_no_ref_and_checks_out_its_own_commit(
    path: Path,
) -> None:
    assert dispatched_commit_violations(load(path)) == []
    # No checkout names a ref; the plan job's SHA is the dispatched one.
    doc = load(path)
    jobs: dict[str, Any] = doc["jobs"]
    plan: dict[str, Any] = (jobs.get("plan") or {}).get("outputs") or {}
    if plan:
        assert plan["sha"] == "${{ github.sha }}"
    raw: dict[Any, Any] = doc
    assert "workflow_dispatch" in (raw.get("on", raw.get(True)) or {})


def test_dispatched_commit_violations_are_caught() -> None:
    bad = {
        "on": {
            "workflow_dispatch": {"inputs": {"ref": {"type": "string"}, "n": {"type": "string"}}}
        },
        "jobs": {
            "b": {
                "steps": [
                    {"uses": "actions/checkout@0", "with": {"ref": "${{ inputs.ref }}"}},
                    {"uses": "actions/cache/restore@0", "with": {"key": "k"}},
                ]
            }
        },
    }
    assert dispatched_commit_violations(bad) == [
        "checks out the raw input ref",
        "takes a ref input",
        "checks out a named ref",
        "reads inputs.ref",
    ]
    assert dispatched_commit_violations(doc_of({"run": "true"})) == ["checks out nothing"]
    ok = doc_of({"uses": "actions/checkout@0", "with": {"submodules": True}})
    assert dispatched_commit_violations(ok) == []


def test_the_dataset_rebind_workflow_neither_saves_nor_restores_a_cache() -> None:
    # CodeQL flags a restore too (poisonable-step), after a dispatched ref is checked out.
    for step in steps_of(load(ROOT / ".github/workflows/dataset-rebind.yml")):
        assert not uses_of(step).startswith("actions/cache")


@pytest.mark.parametrize("path", DISPATCHED, ids=lambda p: p.name)
def test_a_ref_builder_has_read_only_permissions(path: Path) -> None:
    doc = load(path)
    assert doc.get("permissions") == {"contents": "read"}
    assert all("permissions" not in job for job in doc["jobs"].values())


@pytest.mark.parametrize("path", DISPATCHED, ids=lambda p: p.name)
def test_a_ref_builder_pins_every_action_by_sha(path: Path) -> None:
    for step in steps_of(load(path)):
        target = str(step.get("uses") or "")
        if target:
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", target), target


@pytest.mark.parametrize("path", DISPATCHED, ids=lambda p: p.name)
def test_a_ref_builder_never_inlines_an_input_into_a_script(path: Path) -> None:
    for step in steps_of(load(path)):
        assert "${{ inputs." not in str(step.get("run") or "")


@pytest.mark.parametrize("path", REF_BUILDERS, ids=lambda p: p.name)
def test_a_ref_builder_guards_the_ref_and_only_restores_caches(path: Path) -> None:
    assert cache_scope_violations(load(path)) == []


def test_own_commit_violations_are_caught() -> None:
    bad = {
        "on": {"workflow_dispatch": {"inputs": {"ref": {"type": "string"}}}},
        "jobs": {
            "b": {
                "steps": [
                    {"uses": "actions/checkout@0", "with": {"ref": "main"}},
                    {"run": "echo ${{ inputs.ref }}"},
                    {"uses": "actions/cache@0"},
                    {"run": "true", "env": {"X": "${{ inputs.x }}"}},
                    {"uses": "actions/foo@0", "with": {"y": "${{ inputs.y }}"}},
                ]
            }
        },
    }
    assert own_commit_violations(bad) == [
        "can save a cache with actions/cache",
        "takes a ref input",
        "checks out a named ref",
        "reads an input in a script",
        "reads an input in env or with",
        "declares inputs",
    ]


def composite_keys(name: str) -> list[str]:
    doc = load(ROOT / f".github/actions/{name}/action.yml")
    steps = doc["runs"]["steps"]
    return [str(s["with"]["key"]) for s in steps if uses_of(s).startswith("actions/cache@")]


@pytest.mark.parametrize("path", DISPATCHED, ids=lambda p: p.name)
def test_the_restored_keys_are_the_keys_ci_saves(path: Path) -> None:
    restored = [
        str(s["with"]["key"])
        for s in steps_of(load(path))
        if uses_of(s).startswith("actions/cache/restore@")
        and ("pnpm-store" in str(s["with"]["key"]) or "showdown" in str(s["with"]["key"]))
    ][:2]
    pnpm = [k.replace("steps.store.", "steps.pnpm-store.") for k in composite_keys("pnpm-install")]
    showdown = [k.replace("steps.pin.", "steps.showdown-pin.") for k in composite_keys("showdown")]
    if path.name == "dataset-rebind.yml":
        assert restored == []  # it uses no cache at all
        return
    assert restored == pnpm + showdown


GUARD = {"name": "guard", "id": "ref", "run": "gh api repos/x/commits/$sha/branches-where-head"}
CHECKOUT = {"uses": "actions/checkout@0", "with": {"ref": "${{ steps.ref.outputs.sha }}"}}


def doc_of(*steps: dict[str, Any]) -> dict[str, Any]:
    return {"jobs": {"build": {"steps": list(steps)}}}


def test_a_guarded_restore_only_workflow_passes() -> None:
    restore = {"uses": "actions/cache/restore@0", "with": {"key": "k", "path": "p"}}
    node = {"uses": "actions/setup-node@0", "with": {"package-manager-cache": False}}
    assert cache_scope_violations(doc_of(GUARD, CHECKOUT, node, restore)) == []


def test_saving_caches_are_caught_in_any_spelling() -> None:
    steps: list[dict[str, Any]] = [
        {"uses": "actions/cache@0"},
        {"uses": '"actions/cache/save@0"'},
        {"uses": "Actions/Cache@0"},
        {"uses": "astral-sh/setup-uv@0", "with": {"enable-cache": True}},
        {"uses": "actions/setup-python@0", "with": {"cache": "pip"}},
    ]
    assert cache_scope_violations(doc_of(GUARD, CHECKOUT, *steps)) == [
        "can save a cache with actions/cache",
        "can save a cache with actions/cache/save",
        "can save a cache with actions/cache",
        "astral-sh/setup-uv sets enable-cache",
        "actions/setup-python sets cache",
    ]


def test_local_actions_and_setup_node_defaults_are_caught() -> None:
    steps: list[dict[str, Any]] = [
        {"uses": "'./.github/actions/x'"},
        {"uses": "../y"},
        {"uses": "actions/setup-node@0"},
    ]
    assert cache_scope_violations(doc_of(GUARD, CHECKOUT, *steps)) == [
        "runs a local action ./.github/actions/x",
        "runs a local action ../y",
        "actions/setup-node leaves package-manager-cache on",
    ]


def test_a_job_output_checkout_is_held_to_the_guard() -> None:
    needs = {"uses": "actions/checkout@0", "with": {"ref": "${{ needs.plan.outputs.sha }}"}}
    assert builds_a_caller_ref(doc_of(needs))
    assert cache_scope_violations(doc_of(needs)) == [
        "checks out a guard output before the ref guard",
        "has no ref guard before the checkout",
    ]
    assert cache_scope_violations(doc_of(GUARD, needs)) == []


def test_an_unguarded_or_raw_ref_checkout_is_caught() -> None:
    raw = {"uses": "actions/checkout@0", "with": {"ref": "${{ inputs.ref }}"}}
    assert cache_scope_violations(doc_of(raw)) == [
        "checks out the raw input ref",
        "has no ref guard before the checkout",
    ]
    assert cache_scope_violations(doc_of(CHECKOUT, GUARD)) == [
        "checks out a guard output before the ref guard",
        "has no ref guard before the checkout",
    ]
