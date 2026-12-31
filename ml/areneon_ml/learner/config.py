"""The TrainingRunConfig reader (ADR-010 §5).

The record is reviewed JSON, validated against the contract first and then
against the six rules the profile cannot say (they are the TS reader's too):
the attention heads divide the token width, a Team Preview order cannot name
more positions than a side holds (both checked by ``ModelConfig``), and each
scripted baseline is listed once, a warm start (both roles, or the Battle role alone)
names different checkpoints, and a value warm-up and a KL anchor each need a warm start, and a
population obeys its own rules (shares sum to 10^6, bounds contain their starting values, ...).
Real-valued settings are stored as integers in millionths (``_micro``) or
billionths (``_nano``); this module is the one place that turns them into
floats, by one exact division. The record is named only by ``run_config_hash``,
the SHA-256 of its JCS bytes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from areneon_contracts.backend_admission import ENTITY_ROUTING
from areneon_contracts.contracts import ContractError, jcs, sha256_hex, validate

from areneon_ml.model.network import ConfigError, ModelConfig
from areneon_ml.model.options import AUX_MOVE_HEAD, AUX_OPPONENT_HEADS, SHARED_TRUNK, is_set

PERMILLE = 1000
MICRO = 1_000_000
NANO = 1_000_000_000


class RunConfigError(ValueError):
    """A TrainingRunConfig is not usable."""


@dataclass(frozen=True)
class Baseline:
    actor: str
    policy_id: str
    games: int


@dataclass(frozen=True)
class GenerationSettings:
    games: int
    baselines: tuple[Baseline, ...]
    excluded_abilities: tuple[str, ...]
    max_turns: int
    n_parallel: int
    preview_ms: int
    battle_ms: int
    handshake_timeout_ms: int
    max_line_bytes: int
    #: ``generation.play.temperature_ppm`` (ADR-023 section 1): the frozen pair samples, and the
    #: learner scores every policy term, at this temperature (1 to 999,999 millionths); ``None``
    #: is temperature 1 (the field absent), which leaves every value as it was.
    temperature_ppm: int | None = None
    #: ``generation.search_labels`` (ADR-026 erratum E2): the label search config's hash and the
    #: first generation whose games are labelled; ``None`` when absent.
    search_config_hash: str | None = None
    search_start_generation: int | None = None
    #: ``generation.inference.max_batch`` (ADR-028 section 2 F2): the policy worker answers up to
    #: this many queued queries in one forward pass; ``None`` is batch 1 (the field absent).
    inference_max_batch: int | None = None
    #: ``generation.inference.device`` (ADR-030 step 4, #1458): ``"cuda"`` when the batched forward
    #: pass runs on a GPU worker of ``ml/gpu-env``; ``None`` is the CPU (the field absent).
    inference_device: str | None = None


@dataclass(frozen=True)
class LinearSchedule:
    """``learning_rate_schedule`` of kind ``linear`` (ADR-010 erratum A1), in exact integers."""

    start_micro: int
    final_micro: int
    generations: int

    def rate_micro(self, update: int) -> int:
        """The rate of learner update ``update`` (from 0) in millionths.

        ``start + trunc((final - start) * min(t, generations) / generations)``: integer
        arithmetic, truncation toward zero, exactly ``final`` from update ``generations`` on.
        """
        if update < 0:
            raise RunConfigError("a learner update index counts from 0")
        delta = (self.final_micro - self.start_micro) * min(update, self.generations)
        step = abs(delta) // self.generations
        return self.start_micro + (step if delta >= 0 else -step)

    def rate(self, update: int) -> float:
        """``rate_micro`` as the optimiser's float: the one division by 10^6 for the schedule."""
        return self.rate_micro(update) / MICRO


@dataclass(frozen=True)
class AnchorBeta:
    """One KL weight in millionths and its schedule (ADR-019 section 4, ADR-010 erratum A2 item 3).

    ``beta_micro(t)`` is ``kl_micro`` for a constant schedule and, for a linear one,
    ``kl_micro + trunc((final - kl_micro) * min(t, generations) / generations)`` in exact integers
    (the rule of ``LinearSchedule``, started from ``kl_micro``). ``t`` is the anchor update index
    from 0; the trainer decides what it counts (see ``Learner.anchor_beta_micro``).
    """

    kl_micro: int
    schedule: LinearSchedule | None

    def beta_micro(self, t: int) -> int:
        if self.schedule is None:
            if t < 0:
                raise RunConfigError("a learner update index counts from 0")
            return self.kl_micro
        return self.schedule.rate_micro(t)


@dataclass(frozen=True)
class AnchorSettings(AnchorBeta):
    """``ppo.anchor``: the weight on every decision, and with ``threatened`` (ADR-010 erratum
    A11.2) a separate weight on Threatened decisions (``kl_micro`` may then be 0)."""

    threatened: AnchorBeta | None = None


@dataclass(frozen=True)
class SearchDistillSettings:
    """``ppo.search_distill`` (ADR-026 erratum E2 decision 8, ADR-010 erratum A10, #1291)."""

    coef_micro: int  # lambda, in millionths
    c_scale_micro: int  # the logit gap the best searched candidate gains over the worst
    min_spread_ppm: int  # a label with a smaller q_max - q_min is not used
    aggregate_generations: int  # label streams of the current and the previous N - 1 generations


def oldest_labels(generation: int, aggregate_generations: int) -> int:
    """The oldest generation whose labels ``generation`` trains on, before the start of labelling
    is applied. The loop verifies every generation from there whole, so none may be pruned."""
    return generation - aggregate_generations + 1


@dataclass(frozen=True)
class ImitationSettings:
    """``ppo.imitation`` (ADR-010 erratum A11.3, #1367): the teacher imitation mix.

    ``coef_micro_at(t)`` is lambda_im in millionths at policy update ``t`` (the anchor's rule:
    ``coef_micro`` for a constant schedule, else the linear one in exact integers).
    """

    training_set_hash: str
    coef_micro: int
    share_ppm: int
    schedule: LinearSchedule | None

    def coef_micro_at(self, t: int) -> int:
        if self.schedule is None:
            if t < 0:
                raise RunConfigError("a learner update index counts from 0")
            return self.coef_micro
        return self.schedule.rate_micro(t)

    def steps(self, battle_steps: int, available: int) -> int:
        """K = floor(share_ppm * N_battle / 10^6), at most the teacher set's size."""
        return min(self.share_ppm * battle_steps // MICRO, available)


@dataclass(frozen=True)
class ShapingSettings:
    """``ppo.shaping`` (ADR-010 erratum A11.1, #1365): the potential's weight in millionths."""

    coef_micro: int  # w, in millionths


@dataclass(frozen=True)
class AuxMovesSettings:
    """``ppo.aux_moves`` (ADR-010 erratum A12.2, #1384): the move-reveal term's weight."""

    coef_micro: int  # coef, in millionths


@dataclass(frozen=True)
class UniformKlSettings:
    """``ppo.uniform_kl`` (ADR-010 erratum A14.1, #1433): the zero-avoiding term's weight.

    ``coef_micro_at(t)`` is lambda in millionths at policy update ``t`` (the anchor's rule:
    ``coef_micro`` for a constant schedule, else the linear one in exact integers).
    """

    coef_micro: int
    schedule: LinearSchedule | None

    def coef_micro_at(self, t: int) -> int:
        if self.schedule is None:
            if t < 0:
                raise RunConfigError("a learner update index counts from 0")
            return self.coef_micro
        return self.schedule.rate_micro(t)


@dataclass(frozen=True)
class AuxOpponentSettings:
    """``ppo.aux_opponent`` (ADR-010 erratum A14.2, #1434): each opponent head's weight in
    millionths; a head without a key has no term (and no labels are read for it)."""

    action_micro: int | None = None
    item_micro: int | None = None
    ability_micro: int | None = None

    def coef_micro(self, head: str) -> int | None:
        found: int | None = getattr(self, f"{head}_micro")
        return found

    @property
    def heads(self) -> tuple[str, ...]:
        return tuple(h for h in ("action", "item", "ability") if self.coef_micro(h) is not None)


@dataclass(frozen=True)
class PPOSettings:
    epochs: int
    minibatch_size: int
    learning_rate: float
    discount: float
    gae_lambda: float
    clip: float
    value_coef: float
    entropy_coef: float
    max_grad_norm: float
    adam_beta1: float
    adam_beta2: float
    adam_eps: float
    normalize_advantages: bool
    target_kl: float | None
    # None for an absent or ``constant`` schedule: the optimiser keeps ``learning_rate``
    schedule: LinearSchedule | None
    # ``ppo.value_warmup.generations`` (ADR-019 section 4): the learner updates, from the first,
    # that train the value head only. None when absent (normal PPO throughout).
    value_warmup: int | None = None
    # ``ppo.anchor`` (ADR-019 section 4): None when absent (no anchor term).
    anchor: AnchorSettings | None = None
    # ``ppo.entropy_schedule`` of kind ``linear`` (ADR-023 section 3, #1048), started from
    # ``entropy_coef_micro``: None when absent or ``constant`` (``entropy_coef`` for every update).
    entropy_schedule: LinearSchedule | None = None
    # ``ppo.preview_bootstrap_micro`` (ADR-010 erratum A4 item 3, #1005): the weight, in
    # millionths, of the frozen Battle value in the Preview return. None when absent; 0 is
    # today's rule (the trainer divides by ``MICRO`` where it uses it, as for the anchor's beta).
    preview_bootstrap_micro: int | None = None
    # ``ppo.search_distill`` (ADR-026 erratum E2): None when absent (no distillation term).
    search_distill: SearchDistillSettings | None = None
    # ``ppo.imitation`` (ADR-010 erratum A11.3): None when absent (no imitation term).
    imitation: ImitationSettings | None = None
    # ``ppo.shaping`` (ADR-010 erratum A11.1): None when absent (the score is the only reward).
    shaping: ShapingSettings | None = None
    # ``ppo.aux_moves`` (ADR-010 erratum A12.2): None when absent (no move-reveal term).
    aux_moves: AuxMovesSettings | None = None
    # ``ppo.uniform_kl`` (ADR-010 erratum A14.1): None when absent (no zero-avoiding term).
    uniform_kl: UniformKlSettings | None = None
    # ``ppo.aux_opponent`` (ADR-010 erratum A14.2): None when absent (no opponent-head terms).
    aux_opponent: AuxOpponentSettings | None = None
    # ``ppo.mirrored_passes.old_probability``: "picture" or "played" (see the trainer's
    # ``_picture_log_probs``). None when absent: every pass shows each decision as it was played.
    mirrored_passes: str | None = None


@dataclass(frozen=True)
class SheetRegimes:
    """``sheet_regimes`` (ADR-027 section 5, #1153): the closed format is ``format_id``."""

    open_format: str
    closed_share_ppm: int
    open_only_generations: int
    closed_sheet_source: str


@dataclass(frozen=True)
class RunConfig:
    """A validated TrainingRunConfig and its hash.

    ``team_dataset`` says the record names a generated team dataset (the Node side
    reads and verifies it; this reader only needs to know whether to start that script).
    """

    lineage_id: str
    format_id: str
    run_key: str
    init_preview: int
    init_battle: int
    learner_seed: int
    model: ModelConfig
    generation: GenerationSettings
    ppo: PPOSettings
    device: str
    threads: int
    team_dataset: bool
    #: ``warm_start`` (ADR-010 erratum A2): the cloned checkpoint id of each warm-started role
    #: (both roles, or ``battle`` alone, #1165), or ``None`` for the seeded
    #: initialisation. The loop checks the files; this reader checks the ids.
    warm_start: Mapping[str, str] | None
    #: ``population`` is present (ADR-021): the record describes a population ladder. The
    #: population loop driver (slice 5) runs it; the reader checks the rules.
    population: bool
    raw: dict[str, Any]
    hash: str
    #: ``sheet_regimes`` (ADR-027 5a): the run trains on open-sheet and closed-sheet games; ``None``
    #: is a single-format run, whose every value and byte is as it was.
    sheet_regimes: SheetRegimes | None = None
    #: ``learner.cuda_graphs``: the learner replays its steps and scoring passes as CUDA graphs
    #: (bit-identical to the eager path); absent is ``False``, the eager path.
    cuda_graphs: bool = False
    #: ``start_from``: the stored generation of an earlier run that this run starts from, or
    #: ``None``. The loop checks the files (``loop/start_point.py``).
    start_from: Mapping[str, Any] | None = None

    @property
    def games_key(self) -> str:
        """What the games are drawn from: ``seeds.games_key``, or without it the run key."""
        return str(self.raw["seeds"].get("games_key", self.run_key))

    @property
    def data_class(self) -> str:
        """The class of what the run makes: ``private`` as a whole once it trains on public or
        own teams, because its networks learned from them; else ``synthetic``."""
        named = "private_pool" in self.raw or "public_teams" in self.raw
        return "private" if named else "synthetic"


def _schedule(ppo: dict[str, Any]) -> LinearSchedule | None:
    found = ppo.get("learning_rate_schedule")
    if found is None or found["kind"] == "constant":
        return None
    return LinearSchedule(ppo["learning_rate_micro"], found["final_micro"], found["generations"])


def _entropy_schedule(ppo: dict[str, Any]) -> LinearSchedule | None:
    found = ppo.get("entropy_schedule")
    if found is None or found["kind"] == "constant":
        return None
    return LinearSchedule(ppo["entropy_coef_micro"], found["final_micro"], found["generations"])


def _anchor_beta(found: dict[str, Any]) -> tuple[int, LinearSchedule | None]:
    schedule = found["schedule"]
    if schedule["kind"] == "constant":
        return found["kl_micro"], None
    return found["kl_micro"], LinearSchedule(
        found["kl_micro"], schedule["final_micro"], schedule["generations"]
    )


def _anchor(ppo: dict[str, Any]) -> AnchorSettings | None:
    found = ppo.get("anchor")
    if found is None:
        return None
    threatened = found.get("threatened")
    return AnchorSettings(
        *_anchor_beta(found),
        None if threatened is None else AnchorBeta(*_anchor_beta(threatened)),
    )


#: Feature sets whose rows carry ``threats``, ``speeds`` and ``foe_priorities``, which the
#: Threatened flag of ``ppo.anchor.threatened`` reads (ADR-010 erratum A11.2). Held equal to the
#: TS reader's list by a test.
THREAT_ROW_FEATURE_SETS = ("probe-damage/2", "probe-outcome/1")


def _check_threatened_anchor(raw: dict[str, Any]) -> None:
    """The rules of ``ppo.anchor.threatened`` the profile cannot say (TS twin:
    ``checkThreatenedAnchor``)."""
    anchor = raw["ppo"].get("anchor")
    if anchor is None:
        return
    if "threatened" not in anchor:
        if anchor["kl_micro"] < 1:
            raise RunConfigError(
                "training-run-config: ppo.anchor.kl_micro 0 means no anchor outside Threatened "
                "decisions: it needs ppo.anchor.threatened"
            )
        return
    features = raw["model"].get("encoder", {}).get("options", {}).get("candidate_features", {})
    if features.get("feature_set") not in THREAT_ROW_FEATURE_SETS:
        raise RunConfigError(
            "training-run-config: ppo.anchor.threatened reads the threats, speeds and "
            "foe_priorities rows: it needs candidate_features of probe-damage/2 or probe-outcome/1"
        )


#: Feature sets whose value head reads no candidate row (ADR-026 E2 decision 7): ``/2`` and ``/3``
#: pool the rows into the tokens. The sheet set's value reads none either, but it needs the
#: ``opponent_sheet`` option, which search distillation refuses.
#: Held equal to the TS reader's list by a test.
VALUE_FREE_FEATURE_SETS = ("probe-damage/1", "probe-damage/4", "probe-damage-belief/1")


def _search_distill(ppo: dict[str, Any]) -> SearchDistillSettings | None:
    found = ppo.get("search_distill")
    if found is None:
        return None
    return SearchDistillSettings(
        found["coef_micro"],
        found["c_scale_micro"],
        found["min_spread_ppm"],
        found["aggregate_generations"],
    )


def _imitation(ppo: dict[str, Any]) -> ImitationSettings | None:
    found = ppo.get("imitation")
    if found is None:
        return None
    schedule = found["schedule"]
    return ImitationSettings(
        found["training_set_hash"],
        found["coef_micro"],
        found["share_ppm"],
        None
        if schedule["kind"] == "constant"
        else LinearSchedule(found["coef_micro"], schedule["final_micro"], schedule["generations"]),
    )


def _check_imitation(raw: dict[str, Any]) -> None:
    """The rules of ``ppo.imitation`` the profile cannot say (TS ``readTrainingRunConfig``)."""
    if "imitation" not in raw["ppo"]:
        return
    if "warm_start" not in raw:
        raise RunConfigError(
            "training-run-config: ppo.imitation needs warm_start with a battle checkpoint: "
            "the term pulls toward the source the clone came from"
        )


def _shaping(ppo: dict[str, Any]) -> ShapingSettings | None:
    found = ppo.get("shaping")
    return None if found is None else ShapingSettings(found["coef_micro"])


def _uniform_kl(ppo: dict[str, Any]) -> UniformKlSettings | None:
    found = ppo.get("uniform_kl")
    if found is None:
        return None
    schedule = found["schedule"]
    return UniformKlSettings(
        found["coef_micro"],
        None
        if schedule["kind"] == "constant"
        else LinearSchedule(found["coef_micro"], schedule["final_micro"], schedule["generations"]),
    )


def _aux_moves(ppo: dict[str, Any]) -> AuxMovesSettings | None:
    found = ppo.get("aux_moves")
    return None if found is None else AuxMovesSettings(found["coef_micro"])


def _aux_opponent(ppo: dict[str, Any]) -> AuxOpponentSettings | None:
    found = ppo.get("aux_opponent")
    if found is None:
        return None
    return AuxOpponentSettings(
        found.get("action_micro"), found.get("item_micro"), found.get("ability_micro")
    )


def _check_aux_opponent(raw: dict[str, Any], model: ModelConfig) -> None:
    """``ppo.aux_opponent`` needs the heads and the heads need it (ADR-010 erratum A14.2)."""
    head = is_set(model.options, AUX_OPPONENT_HEADS)
    term = "aux_opponent" in raw["ppo"]
    if term and not head:
        raise RunConfigError(
            "training-run-config: ppo.aux_opponent needs model.options.aux_opponent_heads "
            "(the term trains the heads)"
        )
    if term and not raw["ppo"]["aux_opponent"]:
        raise RunConfigError(
            "training-run-config: ppo.aux_opponent needs at least one of action_micro, "
            "item_micro, ability_micro"
        )
    if head and not term:
        raise RunConfigError(
            "training-run-config: model.options.aux_opponent_heads needs ppo.aux_opponent "
            "(heads nothing trains are refused)"
        )


def _check_aux_moves(raw: dict[str, Any], model: ModelConfig) -> None:
    """``ppo.aux_moves`` needs the head, and a head needs the term (ADR-010 erratum A12.2)."""
    head = is_set(model.options, AUX_MOVE_HEAD)
    term = "aux_moves" in raw["ppo"]
    if term and not head:
        raise RunConfigError(
            "training-run-config: ppo.aux_moves needs model.options.aux_move_head "
            "(the term trains the head)"
        )
    if head and not term:
        raise RunConfigError(
            "training-run-config: model.options.aux_move_head needs ppo.aux_moves "
            "(a head nothing trains is refused)"
        )


def _check_search_distillation(raw: dict[str, Any]) -> None:
    """The rules of the two search blocks that the profile cannot say."""
    labels = raw["generation"].get("search_labels")
    distill = raw["ppo"].get("search_distill")

    def fail(message: str) -> None:
        raise RunConfigError(f"training-run-config: {message}")

    if (labels is None) != (distill is None):
        fail("generation.search_labels and ppo.search_distill come together or not at all")
    if labels is None:
        return
    if "population" in raw:
        fail("search distillation cannot be combined with a population (no per-member labels)")
    if "warm_start" not in raw:
        fail("search distillation needs warm_start (a Battle network cloned from the teacher)")
    warmup = raw["ppo"].get("value_warmup")
    if warmup is None:
        fail(
            "search distillation needs ppo.value_warmup: "
            "a cloned value head is untrained until the warm-up ends"
        )
    elif labels["start_generation"] < warmup["generations"] + 1:
        fail(
            "generation.search_labels.start_generation must be at least "
            "ppo.value_warmup.generations + 1"
        )
    options = raw["model"].get("encoder", {}).get("options", {})
    if "opponent_sheet" in options:
        fail("search distillation cannot be combined with the opponent_sheet encoder option")
    features = options.get("candidate_features", {}).get("feature_set")
    if features is not None and features not in VALUE_FREE_FEATURE_SETS:
        fail(
            f"search distillation cannot be combined with candidate feature set {features}: "
            "its value reads candidate rows"
        )
    if "team_dataset" not in raw:
        fail("search distillation needs a team_dataset: the belief prior is generator-matched")


def _check_backends(raw: dict[str, Any]) -> None:
    """``generation.backends`` (TS ``checkBackends``): the battle backend first, then at most the
    probe, which needs a candidate feature set; and (ADR-031 erratum E31.1) routing_format 2 on the
    provisional tier needs ``experiment_arm``."""
    backends = raw["generation"].get("backends", [])
    kinds = [backend["kind"] for backend in backends]
    if kinds not in ([], ["battle-native"], ["battle-native", "probe-native"]):
        raise RunConfigError(
            "training-run-config: generation.backends: the battle-native entry comes first, and "
            "one probe-native entry may follow it"
        )
    options = raw["model"].get("encoder", {}).get("options", {})
    if "probe-native" in kinds and "candidate_features" not in options:
        raise RunConfigError(
            "training-run-config: generation.backends: a probe-native entry needs the "
            "candidate_features encoder option (nothing else asks the probe)"
        )
    for backend in backends:
        if (
            backend.get("routing_format") == ENTITY_ROUTING
            and backend["tier"] == "provisional"
            and raw.get("experiment_arm") is not True
        ):
            raise RunConfigError(
                "training-run-config: generation.backends: routing_format 2 on the provisional "
                "tier needs experiment_arm"
            )


def _sheet_regimes(raw: dict[str, Any]) -> SheetRegimes | None:
    """``sheet_regimes`` and the rules the profile cannot say (TS ``checkSheetRegimes``).

    Whether ``open_format``'s rules record is open and the pair passes the sheet-variant check is
    asked of the engine where one is loaded (``resolveRegimes``); this reader checks the shape.
    """
    found = raw.get("sheet_regimes")
    if found is None:
        return None

    def fail(message: str) -> None:
        raise RunConfigError(f"training-run-config: sheet_regimes: {message}")

    if found["open_format"] == raw["format_id"]:
        fail("open_format must be another format than format_id (the closed target format)")
    named = "opponent_sheet" in raw["model"].get("encoder", {}).get("options", {})
    if found["closed_sheet_source"] == "belief" and not named:
        fail(
            "closed_sheet_source belief is accepted once the opponent_sheet encoder option "
            "names the belief source"
        )
    if "population" in raw:
        fail("cannot be combined with a population (its records are version 2)")
    if "search_labels" in raw["generation"]:
        fail(
            "cannot be combined with generation.search_labels (the search plays the closed format)"
        )
    if named and found["closed_sheet_source"] != "belief":
        fail(
            "cannot be combined with the opponent_sheet encoder option unless "
            "closed_sheet_source is belief (the revealed-only/1 block of a mixed run is built by "
            "no run yet)"
        )
    return SheetRegimes(
        found["open_format"],
        found["closed_share_ppm"],
        found["open_only_generations"],
        found["closed_sheet_source"],
    )


def _check_private_teams(raw: dict[str, Any]) -> None:
    """The rules of ``private_pool`` and ``public_teams`` (TS ``checkPrivateTeams``)."""

    def fail(message: str) -> None:
        raise RunConfigError(f"training-run-config: {message}")

    if "private_pool" in raw and not raw["lineage_id"].startswith("private-"):
        fail("private_pool: the lineage_id of such a run starts with private-")
    for field in ("private_pool", "public_teams"):
        if field not in raw:
            continue
        if "team_dataset" not in raw:
            fail(f"{field}: needs a team_dataset: the teams are drawn beside generated ones")
        if "population" in raw:
            fail(f"{field}: cannot be combined with a population")
        if "search_labels" in raw["generation"]:
            fail(f"{field}: cannot be combined with generation.search_labels")
    public = raw.get("public_teams", {})
    owner = raw.get("private_pool", {})
    if owner.get("share_permille", 0) + public.get("share_permille", 0) > PERMILLE:
        fail("private_pool and public_teams: the shares together are above 1000")
    sources = [entry["source_id"] for entry in public.get("source_weights", [])]
    if sources != sorted(set(sources)):
        fail("public_teams: source_weights must be sorted by source_id and unique")


_START_FIELDS = (
    "learning_rate_micro",
    "entropy_coef_micro",
    "epochs",
    "clip_micro",
    "target_kl_micro",
)
_SHARE_FIELDS = ("ladder_ppm", "self_play_ppm", "past_pool_ppm")


def _check_population(raw: dict[str, Any]) -> None:
    """The population rules the profile cannot say (ADR-021 §2, §3, §6), as in the TS reader."""

    def fail(message: str) -> None:
        raise RunConfigError(f"training-run-config: population: {message}")

    pop, ppo = raw["population"], raw["ppo"]
    shares = pop["shares"]
    if sum(shares[f] for f in _SHARE_FIELDS) != MICRO:
        fail("the opponent shares must sum to 1000000")
    if pop["selection"]["min_roots"] > pop["members"]:
        fail("selection.min_roots cannot exceed members")
    if pop["past_pool"]["max_past_per_member"] > pop["past_pool"]["max_size"]:
        fail("past_pool.max_past_per_member cannot exceed past_pool.max_size")
    overrides = pop.get("member_ppo", [])
    for i, entry in enumerate(overrides):
        if entry["member"] >= pop["members"]:
            fail("member_ppo names a member at or above members")
        if i > 0 and entry["member"] <= overrides[i - 1]["member"]:
            fail("member_ppo must be sorted by member and unique")
        if "target_kl_micro" in entry and "target_kl_micro" not in ppo:
            fail("member_ppo target_kl_micro needs ppo.target_kl_micro")
    bounds = pop["explore"]["bounds"]
    if "target_kl_micro" in bounds and "target_kl_micro" not in ppo:
        fail("explore.bounds.target_kl_micro needs ppo.target_kl_micro")

    def within(name: str, value: int | None, bound: dict[str, int] | None) -> None:
        if value is None or bound is None:
            return
        if not bound["min"] <= value <= bound["max"]:
            fail(f"explore.bounds.{name} must contain its starting value")

    by_member = {entry["member"]: entry for entry in overrides}
    for member in range(pop["members"]):
        override = by_member.get(member, {})
        for name in _START_FIELDS:
            within(name, override.get(name, ppo.get(name)), bounds.get(name))
    for name in _SHARE_FIELDS:
        within(name, shares[name], bounds.get(name))


def _check_inference(raw: dict[str, Any]) -> None:
    """The rules of ``generation.inference`` the profile cannot say (ADR-028 section 2 F2)."""
    inference = raw["generation"].get("inference")
    if inference is None:
        return
    if inference["max_batch"] > raw["generation"]["n_parallel"]:
        raise RunConfigError(
            f"training-run-config: generation.inference.max_batch {inference['max_batch']} "
            f"cannot exceed generation.n_parallel {raw['generation']['n_parallel']}"
        )
    if "population" in raw:
        raise RunConfigError(
            "training-run-config: generation.inference cannot be combined with a population "
            "(the population run plays batch 1)"
        )
    if "search_labels" in raw["generation"]:
        raise RunConfigError(
            "training-run-config: generation.inference cannot be combined with "
            "generation.search_labels (labels are training targets and stay batch-1 "
            "functions of the Episode)"
        )


def _check_learner(raw: dict[str, Any]) -> None:
    """``learner.cuda_graphs`` needs a CUDA learner, which a population (its learner runs on the
    host) does not have."""
    if "cuda_graphs" not in raw["learner"]:
        return
    if raw["learner"]["device"] != "cuda":
        raise RunConfigError(
            "training-run-config: learner.cuda_graphs needs learner.device cuda "
            "(CUDA graphs exist only on a CUDA device)"
        )
    if "population" in raw:
        raise RunConfigError(
            "training-run-config: learner.cuda_graphs cannot be combined with a population "
            "(the population learner runs on the host)"
        )


#: Feature sets whose rows ``model.mirror`` can swap (TS twin: ``MIRRORED_FEATURE_SETS``).
MIRRORED_FEATURE_SETS = ("probe-damage/1", "probe-damage/4")


def _check_mirrored_passes(raw: dict[str, Any]) -> None:
    """The rules of ``ppo.mirrored_passes`` the profile cannot say (TS ``checkMirroredPasses``): the
    parts of the learner and the encoder whose values it does not mirror are refused."""
    ppo = raw["ppo"]
    found = ppo.get("mirrored_passes")
    if found is None:
        return
    options, encoder = raw["model"].get("options", {}), raw["model"]["encoder"].get("options", {})
    features = encoder.get("candidate_features", {}).get("feature_set")
    refused = (
        ("population" in raw, "a population"),
        ("warm_start" in raw, "warm_start"),
        *((name in ppo, f"ppo.{name}") for name in ("aux_moves", "aux_opponent")),
        ("shared_trunk" in options, "model.options.shared_trunk"),
        ("opponent_sheet" in encoder, "the opponent_sheet encoder option"),
        (
            features is not None and features not in MIRRORED_FEATURE_SETS,
            f"candidate feature set {features}",
        ),
        (
            "target_kl_micro" in ppo and found["old_probability"] == "played",
            "ppo.target_kl_micro when old_probability is played (the KL is then between pictures)",
        ),
    )
    for wrong, what in refused:
        if wrong:
            raise RunConfigError(
                f"training-run-config: ppo.mirrored_passes cannot be combined with {what}"
            )
    if "Illusion" not in raw["generation"]["excluded_abilities"]:
        raise RunConfigError(
            "training-run-config: ppo.mirrored_passes needs Illusion in"
            " generation.excluded_abilities (it copies the last Pokemon brought, so orders differ)"
        )
    if raw["model"]["encoder"]["max_picks"] != 4:  # noqa: PLR2004
        raise RunConfigError(
            "training-run-config: ppo.mirrored_passes needs max_picks 4 (two leads, two others)"
        )


def _check_start_from(raw: dict[str, Any]) -> None:
    """``start_from`` (TS ``checkStartFrom``): one start, of a single lineage, two checkpoints. That
    the other settings are the earlier run's is checked by the loop, which holds both configs."""
    start = raw.get("start_from")
    if start is None:
        if "games_key" in raw["seeds"]:
            raise RunConfigError("training-run-config: seeds.games_key needs start_from")
        return
    for refused, why in (
        (start["preview"] == start["battle"], "names one checkpoint for both roles"),
        ("warm_start" in raw, "cannot be combined with warm_start: a run has one start"),
        (
            "population" in raw,
            "cannot be combined with a population: the start is the pair of a single lineage",
        ),
    ):
        if refused:
            raise RunConfigError(f"training-run-config: start_from: {why}")


def read_run_config(raw: object) -> RunConfig:
    """Validate ``raw`` against the contract and the reader rules; copy nothing mutable out."""
    try:
        validate("training-run-config", raw)
    except ContractError as exc:
        raise RunConfigError(str(exc)) from exc
    assert isinstance(raw, dict)  # validate() accepted an object
    try:
        model = ModelConfig.from_dict(raw["model"])
    except ConfigError as exc:
        raise RunConfigError(f"training-run-config: {exc}") from exc
    actors = [b["actor"] for b in raw["generation"]["baseline_games"]]
    if len(set(actors)) != len(actors):
        raise RunConfigError("training-run-config: a scripted baseline may be listed once")
    warm = raw.get("warm_start")
    if warm is not None and warm.get("preview") == warm["battle"]:
        raise RunConfigError(
            "training-run-config: warm_start names one checkpoint for both roles "
            "(a checkpoint holds one role's network)"
        )
    if warm is not None and "preview" in warm and is_set(model.options, SHARED_TRUNK):
        raise RunConfigError(
            "training-run-config: model.options.shared_trunk cannot be combined with a warm_start "
            "that names the preview role (two cloned trunks conflict; use a Battle-only warm start)"
        )
    _check_start_from(raw)
    if "value_warmup" in raw["ppo"] and warm is None:
        raise RunConfigError(
            "training-run-config: ppo.value_warmup needs warm_start "
            "(only a cloned start has an untrained value head to warm up)"
        )
    if "anchor" in raw["ppo"] and warm is None:
        raise RunConfigError(
            "training-run-config: ppo.anchor needs warm_start (the anchor is the warm-start pair)"
        )
    _check_imitation(raw)
    _check_threatened_anchor(raw)
    _check_aux_moves(raw, model)
    _check_aux_opponent(raw, model)
    _check_mirrored_passes(raw)
    if "population" in raw:
        if warm is not None and "preview" in warm:
            raise RunConfigError(
                "training-run-config: population: a warm_start that names the preview role would "
                "give every member the same pair (use a Battle-only warm start; each member's "
                "Preview is seeded from its own member-init draw)"
            )
        _check_population(raw)
    _check_search_distillation(raw)
    if "shaping" in raw["ppo"] and "search_distill" in raw["ppo"]:
        raise RunConfigError(
            "training-run-config: ppo.shaping cannot be combined with ppo.search_distill: "
            "the search labels read the value head as a score"
        )
    _check_inference(raw)
    _check_learner(raw)
    sheet_regimes = _sheet_regimes(raw)
    _check_private_teams(raw)
    _check_backends(raw)
    gen, ppo, seeds = raw["generation"], raw["ppo"], raw["seeds"]
    play = gen.get("play")
    labels = gen.get("search_labels")
    if play is not None and play["temperature_ppm"] >= MICRO:
        raise RunConfigError(
            "training-run-config: generation.play.temperature_ppm 1000000 is the default: "
            "omit generation.play (one rule, one encoding)"
        )
    return RunConfig(
        lineage_id=raw["lineage_id"],
        format_id=raw["format_id"],
        run_key=seeds["run_key"],
        init_preview=seeds["init_preview"],
        init_battle=seeds["init_battle"],
        learner_seed=seeds["learner"],
        model=model,
        generation=GenerationSettings(
            games=gen["games"],
            baselines=tuple(
                Baseline(b["actor"], b["policy_id"], b["games"]) for b in gen["baseline_games"]
            ),
            excluded_abilities=tuple(gen["excluded_abilities"]),
            max_turns=gen["max_turns"],
            n_parallel=gen["n_parallel"],
            preview_ms=gen["latency_budget_ms"]["preview_ms"],
            battle_ms=gen["latency_budget_ms"]["battle_ms"],
            handshake_timeout_ms=gen["handshake_timeout_ms"],
            max_line_bytes=gen["max_line_bytes"],
            temperature_ppm=None if play is None else play["temperature_ppm"],
            search_config_hash=None if labels is None else labels["search_config_hash"],
            search_start_generation=None if labels is None else labels["start_generation"],
            inference_max_batch=(None if "inference" not in gen else gen["inference"]["max_batch"]),
            inference_device=(None if "inference" not in gen else gen["inference"].get("device")),
        ),
        ppo=PPOSettings(
            epochs=ppo["epochs"],
            minibatch_size=ppo["minibatch_size"],
            learning_rate=ppo["learning_rate_micro"] / MICRO,
            discount=ppo["discount_micro"] / MICRO,
            gae_lambda=ppo["gae_lambda_micro"] / MICRO,
            clip=ppo["clip_micro"] / MICRO,
            value_coef=ppo["value_coef_micro"] / MICRO,
            entropy_coef=ppo["entropy_coef_micro"] / MICRO,
            max_grad_norm=ppo["max_grad_norm_micro"] / MICRO,
            adam_beta1=ppo["adam_beta1_micro"] / MICRO,
            adam_beta2=ppo["adam_beta2_micro"] / MICRO,
            adam_eps=ppo["adam_eps_nano"] / NANO,
            normalize_advantages=ppo["normalize_advantages"],
            target_kl=ppo["target_kl_micro"] / MICRO if "target_kl_micro" in ppo else None,
            schedule=_schedule(ppo),
            value_warmup=ppo["value_warmup"]["generations"] if "value_warmup" in ppo else None,
            anchor=_anchor(ppo),
            entropy_schedule=_entropy_schedule(ppo),
            preview_bootstrap_micro=ppo.get("preview_bootstrap_micro"),
            search_distill=_search_distill(ppo),
            imitation=_imitation(ppo),
            shaping=_shaping(ppo),
            aux_moves=_aux_moves(ppo),
            uniform_kl=_uniform_kl(ppo),
            aux_opponent=_aux_opponent(ppo),
            mirrored_passes=ppo.get("mirrored_passes", {}).get("old_probability"),
        ),
        device=raw["learner"]["device"],
        threads=raw["learner"]["threads"],
        team_dataset="team_dataset" in raw,
        warm_start=None if warm is None else MappingProxyType(dict(warm)),
        population="population" in raw,
        raw=raw,
        hash=sha256_hex(jcs(raw)),
        sheet_regimes=sheet_regimes,
        cuda_graphs="cuda_graphs" in raw["learner"],
        start_from=MappingProxyType(dict(raw["start_from"])) if "start_from" in raw else None,
    )
