"""The PPO pieces (ADR-010 §1): GAE, the candidate-scoring policy terms and the loss.

All of it is plain tensor arithmetic on values the caller gives, so each piece
can be checked by hand. The policy is a softmax over the candidates of one
decision (padding is masked out); the reward is the game score at the end of
the game only, so every step before the last has zero immediate reward and a
refused pending choice is such a step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# The game score of the evaluation protocol (S15 D1): win 1, tie 1/2, loss 0.
GAME_SCORE = {"win": 1.0, "tie": 0.5, "loss": 0.0}
_STD_FLOOR = 1e-8


def gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    discount: float,
    gae_lambda: float,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantages and returns of one finished trajectory.

    ``rewards`` and ``values`` are [T]; the game has ended after step T-1, so the
    value after it is 0. ``delta_t = r_t + discount * V_{t+1} - V_t`` and
    ``A_t = delta_t + discount * lambda * A_{t+1}``; the return is ``A_t + V_t``.

    With ``weights`` [T] (``ppo.rounds_behind``: how likely the learning policy is to make the
    choice, against the one that played it, at most 1) what follows a decision counts by that
    decision's weight: ``A_t = delta_t + discount * lambda * w_{t+1} * A_{t+1}``, and the return is
    ``w_t * A_t + V_t``. Weights of 1 give the very bits of no weights.
    """
    steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype)
    for t in reversed(range(steps)):
        following = values[t + 1] if t + 1 < steps else torch.zeros((), dtype=values.dtype)
        delta = rewards[t] + discount * following - values[t]
        running = delta + discount * gae_lambda * running
        advantages[t] = running
        if weights is not None:
            running = weights[t] * running
    weighted = advantages if weights is None else weights * advantages
    return advantages, weighted + values


def terminal_rewards(steps: int, score: float) -> torch.Tensor:
    """Zero for every step but the last, the game score for the last."""
    rewards = torch.zeros(steps)
    rewards[-1] = score
    return rewards


def normalise(advantages: torch.Tensor) -> torch.Tensor:
    """Zero mean and unit deviation (population deviation); a constant input stays zero."""
    centred = advantages - advantages.mean()
    return centred / (centred.pow(2).mean().sqrt() + _STD_FLOOR)


def temper(logits: torch.Tensor, temperature_ppm: int | None) -> torch.Tensor:
    """``logits * 10^6 / temperature_ppm``: the scores of the policy played at that temperature.

    The scale is computed once in float64 and applied to the float32 logits, as the worker's
    scorer does for a tempered query (``NetworkScorer.probabilities``), so the learner's
    softmax is the very policy the pair sampled from. ``None`` is temperature 1: the logits
    come back as they are (no product), so every untempered value keeps its bytes.
    """
    return logits if temperature_ppm is None else logits * (1_000_000 / temperature_ppm)


@dataclass(frozen=True)
class PolicyTerms:
    """Per decision: the chosen candidate's log-probability and the policy's entropy."""

    log_prob: torch.Tensor
    entropy: torch.Tensor


def policy_terms(
    logits: torch.Tensor,
    mask: torch.Tensor,
    chosen: torch.Tensor,
    temperature_ppm: int | None = None,
) -> PolicyTerms:
    """Log-probability of ``chosen`` [B] in a softmax over the real candidates of ``logits``.

    With ``temperature_ppm`` (ADR-023 section 1) the softmax is over ``logits / tau``: the
    log-probability and the entropy are those of the policy the pair played.
    """
    floor = torch.finfo(logits.dtype).min
    log_probs = torch.log_softmax(temper(logits, temperature_ppm).masked_fill(~mask, floor), dim=-1)
    probs = log_probs.exp()
    entropy = -torch.where(mask, probs * log_probs, torch.zeros_like(probs)).sum(-1)
    return PolicyTerms(log_probs.gather(1, chosen[:, None]).squeeze(1), entropy)


def anchor_kl(
    logits: torch.Tensor,
    mask: torch.Tensor,
    anchor_log_probs: torch.Tensor,
    temperature_ppm: int | None = None,
) -> torch.Tensor:
    """``KL(pi_theta || pi_anchor)`` [B] over each decision's real candidates (ADR-019 section 4).

    ``pi_theta`` is the softmax of ``logits`` over the candidates ``mask`` keeps (padding is masked
    out) and ``anchor_log_probs`` [B, C] holds the frozen anchor's log-probabilities over the same
    candidates (any finite value at padded places): ``sum_c p_c * (log p_c - log q_c)``. The
    gradient flows through ``logits`` only. With ``temperature_ppm`` both policies are the
    tempered ones (ADR-019 section 4 as amended by ADR-023): ``pi_theta`` is the softmax of
    ``logits / tau`` and the caller gives ``anchor_log_probs`` of the anchor at the same ``tau``.
    """
    floor = torch.finfo(logits.dtype).min
    log_probs = torch.log_softmax(temper(logits, temperature_ppm).masked_fill(~mask, floor), dim=-1)
    probs = log_probs.exp()
    return torch.where(mask, probs * (log_probs - anchor_log_probs), torch.zeros_like(probs)).sum(
        -1
    )


def distill_kl(
    logits: torch.Tensor,
    mask: torch.Tensor,
    log_target: torch.Tensor,
    temperature_ppm: int | None = None,
) -> torch.Tensor:
    """``KL(pi' || pi_theta)`` [B] over each decision's real candidates (ADR-026 erratum E2).

    ``log_target`` [B, C] holds ``ln pi'`` of the stored search target over the same candidates
    (any finite value at padded places); ``pi_theta`` is the softmax of ``logits / tau`` over the
    candidates ``mask`` keeps. ``sum_c pi'_c * (ln pi'_c - ln pi_theta_c)``; the gradient flows
    through ``logits`` only.
    """
    floor = torch.finfo(logits.dtype).min
    log_probs = torch.log_softmax(temper(logits, temperature_ppm).masked_fill(~mask, floor), dim=-1)
    return torch.where(
        mask, log_target.exp() * (log_target - log_probs), torch.zeros_like(log_probs)
    ).sum(-1)


#: A decision needs at least this many non-pending candidates for a ``ppo.uniform_kl`` term.
UNIFORM_MIN_SUPPORT = 2
#: A candidate's probability is "at the floor" below ``1 / (FLOOR_DIVISOR * n)`` (A14.1.5).
FLOOR_DIVISOR = 100
_PENDING_HALF = 0.5  # the pending flag is 0.0 or 1.0


def uniform_support(mask: torch.Tensor, pending: torch.Tensor) -> torch.Tensor:
    """The candidates the zero-avoiding term spreads its uniform target over (ADR-010 erratum
    A14.1.3): the real candidates that are not pending. A pending candidate's legality depends on
    hidden information and the engine may refuse it, so no mass is pushed onto it; it stays in the
    policy's normaliser."""
    return mask & (pending < _PENDING_HALF)


def uniform_kl(
    logits: torch.Tensor,
    mask: torch.Tensor,
    pending: torch.Tensor,
    temperature_ppm: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``KL(u || pi_theta)`` [B] and which decisions have a term [B] (ADR-010 erratum A14.1).

    ``u`` is uniform on the n non-pending real candidates and ``pi_theta`` the softmax over ALL
    real candidates (pending ones included) at the play temperature: ``-ln n - (1/n) * sum over
    the support of ln pi_i``, whose logit gradient is ``pi_k - [k in support] / n``. A decision
    with fewer than two non-pending candidates has no term: its value is 0 and it is not counted.
    """
    floor = torch.finfo(logits.dtype).min
    log_probs = torch.log_softmax(temper(logits, temperature_ppm).masked_fill(~mask, floor), dim=-1)
    support = uniform_support(mask, pending)
    n = support.sum(-1)
    valid = n >= UNIFORM_MIN_SUPPORT
    count = n.clamp(min=1).to(log_probs.dtype)
    inside = torch.where(support, log_probs, torch.zeros_like(log_probs)).sum(-1)
    kl = -count.log() - inside / count
    return torch.where(valid, kl, torch.zeros_like(kl)), valid


def uniform_floor_counts(
    logits: torch.Tensor,
    mask: torch.Tensor,
    pending: torch.Tensor,
    temperature_ppm: int | None = None,
) -> tuple[int, int]:
    """Support candidates whose probability is below ``1 / (100 n)`` and all support candidates,
    over the decisions that have a term (ADR-010 erratum A14.1.5, no gradient)."""
    with torch.no_grad():
        floor = torch.finfo(logits.dtype).min
        probs = torch.softmax(temper(logits, temperature_ppm).masked_fill(~mask, floor), dim=-1)
        support = uniform_support(mask, pending)
        n = support.sum(-1)
        valid = (n >= UNIFORM_MIN_SUPPORT)[:, None] & support
        below = valid & (probs * FLOOR_DIVISOR * n.clamp(min=1)[:, None].to(probs.dtype) < 1.0)
        return int(below.sum()), int(valid.sum())


@dataclass(frozen=True)
class Targets:
    """What the update is measured against, per decision, from the frozen weights."""

    old_log_prob: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    #: What the policy loss of a decision counts (``ppo.rounds_behind``); ``None`` is 1 for each.
    weight: torch.Tensor | None = None


@dataclass(frozen=True)
class LossWeights:
    clip: float
    value_coef: float
    #: A float, or (under ``cuda_graphs``) a float32 device scalar of the same value, so a
    #: scheduled coefficient is an input of the captured step rather than part of it.
    entropy_coef: float | torch.Tensor


@dataclass(frozen=True)
class LossParts:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    clip_fraction: torch.Tensor
    approx_kl: torch.Tensor


def ppo_loss(
    terms: PolicyTerms, value: torch.Tensor, targets: Targets, weights: LossWeights
) -> LossParts:
    """The clipped surrogate, the value error and the entropy bonus, averaged over the batch.

    ``total = policy + value_coef * value - entropy_coef * entropy`` where
    ``policy = -mean(min(ratio * A, clip(ratio, 1 - clip, 1 + clip) * A))`` and
    ``value = mean((V - return)^2)``. With ``targets.weight`` each decision's ``min`` is multiplied
    by its weight.
    """
    clip = weights.clip
    log_ratio = terms.log_prob - targets.old_log_prob
    ratio = log_ratio.exp()
    advantages = targets.advantages
    surrogate = torch.minimum(ratio * advantages, ratio.clamp(1.0 - clip, 1.0 + clip) * advantages)
    if targets.weight is not None:
        surrogate = targets.weight * surrogate
    policy = -surrogate.mean()
    value_loss = (value - targets.returns).pow(2).mean()
    entropy = terms.entropy.mean()
    return LossParts(
        total=policy + weights.value_coef * value_loss - weights.entropy_coef * entropy,
        policy=policy,
        value=value_loss,
        entropy=entropy,
        clip_fraction=((ratio - 1.0).abs() > clip).float().mean(),
        approx_kl=((ratio - 1.0) - log_ratio).mean(),
    )
