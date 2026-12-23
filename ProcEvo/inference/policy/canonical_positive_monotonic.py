"""Deterministic positive-only projection for Canonical Edge Gain v3.

The semantic state always follows the frozen v3 reducer.  A separate
high-water state is exposed to the training reward channel: it advances only
when the frozen v3 potential exceeds every previously rewarded potential on
the path.  Regressions remain available as shadow diagnostics and never
produce PPO reward.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

from inference.policy.canonical_edge_gain_v3 import (
    BUILDER_V3A,
    IMPORTANCE_WEIGHTS,
    POTENTIAL_VERSION,
    STATE_SCHEMA_VERSION,
    STATUS_VALUES,
    UPDATE_SCHEMA_VERSION,
    edge_diagnostics,
    potential,
    validate_state,
)


BRIDGE_VERSION = "canonical_positive_monotonic_bridge_v1"
MAPPING_VERSION = "canonical_positive_monotonic_calibrated_v1"
GAIN_PRESERVING_MAPPING_VERSION = "gain_preserving_edge_credit_v1"
EDGE_JUDGE_VERSION = "edge_gain_pairwise_v2"

REWARD_CLIP = 0.25
POSITIVE_PATH_BUDGET = 0.012
PROCESS_WEIGHT = 0.05
GAIN_SCALE = 0.01
MAX_FINAL_PROCESS_REWARD_PER_PATH = (
    POSITIVE_PATH_BUDGET * PROCESS_WEIGHT
)
EPSILON = 1e-12

BASE_POSITIVE_VERSION = {
    "builder_prompt_version": BUILDER_V3A,
    "state_schema_version": STATE_SCHEMA_VERSION,
    "update_schema_version": UPDATE_SCHEMA_VERSION,
    "edge_judge_version": EDGE_JUDGE_VERSION,
    "potential_version": POTENTIAL_VERSION,
    "architecture": "two_call",
}


def _finite(value, default=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


@dataclass(frozen=True)
class MonotonicPositiveTransition:
    """One immutable projection result."""

    semantic_state_before: dict
    semantic_state_after: dict
    train_reward_state_before: dict
    train_reward_state_after: dict
    semantic_phi_before: float
    semantic_phi_after: float
    train_phi_before: float
    train_phi_after: float
    raw_positive_delta_phi: float
    train_state_advanced: bool
    semantic_shadow: dict
    edge_judge_shadow: dict | None

    def as_dict(self):
        return {
            "bridge_version": BRIDGE_VERSION,
            "semantic_state_before": self.semantic_state_before,
            "semantic_state_after": self.semantic_state_after,
            "train_reward_state_before": self.train_reward_state_before,
            "train_reward_state_after": self.train_reward_state_after,
            "semantic_phi_before": self.semantic_phi_before,
            "semantic_phi_after": self.semantic_phi_after,
            "train_phi_before": self.train_phi_before,
            "train_phi_after": self.train_phi_after,
            "raw_positive_delta_phi": self.raw_positive_delta_phi,
            "train_state_advanced": self.train_state_advanced,
            "semantic_shadow": self.semantic_shadow,
            "edge_judge_shadow": self.edge_judge_shadow,
            "negative_reward_added_to_ppo": 0.0,
        }


class CanonicalPositiveMonotonicBridge:
    """Maintain independent semantic and train-reward states for one path."""

    def __init__(self, initial_semantic_state):
        initial = copy.deepcopy(validate_state(initial_semantic_state))
        self.semantic_state = initial
        self.train_reward_state = copy.deepcopy(initial)
        self.train_phi = float(potential(initial)["Phi"])

    def advance(
        self,
        semantic_state_after,
        *,
        reducer_trace=None,
        edge_judge_shadow=None,
    ):
        """Advance semantic state and conditionally advance its high-water copy."""
        semantic_before = copy.deepcopy(self.semantic_state)
        semantic_after = copy.deepcopy(validate_state(semantic_state_after))
        semantic_diag = edge_diagnostics(
            semantic_before,
            semantic_after,
            reducer_trace,
        )
        semantic_phi_before = float(semantic_diag["Phi_before"])
        semantic_phi_after = float(semantic_diag["Phi_after"])
        train_before = copy.deepcopy(self.train_reward_state)
        train_phi_before = self.train_phi

        advanced = semantic_phi_after > train_phi_before + EPSILON
        if advanced:
            self.train_reward_state = copy.deepcopy(semantic_after)
            self.train_phi = semantic_phi_after

        raw_positive = max(self.train_phi - train_phi_before, 0.0)
        self.semantic_state = semantic_after
        return MonotonicPositiveTransition(
            semantic_state_before=semantic_before,
            semantic_state_after=copy.deepcopy(semantic_after),
            train_reward_state_before=train_before,
            train_reward_state_after=copy.deepcopy(self.train_reward_state),
            semantic_phi_before=semantic_phi_before,
            semantic_phi_after=semantic_phi_after,
            train_phi_before=train_phi_before,
            train_phi_after=self.train_phi,
            raw_positive_delta_phi=raw_positive,
            train_state_advanced=advanced,
            semantic_shadow=semantic_diag,
            edge_judge_shadow=copy.deepcopy(edge_judge_shadow),
        )


def map_monotonic_positive_path(
    transitions,
    *,
    reward_clip=REWARD_CLIP,
    positive_path_budget=POSITIVE_PATH_BUDGET,
    process_weight=PROCESS_WEIGHT,
    apply_to_ppo=False,
):
    """Apply the frozen calibrated positive-only mapping in trajectory order."""
    clip = max(_finite(reward_clip, REWARD_CLIP), 0.0)
    budget = max(
        _finite(positive_path_budget, POSITIVE_PATH_BUDGET),
        0.0,
    )
    weight = max(_finite(process_weight, PROCESS_WEIGHT), 0.0)
    budget_used = 0.0
    mapped = []
    for transition in transitions:
        if isinstance(transition, MonotonicPositiveTransition):
            transition = transition.as_dict()
        raw = max(_finite(transition.get("raw_positive_delta_phi")), 0.0)
        clipped = min(raw, clip)
        after_budget = min(clipped, max(budget - budget_used, 0.0))
        budget_used += after_budget
        weighted = after_budget * weight
        mapped.append(
            {
                "mapping_version": MAPPING_VERSION,
                "raw_edge_gain": raw,
                "clipped_gain": clipped,
                "path_scaled_gain": after_budget,
                "weighted_process_reward": weighted,
                "added_to_step_reward": weighted if apply_to_ppo else 0.0,
                "positive_path_budget_used": budget_used,
                "reward_clip": clip,
                "positive_path_budget": budget,
                "process_weight": weight,
                "positive_only": True,
                "negative_channel": "shadow_only",
                "global_channel": "shadow_only",
            }
        )
    return mapped


def process_relevant_gain(transition):
    """Split raw high-water gain into answer-onset and process components.

    The split is semantic and action-independent.  Positive potential caused
    by the ``task_answer`` checklist item is never process credit.  The
    candidate component is also excluded when the path first acquires a
    candidate.  Progress on every other requirement, candidate verification
    after onset, and contradiction resolution remains eligible.
    """
    if isinstance(transition, MonotonicPositiveTransition):
        transition = transition.as_dict()
    if not isinstance(transition, dict):
        raise TypeError("transition must be a dict")

    before = transition.get("train_reward_state_before")
    after = transition.get("train_reward_state_after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError(
            "transition requires train_reward_state_before/after"
        )
    before = validate_state(before)
    after = validate_state(after)
    raw = max(_finite(transition.get("raw_positive_delta_phi")), 0.0)

    before_items = {
        item["item_id"]: item for item in before["checklist_items"]
    }
    after_items = {
        item["item_id"]: item for item in after["checklist_items"]
    }
    denominator = sum(
        IMPORTANCE_WEIGHTS[item["importance"]]
        for item in before["checklist_items"]
    )
    task_answer_gain = 0.0
    task_answer_advanced = False
    if "task_answer" in before_items and "task_answer" in after_items:
        before_answer = before_items["task_answer"]
        after_answer = after_items["task_answer"]
        status_delta = (
            STATUS_VALUES[after_answer["status"]]
            - STATUS_VALUES[before_answer["status"]]
        )
        task_answer_advanced = status_delta > EPSILON
        if denominator > 0.0:
            task_answer_gain = max(
                IMPORTANCE_WEIGHTS[before_answer["importance"]]
                * status_delta
                / denominator,
                0.0,
            )

    before_candidate = before["current_candidate_answer"]
    after_candidate = after["current_candidate_answer"]
    first_candidate_set = bool(
        not before_candidate.get("value")
        and after_candidate.get("value")
    )
    candidate_onset_gain = 0.0
    if first_candidate_set:
        candidate_onset_gain = max(
            potential(after)["candidate_component"]
            - potential(before)["candidate_component"],
            0.0,
        )

    answer_onset_component = task_answer_gain + candidate_onset_gain
    relevant = max(raw - answer_onset_component, 0.0)

    non_answer_status_advances = []
    new_non_answer_evidence = []
    for item_id, before_item in before_items.items():
        if item_id == "task_answer":
            continue
        after_item = after_items[item_id]
        if (
            STATUS_VALUES[after_item["status"]]
            > STATUS_VALUES[before_item["status"]] + EPSILON
        ):
            non_answer_status_advances.append(item_id)
        before_evidence = set(before_item.get("current_evidence") or [])
        if any(
            value not in before_evidence
            for value in (after_item.get("current_evidence") or [])
        ):
            new_non_answer_evidence.append(item_id)

    before_claims = {
        claim.get("claim_id"): claim
        for claim in before.get("supported_claims", [])
    }
    new_supported_claims = [
        claim.get("claim_id")
        for claim in after.get("supported_claims", [])
        if claim.get("claim_id") not in before_claims
    ]
    resolved_contradictions = max(
        len(before.get("active_contradictions", []))
        - len(after.get("active_contradictions", [])),
        0,
    )
    candidate_verified = bool(
        before_candidate.get("value")
        and not before_candidate.get("supported")
        and after_candidate.get("value")
        and after_candidate.get("supported")
    )
    genuine_progress = bool(
        non_answer_status_advances
        or new_non_answer_evidence
        or new_supported_claims
        or resolved_contradictions
        or candidate_verified
    )
    answer_onset = bool(first_candidate_set or task_answer_advanced)
    pure_answer_onset = bool(
        raw > EPSILON
        and answer_onset
        and not genuine_progress
        and relevant <= EPSILON
    )
    return {
        "raw_positive_gain": raw,
        "process_relevant_gain": relevant,
        "answer_onset_component": answer_onset_component,
        "task_answer_component_removed": task_answer_gain,
        "candidate_onset_component_removed": candidate_onset_gain,
        "answer_onset": answer_onset,
        "first_candidate_set": first_candidate_set,
        "task_answer_advanced": task_answer_advanced,
        "pure_answer_onset": pure_answer_onset,
        "genuine_progress": genuine_progress,
        "non_answer_status_advances": non_answer_status_advances,
        "new_non_answer_evidence": new_non_answer_evidence,
        "new_supported_claims": new_supported_claims,
        "resolved_contradictions": resolved_contradictions,
        "candidate_verified": candidate_verified,
    }


def map_gain_preserving_positive_path(
    transitions,
    *,
    gain_scale=GAIN_SCALE,
    positive_path_budget=POSITIVE_PATH_BUDGET,
    process_weight=PROCESS_WEIGHT,
    apply_to_ppo=False,
):
    """Map all process-relevant path gains with one proportional upper cap."""
    scale = max(_finite(gain_scale, GAIN_SCALE), 0.0)
    budget = max(
        _finite(positive_path_budget, POSITIVE_PATH_BUDGET),
        0.0,
    )
    weight = max(_finite(process_weight, PROCESS_WEIGHT), 0.0)
    diagnostics = [
        process_relevant_gain(transition) for transition in transitions
    ]
    pre_cap = [
        scale * item["process_relevant_gain"] for item in diagnostics
    ]
    path_pre_cap = sum(pre_cap)
    cap_scale = (
        min(1.0, budget / path_pre_cap)
        if path_pre_cap > EPSILON
        else 1.0
    )
    credits = [value * cap_scale for value in pre_cap]
    path_credit = sum(credits)
    budget_used = 0.0
    mapped = []
    for diagnostic, unscaled, credit in zip(
        diagnostics,
        pre_cap,
        credits,
    ):
        budget_used += credit
        weighted = credit * weight
        mapped.append(
            {
                "mapping_version": GAIN_PRESERVING_MAPPING_VERSION,
                "raw_edge_gain": diagnostic["raw_positive_gain"],
                # Retained as an explicit diagnostic; v1 does not use a
                # per-edge clip because that would destroy magnitude ordering.
                "clipped_gain": min(
                    diagnostic["raw_positive_gain"],
                    REWARD_CLIP,
                ),
                "process_relevant_gain": diagnostic[
                    "process_relevant_gain"
                ],
                "answer_onset_component": diagnostic[
                    "answer_onset_component"
                ],
                "task_answer_component_removed": diagnostic[
                    "task_answer_component_removed"
                ],
                "candidate_onset_component_removed": diagnostic[
                    "candidate_onset_component_removed"
                ],
                "answer_onset": diagnostic["answer_onset"],
                "pure_answer_onset": diagnostic["pure_answer_onset"],
                "genuine_progress": diagnostic["genuine_progress"],
                "process_progress": diagnostic,
                "gain_scale": scale,
                "pre_cap_credit": unscaled,
                "proportional_cap_scale": cap_scale,
                "path_total_pre_cap_credit": path_pre_cap,
                "path_total_credit": path_credit,
                "path_scaled_gain": credit,
                "weighted_process_reward": weighted,
                "added_to_step_reward": weighted if apply_to_ppo else 0.0,
                "positive_path_budget_used": budget_used,
                "reward_clip": REWARD_CLIP,
                "positive_path_budget": budget,
                "process_weight": weight,
                "positive_only": True,
                "negative_channel": "shadow_only",
                "global_channel": "shadow_only",
            }
        )
    if path_credit > budget + EPSILON:
        raise RuntimeError("gain-preserving path budget invariant violated")
    return mapped


def inject_monotonic_positive_step_reward(step, mapped_reward):
    """Insert a pre-budgeted reward exactly once into an existing step."""
    if not isinstance(step, dict):
        raise TypeError("step must be a dict")
    if step.get("canonical_positive_monotonic_reward_injected"):
        raise RuntimeError("monotonic positive reward must be inserted once")
    # At trajectory finalization ``reward`` is authoritative: for the terminal
    # step it already includes the frozen outcome reward and terminal shaping.
    baseline = _finite(step.get("reward", step.get("step_reward", 0.0)))
    added = _finite(mapped_reward.get("added_to_step_reward"))
    step["baseline_step_reward"] = baseline
    step["raw_edge_gain"] = _finite(mapped_reward.get("raw_edge_gain"))
    step["clipped_gain"] = _finite(mapped_reward.get("clipped_gain"))
    step["path_scaled_gain"] = _finite(mapped_reward.get("path_scaled_gain"))
    step["weighted_process_reward"] = _finite(
        mapped_reward.get("weighted_process_reward")
    )
    if "process_relevant_gain" in mapped_reward:
        step["process_relevant_gain"] = _finite(
            mapped_reward.get("process_relevant_gain")
        )
        step["answer_onset_component"] = _finite(
            mapped_reward.get("answer_onset_component")
        )
        step["pure_answer_onset"] = bool(
            mapped_reward.get("pure_answer_onset")
        )
        step["gain_preserving_pre_cap_credit"] = _finite(
            mapped_reward.get("pre_cap_credit")
        )
        step["gain_preserving_proportional_cap_scale"] = _finite(
            mapped_reward.get("proportional_cap_scale"), 1.0
        )
        step["gain_preserving_path_total_credit"] = _finite(
            mapped_reward.get("path_total_credit")
        )
    step["final_step_reward"] = baseline + added
    step["step_reward"] = baseline + added
    step["reward"] = baseline + added
    step["canonical_positive_monotonic_reward_injected"] = True
    return step
