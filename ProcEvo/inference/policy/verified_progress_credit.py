"""Deterministic verified-progress reward state beside Canonical v3.

Canonical v3 remains the semantic working state.  This module derives a
separate, provenance-aware reward state from its per-edge Delta records.
Builder-proposed support/status values are observations, never authority.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass

from inference.policy.edge_gain import IMPORTANCE_WEIGHTS, normalize_task_checklist


CANDIDATE_NAME = "checklist_verified_progress_credit_v1"
MAPPING_VERSION = "verified_progress_credit_v1"
STATE_VERSION = "canonical_v3_verified_progress_state_v1"
PROVENANCE_VERSION = "evidence_provenance_v1"
EVIDENCE_SCOPE_VERSION = "proposition_entailment_v2"
MATURITY_VALUES = {"TENTATIVE": 0.0, "SUPPORTED": 0.5, "VERIFIED": 1.0}
SOURCE_KINDS = {
    "agent_generated_text",
    "external_tool_result",
    "retrieved_external_evidence",
    "deterministic_constraint_check",
    "independent_later_verification",
}
ALPHA = 0.002
POSITIVE_PATH_BUDGET = 0.012
PROCESS_WEIGHT = 0.05
EPSILON = 1e-12

TOOL_DIRECT_PROPOSITION_SCOPES = {
    "execution_result",
    "computed_value",
    "output_format",
    "answer_support",
}

_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_SPACE = re.compile(r"\s+")
_CHECK = re.compile(
    r"\b(check(?:ed|ing)?|verif(?:y|ied|ication)|recalculat(?:e|ed|ion)|"
    r"independent(?:ly)?|substitut(?:e|ed|ion)|constraint)\b",
    re.IGNORECASE,
)
_CALC = re.compile(
    r"(?:\d[\d,.]*\s*[-+*/=]\s*\d)|(?:\d[\d,.]*\s+(?:minus|plus|times|"
    r"divided by)\s+\d)",
    re.IGNORECASE,
)


def _text(value, limit=1200):
    value = _SPACE.sub(" ", str(value or "")).strip()
    return value[:limit]


def semantic_hash(value):
    normalized = " ".join(_TOKEN.findall(_text(value, 4000).casefold()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _tokens(value):
    return set(_TOKEN.findall(_text(value, 4000).casefold()))


def _similar(left, right, threshold=0.65):
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return not a and not b
    return len(a & b) / len(a | b) >= threshold


def _stable_id(prefix, *parts):
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:20]}"


def build_tool_provenance(*, action_name, result, success, source_step):
    """Capture a real executor result without trusting an action-name claim."""
    result_text = _text(result, 5000)
    if not success or not result_text:
        return None
    result_hash = semantic_hash(result_text)
    return {
        "schema_version": PROVENANCE_VERSION,
        "source_kind": "external_tool_result",
        "source_step": int(source_step),
        "executor_action_name": _text(action_name, 100),
        "execution_success": True,
        "result_text": result_text,
        "result_hash": result_hash,
        "provenance_hash": _stable_id(
            "tool", action_name, source_step, result_hash
        ),
    }


def validate_tool_provenance(value):
    if not isinstance(value, dict):
        return False
    if value.get("schema_version") != PROVENANCE_VERSION:
        return False
    if value.get("source_kind") != "external_tool_result":
        return False
    if value.get("execution_success") is not True:
        return False
    text = _text(value.get("result_text"), 5000)
    return bool(text) and semantic_hash(text) == value.get("result_hash")


def classify_proposition_scope(item_id, description="", event_kind=""):
    """Classify what a checklist proposition actually asserts.

    The classification is deliberately independent of the action name.  It
    describes the proposition that evidence is being asked to support, not
    the mechanism that happened to produce the evidence.
    """
    item_key = _text(item_id, 200).casefold()
    text = " ".join(
        part
        for part in (
            item_key,
            _text(description, 1000).casefold(),
            _text(event_kind, 100).casefold(),
        )
        if part
    )
    if item_key == "task_answer":
        return "task_answer"
    if item_key == "task_constraints":
        return "task_constraints"
    if item_key == "output_format" or (
        "output" in text
        and any(token in text for token in ("format", "schema", "executable"))
    ):
        return "output_format"
    if item_key == "answer_support":
        return "answer_support"
    if any(
        token in text
        for token in (
            "execution_result",
            "execution result",
            "tool result",
            "execution success",
            "executed successfully",
        )
    ):
        return "execution_result"
    if any(
        token in text
        for token in (
            "computed_value",
            "computed value",
            "calculation result",
            "local calculation",
            "numeric result",
        )
    ):
        return "computed_value"
    if any(token in text for token in ("constraint", "condition", "requirement")):
        return "task_constraints"
    return "task_requirement"


def evidence_entails_proposition(
    source_kind,
    proposition_scope,
    *,
    candidate_on_this_edge=False,
):
    """Return the strongest maturity directly entailed by one evidence row."""
    source_kind = str(source_kind or "")
    proposition_scope = str(proposition_scope or "")
    if (
        candidate_on_this_edge
        and proposition_scope == "task_answer"
    ):
        return "TENTATIVE", "same_edge_candidate_self_certification"
    if source_kind == "external_tool_result":
        if proposition_scope in TOOL_DIRECT_PROPOSITION_SCOPES:
            return "VERIFIED", "trusted_external_tool_scoped_result"
        return "TENTATIVE", "evidence_scope_mismatch"
    return None, None


def apply_action_mask(probs, mask):
    """Apply and renormalize a boolean action mask for 1D/2D tensors."""
    import torch

    if mask is None:
        return probs
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=probs.device)
    if probs.dim() == 2 and mask_tensor.dim() == 1:
        mask_tensor = mask_tensor.unsqueeze(0).expand_as(probs)
    if mask_tensor.shape != probs.shape:
        raise ValueError("action mask shape does not match probabilities")
    masked = torch.where(mask_tensor, probs, torch.zeros_like(probs))
    denominator = masked.sum(dim=-1, keepdim=True)
    if (denominator <= 0).any():
        raise ValueError("action mask removed every action")
    return masked / denominator


def sample_requested_siblings(action_probs, count):
    """Sample trajectory requests with replacement; duplicates are retained."""
    import torch

    return torch.multinomial(
        action_probs, max(int(count), 1), replacement=True
    )


@dataclass
class VerifiedTransition:
    state_before: dict
    state_after: dict
    phi_before: float
    phi_after: float
    verified_gain: float
    credited: list
    provenance: list
    suppressions: list

    def as_dict(self):
        return {
            "state_version": STATE_VERSION,
            "evidence_scope_version": EVIDENCE_SCOPE_VERSION,
            "reward_state_before": self.state_before,
            "reward_state_after": self.state_after,
            "verified_phi_before": self.phi_before,
            "verified_phi_after": self.phi_after,
            "verified_gain": self.verified_gain,
            "credited_transitions": self.credited,
            "evidence_provenance": self.provenance,
            "self_certification_suppressions": self.suppressions,
            "negative_reward_added_to_ppo": 0.0,
        }


class VerifiedProgressReducer:
    """Causal maturity reducer for one trajectory."""

    def __init__(self, checklist):
        items = normalize_task_checklist(checklist)
        self.state = {
            "schema_version": STATE_VERSION,
            "evidence_scope_version": EVIDENCE_SCOPE_VERSION,
            "items": {
                item["item_id"]: {
                    "item_id": item["item_id"],
                    "description": item["description"],
                    "importance": item["importance"],
                    "maturity": "TENTATIVE",
                    "has_observation": False,
                    "evidence": [],
                }
                for item in items
            },
            "candidate": {
                "value": None,
                "source_edge_id": None,
                "source_step": None,
            },
            "active_contradictions": [],
        }

    @staticmethod
    def potential(state):
        return sum(
            IMPORTANCE_WEIGHTS[item["importance"]]
            * MATURITY_VALUES[item["maturity"]]
            for item_id, item in state["items"].items()
            if item_id != "task_answer"
        )

    @staticmethod
    def _event_source_kind(text, *, later, trusted_tool):
        if trusted_tool:
            return "external_tool_result"
        if later and (_CHECK.search(text) or _CALC.search(text)):
            return "independent_later_verification"
        return "agent_generated_text"

    def _observations(self, delta):
        observations = []
        for event in delta.get("claim_events") or []:
            kind = str(event.get("kind") or "").lower()
            if kind in {"contradict", "resolve", "retract", "supersede"}:
                continue
            claim = _text(event.get("claim"))
            evidence = _text(event.get("evidence"))
            for item_id in event.get("checklist_item_ids") or []:
                observations.append((str(item_id), claim, evidence, "claim"))
        answer = delta.get("answer_event") or {}
        if str(answer.get("kind") or "").lower() in {"set", "replace"}:
            value = _text(answer.get("value"))
            if value:
                self._pending_candidate = value
            evidence = _text(answer.get("evidence"))
            if evidence:
                observations.append(
                    ("answer_support", value, evidence, "answer_support")
                )
        for event in delta.get("checklist_events") or []:
            item_id = str(event.get("id") or "")
            evidence = _text(event.get("evidence"))
            if item_id and evidence:
                observations.append(
                    (item_id, self.state["items"].get(item_id, {}).get(
                        "description", item_id
                    ), evidence, "checklist")
                )
        return observations

    def advance(
        self,
        delta,
        *,
        step_idx,
        source_edge_id,
        tool_provenance=None,
    ):
        before = copy.deepcopy(self.state)
        phi_before = self.potential(before)
        credited, provenance_rows, suppressions = [], [], []
        self._pending_candidate = None
        trusted_tool = validate_tool_provenance(tool_provenance)
        observations = self._observations(delta if isinstance(delta, dict) else {})
        candidate_on_this_edge = bool(self._pending_candidate)
        if candidate_on_this_edge:
            observations.append(
                (
                    "task_answer",
                    self._pending_candidate,
                    self._pending_candidate,
                    "candidate",
                )
            )

        # One edge contributes at most one evidence record per semantic item.
        grouped = {}
        for item_id, claim, evidence, event_kind in observations:
            if item_id not in self.state["items"]:
                continue
            grouped.setdefault(item_id, []).append((claim, evidence, event_kind))

        for item_id, rows in grouped.items():
            item = self.state["items"][item_id]
            combined = " | ".join(
                dict.fromkeys(_text(evidence) for _, evidence, _ in rows if evidence)
            )
            if not combined:
                continue
            prior_evidence = item["evidence"]
            duplicate = any(
                record["semantic_hash"] == semantic_hash(combined)
                or _similar(record["text"], combined)
                for record in prior_evidence
            )
            later = bool(
                prior_evidence
                and all(
                    record["source_edge_id"] != str(source_edge_id)
                    for record in prior_evidence
                )
            )
            source_kind = self._event_source_kind(
                combined, later=later, trusted_tool=trusted_tool
            )
            proposition_scope = classify_proposition_scope(
                item_id,
                item.get("description", ""),
                rows[0][2] if rows else "",
            )
            scoped_maturity, scoped_reason = evidence_entails_proposition(
                source_kind,
                proposition_scope,
                candidate_on_this_edge=candidate_on_this_edge,
            )
            semantic_item_id = _stable_id("item", item_id)
            record = {
                "evidence_id": _stable_id(
                    "evidence", item_id, source_edge_id, semantic_hash(combined)
                ),
                "semantic_item_id": semantic_item_id,
                "source_edge_id": str(source_edge_id),
                "source_step": int(step_idx),
                "source_kind": source_kind,
                "evidence_scope_version": EVIDENCE_SCOPE_VERSION,
                "proposition_scope": proposition_scope,
                "scope_match": (
                    scoped_maturity in {"SUPPORTED", "VERIFIED"}
                    if source_kind == "external_tool_result"
                    else None
                ),
                "semantic_hash": semantic_hash(combined),
                "supports_claim_key": item_id,
                "text": combined,
                "duplicate_or_paraphrase": duplicate,
            }
            provenance_rows.append(copy.deepcopy(record))
            old = item["maturity"]
            new = old
            reason = "same_edge_tentative"
            if trusted_tool:
                if (
                    MATURITY_VALUES.get(scoped_maturity, 0.0)
                    > MATURITY_VALUES[old]
                ):
                    new = scoped_maturity
                reason = scoped_reason
            elif candidate_on_this_edge:
                reason = "same_edge_candidate_self_certification"
            elif duplicate:
                reason = "semantic_duplicate_or_paraphrase"
            elif not item["has_observation"]:
                reason = "first_observation_tentative"
            elif later and source_kind == "independent_later_verification":
                new, reason = "VERIFIED", "independent_later_check"
            elif later and old == "TENTATIVE":
                new, reason = "SUPPORTED", "later_novel_support"
            elif later and old == "SUPPORTED":
                new, reason = "VERIFIED", "multiple_independent_sources"
            item["has_observation"] = True
            if not duplicate:
                item["evidence"].append(record)
            if MATURITY_VALUES[new] > MATURITY_VALUES[old]:
                item["maturity"] = new
                credited.append(
                    {
                        "item_id": item_id,
                        "from": old,
                        "to": new,
                        "reason": reason,
                        "source_edge_id": str(source_edge_id),
                    }
                )
            else:
                suppressions.append(
                    {
                        "item_id": item_id,
                        "maturity": old,
                        "reason": reason,
                        "source_edge_id": str(source_edge_id),
                    }
                )

        if self._pending_candidate and not self.state["candidate"]["value"]:
            self.state["candidate"] = {
                "value": self._pending_candidate,
                "source_edge_id": str(source_edge_id),
                "source_step": int(step_idx),
            }

        for event in (delta or {}).get("claim_events") or []:
            kind = str(event.get("kind") or "").lower()
            if kind == "contradict":
                self.state["active_contradictions"].append(
                    {
                        "source_edge_id": str(source_edge_id),
                        "checklist_item_ids": list(
                            event.get("checklist_item_ids") or []
                        ),
                        "fatal": any(
                            self.state["items"].get(item_id, {}).get(
                                "importance"
                            )
                            == "critical"
                            for item_id in event.get("checklist_item_ids") or []
                        ),
                    }
                )
            elif kind == "resolve" and self.state["active_contradictions"]:
                self.state["active_contradictions"].pop(0)

        phi_after = self.potential(self.state)
        return VerifiedTransition(
            state_before=before,
            state_after=copy.deepcopy(self.state),
            phi_before=phi_before,
            phi_after=phi_after,
            verified_gain=max(phi_after - phi_before, 0.0),
            credited=credited,
            provenance=provenance_rows,
            suppressions=suppressions,
        )


def map_verified_progress_path(
    transitions,
    *,
    alpha=ALPHA,
    positive_path_budget=POSITIVE_PATH_BUDGET,
    process_weight=PROCESS_WEIGHT,
    apply_to_ppo=False,
):
    """Gain-preserving mapping with one proportional path cap."""
    rows = [
        transition.as_dict()
        if isinstance(transition, VerifiedTransition)
        else transition
        for transition in transitions
    ]
    gains = [max(float(row.get("verified_gain") or 0.0), 0.0) for row in rows]
    pre_cap = [float(alpha) * gain for gain in gains]
    total = sum(pre_cap)
    cap_scale = min(1.0, float(positive_path_budget) / total) if total else 1.0
    mapped = []
    used = 0.0
    for gain, raw_credit in zip(gains, pre_cap):
        credit = raw_credit * cap_scale
        used += credit
        weighted = credit * float(process_weight)
        mapped.append(
            {
                "mapping_version": MAPPING_VERSION,
                "verified_gain": gain,
                "raw_edge_gain": gain,
                "clipped_gain": gain,
                "process_relevant_gain": gain,
                "answer_onset_component": 0.0,
                "pure_answer_onset": False,
                "gain_scale": float(alpha),
                "pre_cap_credit": raw_credit,
                "proportional_cap_scale": cap_scale,
                "path_total_pre_cap_credit": total,
                "path_scaled_gain": credit,
                "positive_path_budget_used": used,
                "positive_path_budget": float(positive_path_budget),
                "process_weight": float(process_weight),
                "weighted_process_reward": weighted,
                "added_to_step_reward": weighted if apply_to_ppo else 0.0,
                "positive_only": True,
                "negative_channel": "shadow_only",
                "global_channel": "shadow_only",
            }
        )
    if used > positive_path_budget + EPSILON:
        raise RuntimeError("verified-progress path budget invariant violated")
    return mapped


def termination_readiness(state):
    """State-valid natural termination; forced max-turn stop is separate."""
    state = state if isinstance(state, dict) else {}
    items = state.get("items") or {}
    candidate = state.get("candidate") or {}
    support = items.get("answer_support") or {}
    critical_unresolved = [
        item_id
        for item_id, item in items.items()
        if item.get("importance") == "critical"
        and MATURITY_VALUES.get(item.get("maturity"), 0.0) <= 0.0
    ]
    fatal = any(
        bool(conflict.get("fatal"))
        for conflict in state.get("active_contradictions") or []
    )
    reasons = []
    if not candidate.get("value"):
        reasons.append("no_prior_candidate")
    if MATURITY_VALUES.get(support.get("maturity"), 0.0) < 0.5:
        reasons.append("answer_support_below_supported")
    if critical_unresolved:
        reasons.append("critical_items_unresolved")
    if fatal:
        reasons.append("fatal_contradiction")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "candidate_exists_before_action": bool(candidate.get("value")),
        "answer_support_maturity": support.get("maturity", "TENTATIVE"),
        "critical_unresolved": critical_unresolved,
        "fatal_contradiction": fatal,
    }
