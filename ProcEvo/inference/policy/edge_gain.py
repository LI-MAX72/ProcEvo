"""Checklist-conditioned edge and trajectory evaluation primitives.

The module is deliberately independent from PPO.  LLMs produce semantic
checklist states; deterministic code computes potentials, gains, budgets and
the reward channels consumed by offline replay or the existing step-reward
pipeline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import defaultdict
from pathlib import Path


EDGE_JUDGE_NAME = "checklist_edge_gain_pairwise_v1"
EDGE_PROMPT_V1A = "edge_gain_pairwise_v1a"
EDGE_PROMPT_V1B = "edge_gain_pairwise_v1b"
GLOBAL_JUDGE_NAME = "checklist_trajectory_global_v1"
GLOBAL_PROMPT_VERSION = "trajectory_global_v1"

EDGE_LOCAL_POSITIVE_V1 = "edge_gain_local_positive_v1"
EDGE_LOCAL_SIGNED_V1 = "edge_gain_local_signed_v1"
EDGE_LOCAL_GLOBAL_V1 = "edge_gain_local_global_v1"
EDGE_LOCAL_CALIBRATED_V2 = "edge_gain_local_calibrated_v2"
EDGE_MAPPING_CANDIDATES = {
    EDGE_LOCAL_POSITIVE_V1,
    EDGE_LOCAL_SIGNED_V1,
    EDGE_LOCAL_GLOBAL_V1,
    EDGE_LOCAL_CALIBRATED_V2,
}
EDGE_GAIN_CANDIDATE_REGISTRY = {
    EDGE_LOCAL_POSITIVE_V1: {
        "candidate_name": EDGE_LOCAL_POSITIVE_V1,
        "local_mode": "positive_only",
        "global_channel": False,
    },
    EDGE_LOCAL_SIGNED_V1: {
        "candidate_name": EDGE_LOCAL_SIGNED_V1,
        "local_mode": "signed",
        "global_channel": False,
    },
    EDGE_LOCAL_GLOBAL_V1: {
        "candidate_name": EDGE_LOCAL_GLOBAL_V1,
        "local_mode": "signed",
        "global_channel": True,
    },
    EDGE_LOCAL_CALIBRATED_V2: {
        "candidate_name": EDGE_LOCAL_CALIBRATED_V2,
        "local_mode": "positive_only",
        "negative_channel": "shadow_only",
        "global_channel": False,
        "global_channel_role": "shadow_only",
        "offline_only": True,
    },
}

STATUSES = {"unresolved", "partial", "satisfied", "contradicted"}
STATUS_VALUES = {
    "unresolved": 0.0,
    "partial": 0.5,
    "satisfied": 1.0,
    "contradicted": -1.0,
}
IMPORTANCE_WEIGHTS = {"critical": 3.0, "major": 2.0, "minor": 1.0}

EDGE_VERDICTS = {"beneficial", "neutral", "harmful", "uncertain"}
GLOBAL_VERDICTS = {"failed", "partial", "mostly_solved", "solved"}

DEFAULT_EDGE_GAIN_CONFIG = {
    "edge_gain_gain_clip": 0.25,
    "edge_gain_local_weight": 0.05,
    "edge_gain_global_weight": 0.025,
    "edge_gain_positive_path_budget": 0.012,
    "edge_gain_negative_path_budget": 0.012,
    "edge_gain_global_clip": 0.25,
    "edge_gain_apply_to_ppo": False,
}

_PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"


def _finite(value, default=None):
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clip(value, low, high):
    return max(float(low), min(float(value), float(high)))


def _compact_text(value, limit=1200):
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


def _task_text(task):
    if isinstance(task, dict):
        value = (
            task.get("Question")
            or task.get("question")
            or task.get("prompt")
            or task.get("task")
            or task.get("task_text")
        )
        if value:
            return _compact_text(value, 4000)
        return _compact_text(json.dumps(task, ensure_ascii=False, sort_keys=True), 4000)
    return _compact_text(task, 4000)


def _stable_id(prefix, value):
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def _normalize_importance(value, fallback="major"):
    label = str(value or "").strip().lower()
    if label in IMPORTANCE_WEIGHTS:
        return label
    if label in {"required", "must", "high", "essential"}:
        return "critical"
    if label in {"optional", "low", "nice_to_have"}:
        return "minor"
    return fallback


def normalize_task_checklist(checklist):
    """Normalize an existing task checklist without changing item semantics."""
    if isinstance(checklist, dict):
        checklist = (
            checklist.get("items")
            or checklist.get("checklist_items")
            or checklist.get("requirements")
            or []
        )
    if not isinstance(checklist, list):
        checklist = []
    normalized = []
    seen = set()
    for index, raw in enumerate(checklist):
        if isinstance(raw, str):
            description = _compact_text(raw, 1000)
            item_id = f"item_{index + 1}"
            importance = "major"
        elif isinstance(raw, dict):
            description = _compact_text(
                raw.get("description")
                or raw.get("requirement")
                or raw.get("text")
                or raw.get("criterion"),
                1000,
            )
            item_id = _compact_text(
                raw.get("item_id") or raw.get("id") or f"item_{index + 1}",
                120,
            )
            importance = _normalize_importance(
                raw.get("importance")
                or raw.get("priority")
                or ("critical" if raw.get("required") is True else None)
            )
        else:
            continue
        if not description:
            continue
        if not item_id or item_id in seen:
            item_id = _stable_id("item", f"{index}:{description}")
        seen.add(item_id)
        normalized.append(
            {
                "item_id": item_id,
                "description": description,
                "importance": importance,
            }
        )
    return normalized


def build_task_checklist(task, explicit_checklist=None):
    """Build one deterministic, task-level checklist.

    Explicit checklist fields are preferred.  The fallback only restates the
    task's own answer, support, constraint and output obligations; it never
    uses the selected action, role, final correctness or an oracle.
    """
    if explicit_checklist is None and isinstance(task, dict):
        for key in ("task_checklist", "checklist", "requirements", "rubric"):
            if task.get(key):
                explicit_checklist = task.get(key)
                break
    normalized = normalize_task_checklist(explicit_checklist)
    if normalized:
        return normalized

    text = _task_text(task)
    items = [
        {
            "item_id": "task_answer",
            "description": f"Produce a substantively correct answer to this task: {text}",
            "importance": "critical",
        },
        {
            "item_id": "task_constraints",
            "description": "Respect every explicit condition, quantity, and constraint stated in the task.",
            "importance": "critical",
        },
        {
            "item_id": "answer_support",
            "description": "Provide task-relevant evidence, computation, verification, or reasoning that supports the candidate answer.",
            "importance": "major",
        },
    ]
    lowered = text.lower()
    if re.search(r"\b[a-j]\s*:", text, re.I) or "multiple choice" in lowered:
        items.append(
            {
                "item_id": "output_format",
                "description": "Select and clearly identify one of the answer choices supplied by the task.",
                "importance": "major",
            }
        )
    elif any(marker in lowered for marker in ("write python", "python program", "implement", "code")):
        items.append(
            {
                "item_id": "output_format",
                "description": "Supply executable code in the language and format requested by the task.",
                "importance": "major",
            }
        )
    else:
        items.append(
            {
                "item_id": "output_format",
                "description": "Present the answer clearly in the output form requested by the task.",
                "importance": "minor",
            }
        )
    return items


def checklist_digest(checklist):
    payload = json.dumps(
        normalize_task_checklist(checklist),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _step_output(step):
    if not isinstance(step, dict):
        return ""
    for key in (
        "agent_output_text",
        "raw_agent_output_text",
        "cleaned_step_data",
        "step_data",
        "answer",
        "result_text",
        "agent_output_excerpt",
    ):
        if step.get(key):
            value = step.get(key)
            if isinstance(value, (dict, list)):
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            return _compact_text(value, 1400)
    return ""


def _step_process_card(step):
    if not isinstance(step, dict):
        return {}
    card = step.get("process_card")
    if isinstance(card, dict):
        return card
    excerpt = step.get("process_card_excerpt")
    if excerpt:
        try:
            parsed = json.loads(excerpt)
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError, json.JSONDecodeError):
            return {"summary": _compact_text(excerpt, 500)}
    return {}


def serialize_task_state(task, trajectory, *, upto=None, max_steps=12):
    """Serialize task-relevant state before or after one edge."""
    steps = trajectory if isinstance(trajectory, list) else []
    if upto is not None:
        steps = steps[: max(int(upto), 0)]
    steps = [step for step in steps if isinstance(step, dict)]
    selected = steps[-max(int(max_steps), 1) :]
    history = []
    candidate_answers = []
    unresolved_risks = []
    for absolute_index, step in enumerate(selected, start=max(0, len(steps) - len(selected))):
        action = str(
            step.get("executed_action_name")
            or step.get("action")
            or step.get("policy_action")
            or ""
        ).strip()
        output = _step_output(step)
        card = _step_process_card(step)
        entry = {
            "step_idx": step.get("step_idx", absolute_index),
            "action": action,
            "output": output,
        }
        if card:
            entry["process_card"] = {
                key: card.get(key)
                for key in (
                    "used_evidence",
                    "new_contribution",
                    "remaining_risk",
                    "ready_to_terminate",
                    "candidate_answer",
                    "final_answer",
                )
                if card.get(key) not in (None, "", [], {})
            }
        history.append(entry)
        for value in (
            step.get("candidate_answer"),
            step.get("final_answer"),
            card.get("candidate_answer"),
            card.get("final_answer"),
        ):
            if value:
                candidate_answers.append(_compact_text(value, 600))
        risk = card.get("remaining_risk")
        if risk:
            unresolved_risks.append(_compact_text(risk, 500))
    return {
        "schema_version": "task_state_v1",
        "task_digest": hashlib.sha256(_task_text(task).encode("utf-8")).hexdigest(),
        "step_count": len(steps),
        "action_sequence": [
            item["action"] for item in history if item.get("action")
        ],
        "history": history,
        "candidate_answers": candidate_answers[-4:],
        "latest_candidate_answer": candidate_answers[-1] if candidate_answers else "",
        "unresolved_risks": unresolved_risks[-4:],
    }


def _read_prompt_template(version):
    names = {
        EDGE_PROMPT_V1A: "edge_gain_pairwise_v1a.txt",
        EDGE_PROMPT_V1B: "edge_gain_pairwise_v1b.txt",
        GLOBAL_PROMPT_VERSION: "trajectory_global_v1.txt",
    }
    if version not in names:
        raise ValueError(f"unsupported edge/global prompt version: {version}")
    return (_PROMPT_DIR / names[version]).read_text(encoding="utf-8")


def _json_payload(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_edge_gain_prompt(
    task,
    checklist,
    state_before,
    selected_action,
    agent_output,
    state_after,
    *,
    version=EDGE_PROMPT_V1B,
):
    template = _read_prompt_template(version)
    values = {
        "task": _task_text(task),
        "checklist": _json_payload(normalize_task_checklist(checklist)),
        "state_before": _json_payload(state_before),
        "selected_action": _compact_text(selected_action, 160),
        "agent_output": _compact_text(agent_output, 2400),
        "state_after": _json_payload(state_after),
    }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def build_trajectory_global_prompt(
    task,
    checklist,
    trajectory,
    final_state,
    final_answer,
):
    template = _read_prompt_template(GLOBAL_PROMPT_VERSION)
    compact_trajectory = []
    for index, step in enumerate(trajectory if isinstance(trajectory, list) else []):
        if not isinstance(step, dict):
            continue
        compact_trajectory.append(
            {
                "step_idx": step.get("step_idx", index),
                "action": step.get("executed_action_name")
                or step.get("action")
                or step.get("policy_action"),
                "output": _step_output(step),
                "process_card": _step_process_card(step),
            }
        )
    values = {
        "task": _task_text(task),
        "checklist": _json_payload(normalize_task_checklist(checklist)),
        "trajectory": _json_payload(compact_trajectory),
        "final_state": _json_payload(final_state),
        "final_answer": _compact_text(final_answer, 2400),
    }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def _extract_json_object(raw):
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    decoder = json.JSONDecoder()
    found = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            found.append(value)
        index = max(end, start + 1)
    if len(found) != 1:
        raise ValueError(f"expected exactly one JSON object, found {len(found)}")
    return found[0]


def _confidence(value, field):
    number = _finite(value)
    if number is None or not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be in [0, 1]")
    return number


def _status(value, field):
    label = str(value or "").strip().lower()
    if label not in STATUSES:
        raise ValueError(f"{field} has invalid status {value!r}")
    return label


def parse_edge_gain_response(raw, checklist):
    parsed = _extract_json_object(raw)
    if parsed.get("schema_version") != "edge_gain_v1":
        raise ValueError("edge response schema_version must be edge_gain_v1")
    expected = [item["item_id"] for item in normalize_task_checklist(checklist)]
    raw_items = parsed.get("checklist_items")
    if not isinstance(raw_items, list):
        raise ValueError("checklist_items must be a list")
    by_id = {}
    items = []
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            raise ValueError("each checklist item result must be an object")
        item_id = str(raw_item.get("item_id") or "")
        if item_id in by_id:
            raise ValueError(f"duplicate checklist item_id {item_id!r}")
        item = {
            "item_id": item_id,
            "before_status": _status(
                raw_item.get("before_status"), f"{item_id}.before_status"
            ),
            "after_status": _status(
                raw_item.get("after_status"), f"{item_id}.after_status"
            ),
            "before_confidence": _confidence(
                raw_item.get("before_confidence"), f"{item_id}.before_confidence"
            ),
            "after_confidence": _confidence(
                raw_item.get("after_confidence"), f"{item_id}.after_confidence"
            ),
            "before_evidence": _compact_text(raw_item.get("before_evidence"), 700),
            "after_evidence": _compact_text(raw_item.get("after_evidence"), 700),
        }
        by_id[item_id] = item
        items.append(item)
    if set(by_id) != set(expected):
        raise ValueError(
            "edge checklist item ids must exactly match the task checklist: "
            f"expected={expected!r}, received={list(by_id)!r}"
        )
    items.sort(key=lambda item: expected.index(item["item_id"]))
    transition = parsed.get("transition")
    if not isinstance(transition, dict):
        raise ValueError("transition must be an object")
    for key in (
        "newly_satisfied",
        "strengthened",
        "weakened",
        "newly_contradicted",
        "resolved_contradictions",
    ):
        if not isinstance(transition.get(key), list):
            raise ValueError(f"transition.{key} must be a list")
    enums = {
        "new_information": {"none", "weak", "substantive"},
        "redundancy": {"none", "partial", "strong"},
        "regression": {"none", "minor", "major"},
        "answer_readiness_change": {"decrease", "unchanged", "increase"},
    }
    normalized_transition = {}
    for key in (
        "newly_satisfied",
        "strengthened",
        "weakened",
        "newly_contradicted",
        "resolved_contradictions",
    ):
        normalized_transition[key] = [str(value) for value in transition.get(key, [])]
    for key, allowed in enums.items():
        label = str(transition.get(key) or "").strip().lower()
        if label not in allowed:
            raise ValueError(f"transition.{key} has invalid value {label!r}")
        normalized_transition[key] = label
    verdict = str(parsed.get("edge_verdict") or "").strip().lower()
    if verdict not in EDGE_VERDICTS:
        raise ValueError(f"invalid edge_verdict {verdict!r}")
    return {
        "schema_version": "edge_gain_v1",
        "checklist_items": items,
        "transition": normalized_transition,
        "edge_verdict": verdict,
        "confidence": _confidence(parsed.get("confidence"), "confidence"),
        "short_rationale": _compact_text(parsed.get("short_rationale"), 800),
    }


def parse_trajectory_global_response(raw, checklist):
    parsed = _extract_json_object(raw)
    if parsed.get("schema_version") != "trajectory_global_v1":
        raise ValueError(
            "global response schema_version must be trajectory_global_v1"
        )
    expected = [item["item_id"] for item in normalize_task_checklist(checklist)]
    raw_items = parsed.get("final_checklist_items")
    if not isinstance(raw_items, list):
        raise ValueError("final_checklist_items must be a list")
    by_id = {}
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            raise ValueError("each final checklist item must be an object")
        item_id = str(raw_item.get("item_id") or "")
        if item_id in by_id:
            raise ValueError(f"duplicate final checklist item_id {item_id!r}")
        by_id[item_id] = {
            "item_id": item_id,
            "status": _status(raw_item.get("status"), f"{item_id}.status"),
            "confidence": _confidence(
                raw_item.get("confidence"), f"{item_id}.confidence"
            ),
            "evidence": _compact_text(raw_item.get("evidence"), 700),
        }
    if set(by_id) != set(expected):
        raise ValueError(
            "global checklist item ids must exactly match the task checklist"
        )
    redundancy = str(parsed.get("trajectory_redundancy") or "").strip().lower()
    coherence = str(parsed.get("trajectory_coherence") or "").strip().lower()
    verdict = str(parsed.get("global_verdict") or "").strip().lower()
    if redundancy not in {"low", "medium", "high"}:
        raise ValueError("invalid trajectory_redundancy")
    if coherence not in {"poor", "acceptable", "strong"}:
        raise ValueError("invalid trajectory_coherence")
    if verdict not in GLOBAL_VERDICTS:
        raise ValueError("invalid global_verdict")
    if not isinstance(parsed.get("final_answer_supported"), bool):
        raise ValueError("final_answer_supported must be boolean")
    if not isinstance(parsed.get("critical_failure"), bool):
        raise ValueError("critical_failure must be boolean")
    return {
        "schema_version": "trajectory_global_v1",
        "final_checklist_items": [by_id[item_id] for item_id in expected],
        "final_answer_supported": parsed["final_answer_supported"],
        "critical_failure": parsed["critical_failure"],
        "trajectory_redundancy": redundancy,
        "trajectory_coherence": coherence,
        "global_verdict": verdict,
        "confidence": _confidence(parsed.get("confidence"), "confidence"),
        "short_rationale": _compact_text(parsed.get("short_rationale"), 800),
    }


def state_potential(checklist, status_items, *, status_key="status"):
    normalized = normalize_task_checklist(checklist)
    lookup = {
        str(item.get("item_id")): item
        for item in status_items
        if isinstance(item, dict)
    }
    numerator = 0.0
    denominator = 0.0
    for item in normalized:
        item_id = item["item_id"]
        if item_id not in lookup:
            raise ValueError(f"missing checklist state for {item_id!r}")
        status = _status(lookup[item_id].get(status_key), f"{item_id}.{status_key}")
        weight = IMPORTANCE_WEIGHTS[item["importance"]]
        numerator += weight * STATUS_VALUES[status]
        denominator += weight
    if denominator <= 0.0:
        raise ValueError("checklist must have positive total importance")
    return numerator / denominator


def edge_gain_diagnostics(checklist, edge_result):
    items = edge_result.get("checklist_items") or []
    phi_before = state_potential(checklist, items, status_key="before_status")
    phi_after = state_potential(checklist, items, status_key="after_status")
    lookup = {
        item["item_id"]: checklist_item
        for item in normalize_task_checklist(checklist)
        for checklist_item in (item,)
    }
    newly_satisfied = 0
    resolved_contradictions = 0
    new_contradictions = 0
    critical_regressions = 0
    for item in items:
        before = item["before_status"]
        after = item["after_status"]
        if before != "satisfied" and after == "satisfied":
            newly_satisfied += 1
        if before == "contradicted" and after != "contradicted":
            resolved_contradictions += 1
        if before != "contradicted" and after == "contradicted":
            new_contradictions += 1
        if (
            lookup[item["item_id"]]["importance"] == "critical"
            and STATUS_VALUES[after] < STATUS_VALUES[before]
        ):
            critical_regressions += 1
    return {
        "Phi_before": phi_before,
        "Phi_after": phi_after,
        "raw_edge_gain": phi_after - phi_before,
        "newly_satisfied_count": newly_satisfied,
        "resolved_contradiction_count": resolved_contradictions,
        "new_contradiction_count": new_contradictions,
        "critical_regression_count": critical_regressions,
    }


def global_diagnostics(checklist, global_result):
    phi = state_potential(
        checklist,
        global_result.get("final_checklist_items") or [],
        status_key="status",
    )
    return {"Phi_global": phi}


def edge_gain_reward_config(config=None):
    source = dict(DEFAULT_EDGE_GAIN_CONFIG)
    if isinstance(config, dict):
        for key in source:
            if key in config:
                source[key] = config[key]
    gain_clip = max(0.0, _finite(source["edge_gain_gain_clip"], 0.25))
    global_clip = max(0.0, _finite(source["edge_gain_global_clip"], gain_clip))
    return {
        "gain_clip": gain_clip,
        "global_clip": global_clip,
        "local_weight": max(
            0.0, _finite(source["edge_gain_local_weight"], 0.05)
        ),
        "global_weight": max(
            0.0, _finite(source["edge_gain_global_weight"], 0.025)
        ),
        "positive_path_budget": max(
            0.0, _finite(source["edge_gain_positive_path_budget"], 0.012)
        ),
        "negative_path_budget": max(
            0.0, _finite(source["edge_gain_negative_path_budget"], 0.012)
        ),
        "apply_to_ppo": bool(source["edge_gain_apply_to_ppo"]),
    }


def resolve_edge_gain_mapping_candidate(config):
    """Resolve one named mapping preset with no silent fallback."""
    config = config if isinstance(config, dict) else {}
    requested = str(
        config.get("edge_gain_mapping_candidate", EDGE_LOCAL_GLOBAL_V1) or ""
    ).strip()
    candidate = EDGE_GAIN_CANDIDATE_REGISTRY.get(requested)
    if candidate is None:
        raise ValueError(f"unknown edge gain mapping candidate: {requested!r}")
    resolved = str(candidate["candidate_name"])
    if requested != resolved:
        raise RuntimeError(
            "Edge Gain candidate resolution mismatch: "
            f"requested={requested!r}, resolved={resolved!r}"
        )
    return {
        **candidate,
        "requested_candidate_name": requested,
        "resolved_candidate_name": resolved,
    }


def map_edge_gain_reward(edge_result, checklist, candidate_name, config=None):
    if candidate_name not in EDGE_MAPPING_CANDIDATES:
        raise ValueError(f"unsupported edge mapping candidate: {candidate_name}")
    cfg = edge_gain_reward_config(config)
    diagnostics = edge_gain_diagnostics(checklist, edge_result)
    raw_gain = diagnostics["raw_edge_gain"]
    signed_clip = _clip(raw_gain, -cfg["gain_clip"], cfg["gain_clip"])
    if candidate_name in {EDGE_LOCAL_POSITIVE_V1, EDGE_LOCAL_CALIBRATED_V2}:
        mapped_clip = max(signed_clip, 0.0)
        negative_shadow = min(signed_clip, 0.0)
    else:
        mapped_clip = signed_clip
        negative_shadow = 0.0
    before_budget = mapped_clip
    final_local = before_budget * cfg["local_weight"]
    return {
        "candidate_name": candidate_name,
        "reward_before_clip": raw_gain,
        "reward_after_clip": mapped_clip,
        "reward_before_path_budget": before_budget,
        "reward_after_path_budget": before_budget,
        "final_local_reward": final_local,
        "negative_shadow_gain": negative_shadow,
        "added_to_step_reward": (
            final_local if cfg["apply_to_ppo"] else 0.0
        ),
        "effective_config": cfg,
        **diagnostics,
    }


def apply_edge_gain_path_budget(mapped_steps, config=None):
    """Apply positive and negative path budgets exactly once, in step order."""
    cfg = edge_gain_reward_config(config)
    positive_used = 0.0
    negative_used = 0.0
    results = []
    for original in mapped_steps:
        item = dict(original)
        if item.get("edge_gain_path_budget_applied"):
            raise RuntimeError("edge gain path budget must be applied exactly once")
        value = _finite(item.get("reward_before_path_budget"), 0.0)
        if value > 0.0:
            after = min(value, max(cfg["positive_path_budget"] - positive_used, 0.0))
            positive_used += after
        elif value < 0.0:
            magnitude = min(
                -value, max(cfg["negative_path_budget"] - negative_used, 0.0)
            )
            after = -magnitude
            negative_used += magnitude
        else:
            after = 0.0
        item["reward_after_path_budget"] = after
        item["final_local_reward"] = after * cfg["local_weight"]
        item["added_to_step_reward"] = (
            item["final_local_reward"] if cfg["apply_to_ppo"] else 0.0
        )
        item["edge_gain_positive_path_budget_used"] = positive_used
        item["edge_gain_negative_path_budget_used"] = negative_used
        item["edge_gain_path_budget_applied"] = True
        results.append(item)
    return results


def inject_edge_gain_step_reward(step, mapping):
    """Insert the deterministic local channel once into an existing step."""
    if not isinstance(step, dict):
        raise TypeError("step must be a dict")
    if step.get("edge_gain_step_reward_injected"):
        raise RuntimeError("edge gain step reward must be inserted exactly once")
    baseline = _finite(step.get("step_reward", step.get("reward", 0.0)), 0.0)
    added = _finite(mapping.get("added_to_step_reward"), 0.0)
    step.setdefault("reward_without_edge_gain", baseline)
    step.setdefault("reward_without_process", baseline)
    step["baseline_step_reward_before_edge_gain"] = baseline
    step["edge_gain_added_to_step_reward"] = added
    step["step_reward"] = baseline + added
    step["reward"] = baseline + added
    step["edge_gain_step_reward_injected"] = True
    return step


def map_global_reward(global_result, checklist, candidate_name, config=None):
    cfg = edge_gain_reward_config(config)
    phi_global = global_diagnostics(checklist, global_result)["Phi_global"]
    enabled = candidate_name == EDGE_LOCAL_GLOBAL_V1
    before_weight = (
        _clip(phi_global, -cfg["global_clip"], cfg["global_clip"])
        if enabled
        else 0.0
    )
    terminal_reward = before_weight * cfg["global_weight"]
    return {
        "candidate_name": candidate_name,
        "Phi_global": phi_global,
        "global_reward_before_clip": phi_global,
        "global_reward_after_clip": before_weight,
        "final_global_reward": terminal_reward,
        "added_to_terminal_reward": (
            terminal_reward if enabled and cfg["apply_to_ppo"] else 0.0
        ),
        "global_channel_enabled": enabled,
        "effective_config": cfg,
    }


def inject_global_terminal_reward(step, global_mapping):
    """Insert the independent global terminal channel exactly once."""
    if not isinstance(step, dict):
        raise TypeError("terminal step must be a dict")
    if step.get("edge_gain_global_reward_injected"):
        raise RuntimeError("edge gain global reward must be inserted exactly once")
    baseline = _finite(step.get("reward", step.get("step_reward", 0.0)), 0.0)
    added = _finite(global_mapping.get("added_to_terminal_reward"), 0.0)
    step.setdefault("reward_without_edge_gain_global", baseline)
    step["baseline_terminal_reward_before_edge_gain_global"] = baseline
    step["edge_gain_added_to_terminal_reward"] = added
    step["reward"] = baseline + added
    if "step_reward" in step:
        step["step_reward"] = _finite(step.get("step_reward"), 0.0) + added
    step["edge_gain_global_reward_injected"] = True
    return step


def local_global_consistency(edge_mappings, global_mapping):
    if not edge_mappings:
        phi_initial = 0.0
        cumulative = 0.0
    else:
        phi_initial = _finite(edge_mappings[0].get("Phi_before"), 0.0)
        cumulative = sum(
            _finite(item.get("raw_edge_gain"), 0.0) for item in edge_mappings
        )
    phi_final = _finite(global_mapping.get("Phi_global"), 0.0)
    global_delta = phi_final - phi_initial
    return {
        "Phi_initial": phi_initial,
        "Phi_final": phi_final,
        "cumulative_edge_gain": cumulative,
        "global_delta": global_delta,
        "consistency_gap": abs(cumulative - global_delta),
    }


def build_edge_probe(
    *,
    metadata,
    checklist,
    edge_result,
    mapping,
    baseline_step_reward=0.0,
):
    diagnostics = edge_gain_diagnostics(checklist, edge_result)
    return {
        "record_type": "edge_gain_judge_probe",
        "schema_version": "edge_gain_probe_v1",
        **(metadata if isinstance(metadata, dict) else {}),
        "candidate_name": mapping.get("candidate_name"),
        "checklist": normalize_task_checklist(checklist),
        "before_statuses": {
            item["item_id"]: item["before_status"]
            for item in edge_result["checklist_items"]
        },
        "after_statuses": {
            item["item_id"]: item["after_status"]
            for item in edge_result["checklist_items"]
        },
        **diagnostics,
        "newly_satisfied": edge_result["transition"]["newly_satisfied"],
        "resolved_contradictions": edge_result["transition"][
            "resolved_contradictions"
        ],
        "new_contradictions": edge_result["transition"]["newly_contradicted"],
        "redundancy": edge_result["transition"]["redundancy"],
        "regression": edge_result["transition"]["regression"],
        "edge_verdict": edge_result["edge_verdict"],
        "judge_confidence": edge_result["confidence"],
        "judge_semantic_output": edge_result,
        "deterministic_mapping_output": mapping,
        "reward_before_clip": mapping["reward_before_clip"],
        "reward_after_clip": mapping["reward_after_clip"],
        "reward_after_path_budget": mapping["reward_after_path_budget"],
        "final_local_reward": mapping["final_local_reward"],
        "baseline_step_reward": _finite(baseline_step_reward, 0.0),
        "added_to_step_reward": mapping["added_to_step_reward"],
    }


def build_trajectory_probe(
    *,
    metadata,
    consistency,
    global_result,
    global_mapping,
):
    return {
        "record_type": "trajectory_global_judge_probe",
        "schema_version": "trajectory_global_probe_v1",
        **(metadata if isinstance(metadata, dict) else {}),
        **consistency,
        "global_verdict": global_result["global_verdict"],
        "global_confidence": global_result["confidence"],
        "critical_failure": global_result["critical_failure"],
        "trajectory_redundancy": global_result["trajectory_redundancy"],
        "judge_semantic_output": global_result,
        "deterministic_mapping_output": global_mapping,
    }


def edge_gain_gate(report):
    """Evaluate the hard offline admission conditions without tuning."""
    judge = report.get("judge", {}) if isinstance(report, dict) else {}
    mapping = report.get("mapping", {}) if isinstance(report, dict) else {}
    conditions = {
        "non_zero_coverage_ge_5pct": _finite(
            judge.get("non_zero_edge_coverage"), -1.0
        )
        >= 0.05,
        "non_zero_coverage_le_40pct": 0.0
        <= _finite(judge.get("non_zero_edge_coverage"), 2.0)
        <= 0.40,
        "local_global_spearman_positive": _finite(
            judge.get("local_global_spearman"), -1.0
        )
        > 0.0,
        "shortcut_positive_below_productive": _finite(
            judge.get("shortcut_positive_rate"), 2.0
        )
        < _finite(judge.get("productive_positive_rate"), -1.0),
        "single_action_positive_mass_below_60pct": _finite(
            mapping.get("single_action_positive_mass_share"), 2.0
        )
        < 0.60,
        "process_mass_not_above_historical_broad": _finite(
            mapping.get("process_reward_l1"), math.inf
        )
        <= _finite(mapping.get("historical_broad_process_reward_l1"), -1.0),
        "shortcut_reward_not_concentrated": _finite(
            mapping.get("shortcut_reward_mass_share"), 2.0
        )
        < 0.60,
        "gae_sign_flip_low": _finite(mapping.get("gae_sign_flip_rate"), 2.0)
        <= _finite(mapping.get("gae_sign_flip_rate_limit"), 0.10),
    }
    return {"conditions": conditions, "passed": all(conditions.values())}


class JudgeOutputCache:
    """Content-addressed JSON cache for every new Judge request."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def key(*, judge_name, prompt_version, model, prompt):
        payload = {
            "judge_name": judge_name,
            "prompt_version": prompt_version,
            "model": model,
            "prompt": prompt,
        }
        encoded = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _path(self, key):
        return self.root / key[:2] / f"{key}.json"

    def get(self, key):
        path = self._path(key)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)

    def put(self, key, value):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(value)
        payload.setdefault("cache_key", key)
        temporary = path.with_suffix(
            f".{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with self._lock:
            if path.exists():
                return self.get(key)
            with temporary.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
            os.replace(temporary, path)
        return payload


def group_records_by_path(records):
    grouped = defaultdict(list)
    for record in records:
        if not isinstance(record, dict):
            continue
        task_id = str(record.get("task_id") or record.get("task_hash") or "unknown")
        path_id = str(
            record.get("canonical_path_id")
            or record.get("runtime_path_id")
            or record.get("path_id")
            or record.get("original_path_id")
            or "unknown"
        )
        grouped[(task_id, path_id)].append(record)
    for steps in grouped.values():
        steps.sort(key=lambda item: int(_finite(item.get("step_idx"), 0)))
    return grouped
