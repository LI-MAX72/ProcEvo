"""Compact operation-based Canonical Working State and Edge Gain v3.

The LLM proposes changes only.  This module validates and applies those
changes deterministically.  It does not alter PPO, GAE, the action space, or
any historical reward mapping.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path

from inference.policy.edge_gain import (
    IMPORTANCE_WEIGHTS,
    STATUSES,
    STATUS_VALUES,
    normalize_task_checklist,
)


STATE_SCHEMA_VERSION = "canonical_working_state_v3"
UPDATE_SCHEMA_VERSION = "canonical_state_update_v3"
COMPACT_CONTEXT_VERSION = "compact_canonical_context_v1"
BUILDER_V3A = "canonical_state_builder_v3a"
BUILDER_V3B = "canonical_state_builder_v3b_compact"
POTENTIAL_VERSION = "canonical_state_potential_v3_components"

CLAIM_OPS = {"ADD", "AFFIRM", "SUPERSEDE", "RETRACT", "CONTRADICT", "RESOLVE"}
ANSWER_OPS = {"KEEP", "SET", "REPLACE", "RETRACT", "CONFLICT"}
REGRESSION_CLAIM_OPS = {"SUPERSEDE", "RETRACT", "CONTRADICT"}
_PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
_SPACE = re.compile(r"\s+")

DEFAULT_LIMITS = {
    "supported_claims": 8,
    "tentative_claims": 4,
    "active_conflicts": 4,
    "evidence_per_checklist_item": 2,
}
DEFAULT_POTENTIAL_CONFIG = {
    "candidate_supported_bonus": 0.05,
    "candidate_unsupported_penalty": 0.025,
    "conflict_per_item_penalty": 0.025,
    "conflict_total_penalty_cap": 0.10,
}


def compact_text(value, limit=1200):
    text = _SPACE.sub(" ", str(value or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def stable_id(prefix, value):
    normalized = compact_text(value, 4000).casefold()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _extract_object(raw):
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    decoder = json.JSONDecoder()
    values = []
    cursor = 0
    while cursor < len(text):
        start = text.find("{", cursor)
        if start < 0:
            break
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        if isinstance(value, dict):
            values.append(value)
        cursor = max(end, start + 1)
    if len(values) != 1:
        raise ValueError(f"expected exactly one JSON object, found {len(values)}")
    return values[0]


def _task_text(task):
    if isinstance(task, dict):
        for key in ("Question", "question", "prompt", "task", "task_text"):
            if task.get(key):
                return compact_text(task[key], 4000)
        return compact_text(json.dumps(task, ensure_ascii=False), 4000)
    return compact_text(task, 4000)


def initial_state(checklist):
    items = normalize_task_checklist(checklist)
    if not items:
        raise ValueError("canonical state requires a non-empty checklist")
    return {
        "schema_version": STATE_SCHEMA_VERSION,
        "checklist_items": [
            {
                **item,
                "status": "unresolved",
                "current_evidence": [],
                "supporting_claim_ids": [],
                "active_conflicts": [],
                "last_updated_step": None,
            }
            for item in items
        ],
        "current_candidate_answer": {
            "value": None,
            "supported": False,
            "evidence": [],
            "source_step": None,
        },
        "supported_claims": [],
        "tentative_claims": [],
        "invalidated_claims": [],
        "active_contradictions": [],
        "unresolved_requirements": [item["item_id"] for item in items],
    }


def validate_state(state, checklist=None):
    if not isinstance(state, dict):
        raise ValueError("state must be an object")
    if state.get("schema_version") != STATE_SCHEMA_VERSION:
        raise ValueError("invalid state schema_version")
    for key in (
        "checklist_items",
        "supported_claims",
        "tentative_claims",
        "invalidated_claims",
        "active_contradictions",
        "unresolved_requirements",
    ):
        if not isinstance(state.get(key), list):
            raise ValueError(f"{key} must be a list")
    candidate = state.get("current_candidate_answer")
    if not isinstance(candidate, dict):
        raise ValueError("current_candidate_answer must be an object")
    if not isinstance(candidate.get("supported"), bool):
        raise ValueError("candidate supported must be boolean")
    if not isinstance(candidate.get("evidence"), list):
        raise ValueError("candidate evidence must be a list")
    items = {}
    for item in state["checklist_items"]:
        item_id = str(item.get("item_id") or "")
        if not item_id or item_id in items:
            raise ValueError("checklist item ids must be non-empty and unique")
        if item.get("status") not in STATUSES:
            raise ValueError(f"invalid status for {item_id}")
        if item.get("importance") not in IMPORTANCE_WEIGHTS:
            raise ValueError(f"invalid importance for {item_id}")
        for key in ("current_evidence", "supporting_claim_ids", "active_conflicts"):
            if not isinstance(item.get(key), list):
                raise ValueError(f"{item_id}.{key} must be a list")
        items[item_id] = item
    if checklist is not None:
        expected = {
            item["item_id"]: item for item in normalize_task_checklist(checklist)
        }
        if set(items) != set(expected):
            raise ValueError("state checklist ids do not match task checklist")
        for item_id, expected_item in expected.items():
            actual = items[item_id]
            if actual["importance"] != expected_item["importance"]:
                raise ValueError(f"{item_id}.importance changed")
            if actual["description"] != expected_item["description"]:
                raise ValueError(f"{item_id}.description changed")
    active_ids = set()
    for bucket in ("supported_claims", "tentative_claims"):
        for claim in state[bucket]:
            claim_id = str(claim.get("claim_id") or "")
            if not claim_id or claim_id in active_ids:
                raise ValueError("active claim ids must be unique")
            active_ids.add(claim_id)
    conflict_ids = [
        str(conflict.get("conflict_id") or "")
        for conflict in state["active_contradictions"]
    ]
    if any(not value for value in conflict_ids) or len(conflict_ids) != len(
        set(conflict_ids)
    ):
        raise ValueError("active conflict ids must be non-empty and unique")
    return state


def seed_state(
    checklist,
    *,
    candidate=None,
    candidate_supported=True,
    supported_claims=None,
    checklist_statuses=None,
    step_idx=0,
):
    """Create a deterministic benchmark state without an LLM history call."""
    state = initial_state(checklist)
    items = {item["item_id"]: item for item in state["checklist_items"]}
    for raw in supported_claims or []:
        value = compact_text(raw["value"] if isinstance(raw, dict) else raw, 800)
        item_ids = (
            list(raw.get("checklist_item_ids", []))
            if isinstance(raw, dict)
            else ["answer_support"]
        )
        item_ids = [item_id for item_id in item_ids if item_id in items]
        claim = {
            "claim_id": stable_id("claim", value),
            "value": value,
            "evidence": [],
            "checklist_item_ids": item_ids,
            "source_step": step_idx,
            "last_updated_step": step_idx,
        }
        state["supported_claims"].append(claim)
        for item_id in item_ids:
            items[item_id]["supporting_claim_ids"].append(claim["claim_id"])
    if candidate:
        state["current_candidate_answer"] = {
            "value": compact_text(candidate, 1000),
            "supported": bool(candidate_supported),
            "evidence": [],
            "source_step": step_idx,
        }
    for item_id, status in (checklist_statuses or {}).items():
        if item_id not in items or status not in STATUSES:
            raise ValueError("invalid benchmark checklist status")
        items[item_id]["status"] = status
        items[item_id]["last_updated_step"] = step_idx
    state["unresolved_requirements"] = [
        item["item_id"]
        for item in state["checklist_items"]
        if item["status"] != "satisfied"
    ]
    return validate_state(state, checklist)


def _claim_score(claim, item_importance):
    importance = max(
        (
            IMPORTANCE_WEIGHTS[item_importance[item_id]]
            for item_id in claim.get("checklist_item_ids", [])
            if item_id in item_importance
        ),
        default=0,
    )
    recency = int(claim.get("last_updated_step") or 0)
    evidence = min(len(claim.get("evidence", [])), 2)
    return importance, evidence, recency, claim.get("claim_id", "")


def compact_canonical_context(state, checklist=None, limits=None):
    """Return a relevance-ranked compact prompt view; full state is untouched."""
    state = validate_state(state, checklist)
    cfg = {**DEFAULT_LIMITS, **(limits or {})}
    importance = {
        item["item_id"]: item["importance"] for item in state["checklist_items"]
    }

    def claims(bucket, limit):
        deduped = {}
        for claim in state[bucket]:
            key = compact_text(claim.get("value"), 800).casefold()
            current = deduped.get(key)
            if current is None or _claim_score(claim, importance) > _claim_score(
                current, importance
            ):
                deduped[key] = claim
        ranked = sorted(
            deduped.values(),
            key=lambda claim: _claim_score(claim, importance),
            reverse=True,
        )
        return [
            {
                "claim_id": claim["claim_id"],
                "value": compact_text(claim["value"], 500),
                "checklist_item_ids": claim.get("checklist_item_ids", []),
                "evidence": [
                    compact_text(value, 240)
                    for value in claim.get("evidence", [])[:2]
                ],
            }
            for claim in ranked[: int(limit)]
        ]

    conflicts = sorted(
        state["active_contradictions"],
        key=lambda value: (
            max(
                (
                    IMPORTANCE_WEIGHTS[importance[item_id]]
                    for item_id in value.get("checklist_item_ids", [])
                    if item_id in importance
                ),
                default=0,
            ),
            int(value.get("source_step") or 0),
        ),
        reverse=True,
    )[: int(cfg["active_conflicts"])]
    context = {
        "context_version": COMPACT_CONTEXT_VERSION,
        "checklist_items": [
            {
                "id": item["item_id"],
                "importance": item["importance"],
                "status": item["status"],
                "evidence": [
                    compact_text(value, 240)
                    for value in item["current_evidence"][
                        : int(cfg["evidence_per_checklist_item"])
                    ]
                ],
                "supporting_claim_ids": item["supporting_claim_ids"],
                "active_conflicts": item["active_conflicts"],
            }
            for item in state["checklist_items"]
        ],
        "current_candidate_answer": {
            "value": compact_text(
                state["current_candidate_answer"].get("value"), 800
            )
            or None,
            "supported": state["current_candidate_answer"]["supported"],
            "evidence": [
                compact_text(value, 240)
                for value in state["current_candidate_answer"].get(
                    "evidence", []
                )[:2]
            ],
        },
        "supported_claims": claims(
            "supported_claims", cfg["supported_claims"]
        ),
        "tentative_claims": claims(
            "tentative_claims", cfg["tentative_claims"]
        ),
        "active_conflicts": [
            {
                "conflict_id": value["conflict_id"],
                "description": compact_text(value["description"], 500),
                "claim_ids": value.get("claim_ids", []),
                "checklist_item_ids": value.get("checklist_item_ids", []),
            }
            for value in conflicts
        ],
        "unresolved_critical_major_requirements": [
            item["item_id"]
            for item in state["checklist_items"]
            if item["importance"] in {"critical", "major"}
            and item["status"] != "satisfied"
        ],
    }
    return context


def history_fallback(snippets=None, reasons=None):
    allowed = {
        "claim_replacement_unclear",
        "candidate_source_unclear",
        "conflict_trace_required",
        "evidence_reference_missing",
    }
    reasons = list(reasons or [])
    if not snippets or not reasons:
        return {"used": False, "reasons": [], "snippets": []}
    if any(reason not in allowed for reason in reasons):
        raise ValueError("unsupported history fallback reason")
    return {
        "used": True,
        "reasons": reasons,
        "snippets": [compact_text(value, 700) for value in snippets[:3]],
    }


def build_builder_prompt(
    task,
    checklist,
    state,
    *,
    action,
    agent_output,
    prompt_version=BUILDER_V3A,
    fallback=None,
):
    prompt_files = {
        BUILDER_V3A: "canonical_state_builder_v3a.txt",
        BUILDER_V3B: "canonical_state_builder_v3b_compact.txt",
    }
    if prompt_version not in prompt_files:
        raise ValueError(f"unsupported builder prompt {prompt_version}")
    template = (_PROMPT_DIR / prompt_files[prompt_version]).read_text(
        encoding="utf-8"
    )
    compact_checklist = [
        {
            "id": item["item_id"],
            "importance": item["importance"],
            "description": compact_text(item["description"], 500),
        }
        for item in normalize_task_checklist(checklist)
    ]
    values = {
        "task": _task_text(task),
        "checklist": _json(compact_checklist),
        "compact_canonical_context": _json(
            compact_canonical_context(state, checklist)
        ),
        "action": compact_text(action, 120),
        "agent_output": compact_text(agent_output, 2400),
        "history_fallback": _json(fallback or history_fallback()),
    }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def parse_update(raw, checklist):
    parsed = _extract_object(raw)
    if parsed.get("schema_version") != UPDATE_SCHEMA_VERSION:
        raise ValueError("invalid update schema_version")
    if not isinstance(parsed.get("claim_ops"), list):
        raise ValueError("claim_ops must be a list")
    if not isinstance(parsed.get("checklist_ops"), list):
        raise ValueError("checklist_ops must be a list")
    answer = parsed.get("answer_op")
    if not isinstance(answer, dict):
        raise ValueError("answer_op must be an object")
    checklist_ids = {
        item["item_id"] for item in normalize_task_checklist(checklist)
    }
    claim_ops = []
    for index, raw_op in enumerate(parsed["claim_ops"]):
        if not isinstance(raw_op, dict):
            raise ValueError("claim op must be an object")
        op = str(raw_op.get("op") or "").upper()
        if op not in CLAIM_OPS:
            raise ValueError(f"invalid claim op {op!r}")
        target = compact_text(raw_op.get("target"), 120) or None
        claim = compact_text(raw_op.get("claim"), 800) or None
        evidence = compact_text(raw_op.get("evidence"), 400) or None
        item_ids = list(
            dict.fromkeys(
                str(value) for value in raw_op.get("checklist_item_ids", [])
            )
        )
        if any(item_id not in checklist_ids for item_id in item_ids):
            raise ValueError("claim op contains unknown checklist id")
        if op in {"ADD", "SUPERSEDE", "CONTRADICT"} and not claim:
            raise ValueError(f"{op} requires claim")
        if op in {"AFFIRM", "SUPERSEDE", "RETRACT", "RESOLVE"} and not target:
            raise ValueError(f"{op} requires target")
        claim_ops.append(
            {
                "op": op,
                "target": target,
                "claim": claim,
                "evidence": evidence,
                "checklist_item_ids": item_ids,
                "operation_index": index,
            }
        )
    answer_op = str(answer.get("op") or "").upper()
    if answer_op not in ANSWER_OPS:
        raise ValueError("invalid answer op")
    answer_value = compact_text(answer.get("value"), 1000) or None
    if answer_op in {"SET", "REPLACE", "CONFLICT"} and not answer_value:
        raise ValueError(f"{answer_op} requires answer value")
    checklist_ops = []
    seen = set()
    for raw_op in parsed["checklist_ops"]:
        if not isinstance(raw_op, dict):
            raise ValueError("checklist op must be an object")
        item_id = str(raw_op.get("id") or "")
        status = str(raw_op.get("status") or "").lower()
        if item_id not in checklist_ids or item_id in seen:
            raise ValueError("invalid or duplicate checklist op id")
        if status not in STATUSES:
            raise ValueError("invalid checklist status")
        claim_ids = list(
            dict.fromkeys(
                str(value)
                for value in raw_op.get("supporting_claim_ids", [])
                if str(value)
            )
        )
        checklist_ops.append(
            {
                "id": item_id,
                "status": status,
                "evidence": compact_text(raw_op.get("evidence"), 400) or None,
                "supporting_claim_ids": claim_ids,
            }
        )
        seen.add(item_id)
    return {
        "schema_version": UPDATE_SCHEMA_VERSION,
        "claim_ops": claim_ops,
        "answer_op": {
            "op": answer_op,
            "value": answer_value,
            "supported": bool(answer.get("supported", False)),
            "evidence": compact_text(answer.get("evidence"), 400) or None,
        },
        "checklist_ops": checklist_ops,
    }


def _active_claims(state):
    return {
        claim["claim_id"]: (bucket, claim)
        for bucket in ("supported_claims", "tentative_claims")
        for claim in state[bucket]
    }


def _invalidate_claim(state, claim_id, step_idx, reason):
    found = _active_claims(state).get(claim_id)
    if found is None:
        return False
    bucket, claim = found
    state[bucket] = [
        value for value in state[bucket] if value["claim_id"] != claim_id
    ]
    state["invalidated_claims"].append(
        {
            **claim,
            "invalidated_step": step_idx,
            "invalidation_reason": compact_text(reason, 300),
        }
    )
    for item in state["checklist_items"]:
        if claim_id not in item["supporting_claim_ids"]:
            continue
        item["supporting_claim_ids"] = [
            value for value in item["supporting_claim_ids"] if value != claim_id
        ]
        if not item["supporting_claim_ids"] and item["status"] == "satisfied":
            item["status"] = "partial"
            item["last_updated_step"] = step_idx
    return True


def _add_claim(state, op, step_idx):
    claim_id = stable_id("claim", op["claim"])
    found = _active_claims(state).get(claim_id)
    evidence = [op["evidence"]] if op["evidence"] else []
    if found:
        _, claim = found
        claim["evidence"] = list(
            dict.fromkeys(claim.get("evidence", []) + evidence)
        )
        claim["last_updated_step"] = step_idx
        return claim
    claim = {
        "claim_id": claim_id,
        "value": op["claim"],
        "evidence": evidence,
        "checklist_item_ids": op["checklist_item_ids"],
        "source_step": step_idx,
        "last_updated_step": step_idx,
    }
    state["supported_claims"].append(claim)
    return claim


def _add_conflict(state, op, step_idx, *, prefix="conflict"):
    description = op["claim"]
    conflict_id = stable_id(prefix, f"{op.get('target')}|{description}")
    if any(
        value["conflict_id"] == conflict_id
        for value in state["active_contradictions"]
    ):
        return conflict_id
    state["active_contradictions"].append(
        {
            "conflict_id": conflict_id,
            "description": description,
            "claim_ids": [op["target"]] if op.get("target") else [],
            "checklist_item_ids": op["checklist_item_ids"],
            "source_step": step_idx,
        }
    )
    return conflict_id


def apply_update(state, proposal, checklist, step_idx):
    """Apply validated v3 operations and preserve one authoritative answer."""
    state = copy.deepcopy(validate_state(state, checklist))
    items = {item["item_id"]: item for item in state["checklist_items"]}
    trace = {
        "applied_claim_ops": [],
        "ignored_claim_ops": [],
        "invalidated_claim_ids": [],
        "added_claim_ids": [],
        "added_conflict_ids": [],
        "resolved_conflict_ids": [],
        "answer_operation": proposal["answer_op"]["op"],
        "automatic_checklist_downgrades": [],
    }

    for op in proposal["claim_ops"]:
        kind = op["op"]
        if kind == "ADD":
            claim = _add_claim(state, op, step_idx)
            trace["added_claim_ids"].append(claim["claim_id"])
        elif kind == "AFFIRM":
            found = _active_claims(state).get(op["target"])
            if not found:
                trace["ignored_claim_ops"].append(op)
                continue
            _, claim = found
            if op["evidence"]:
                claim["evidence"] = list(
                    dict.fromkeys(claim.get("evidence", []) + [op["evidence"]])
                )
            claim["last_updated_step"] = step_idx
        elif kind == "SUPERSEDE":
            before_status = {
                item_id: item["status"] for item_id, item in items.items()
            }
            if not _invalidate_claim(
                state, op["target"], step_idx, "superseded by newer claim"
            ):
                trace["ignored_claim_ops"].append(op)
                continue
            trace["invalidated_claim_ids"].append(op["target"])
            claim = _add_claim(state, op, step_idx)
            trace["added_claim_ids"].append(claim["claim_id"])
            for item_id, item in items.items():
                if (
                    before_status[item_id] == "satisfied"
                    and item["status"] == "partial"
                ):
                    trace["automatic_checklist_downgrades"].append(item_id)
        elif kind == "RETRACT":
            before_status = {
                item_id: item["status"] for item_id, item in items.items()
            }
            if not _invalidate_claim(
                state, op["target"], step_idx, "explicitly retracted"
            ):
                trace["ignored_claim_ops"].append(op)
                continue
            trace["invalidated_claim_ids"].append(op["target"])
            for item_id, item in items.items():
                if (
                    before_status[item_id] == "satisfied"
                    and item["status"] == "partial"
                ):
                    trace["automatic_checklist_downgrades"].append(item_id)
        elif kind == "CONTRADICT":
            conflict_id = _add_conflict(state, op, step_idx)
            trace["added_conflict_ids"].append(conflict_id)
        elif kind == "RESOLVE":
            before = len(state["active_contradictions"])
            state["active_contradictions"] = [
                value
                for value in state["active_contradictions"]
                if value["conflict_id"] != op["target"]
            ]
            if len(state["active_contradictions"]) < before:
                trace["resolved_conflict_ids"].append(op["target"])
            else:
                trace["ignored_claim_ops"].append(op)
                continue
        trace["applied_claim_ops"].append(op)

    answer = proposal["answer_op"]
    current = state["current_candidate_answer"]
    if answer["op"] in {"SET", "REPLACE"}:
        old_value = current.get("value")
        if answer["op"] == "REPLACE" and old_value:
            state["invalidated_claims"].append(
                {
                    "claim_id": stable_id("answer", old_value),
                    "value": old_value,
                    "evidence": current.get("evidence", []),
                    "checklist_item_ids": ["task_answer"]
                    if "task_answer" in items
                    else [],
                    "source_step": current.get("source_step"),
                    "last_updated_step": current.get("source_step"),
                    "invalidated_step": step_idx,
                    "invalidation_reason": "authoritative candidate replaced",
                }
            )
        state["current_candidate_answer"] = {
            "value": answer["value"],
            "supported": answer["supported"],
            "evidence": [answer["evidence"]] if answer["evidence"] else [],
            "source_step": step_idx,
        }
    elif answer["op"] == "RETRACT":
        if current.get("value"):
            state["invalidated_claims"].append(
                {
                    "claim_id": stable_id("answer", current["value"]),
                    "value": current["value"],
                    "evidence": current.get("evidence", []),
                    "checklist_item_ids": ["task_answer"]
                    if "task_answer" in items
                    else [],
                    "source_step": current.get("source_step"),
                    "last_updated_step": current.get("source_step"),
                    "invalidated_step": step_idx,
                    "invalidation_reason": "authoritative candidate retracted",
                }
            )
        state["current_candidate_answer"] = {
            "value": None,
            "supported": False,
            "evidence": [],
            "source_step": None,
        }
        if "task_answer" in items and items["task_answer"]["status"] == "satisfied":
            items["task_answer"]["status"] = "partial"
            items["task_answer"]["last_updated_step"] = step_idx
            trace["automatic_checklist_downgrades"].append("task_answer")
    elif answer["op"] == "CONFLICT":
        op = {
            "target": (
                stable_id("answer", current["value"])
                if current.get("value")
                else None
            ),
            "claim": f"Candidate alternative: {answer['value']}",
            "checklist_item_ids": ["task_answer"]
            if "task_answer" in items
            else [],
        }
        conflict_id = _add_conflict(
            state, op, step_idx, prefix="answer_conflict"
        )
        trace["added_conflict_ids"].append(conflict_id)

    for op in proposal["checklist_ops"]:
        item = items[op["id"]]
        item["status"] = op["status"]
        item["current_evidence"] = [op["evidence"]] if op["evidence"] else []
        active_claim_ids = set(_active_claims(state))
        item["supporting_claim_ids"] = [
            claim_id
            for claim_id in op["supporting_claim_ids"]
            if claim_id in active_claim_ids
        ]
        item["last_updated_step"] = step_idx

    conflicts_by_item = {item_id: [] for item_id in items}
    for conflict in state["active_contradictions"]:
        for item_id in conflict["checklist_item_ids"]:
            if item_id in conflicts_by_item:
                conflicts_by_item[item_id].append(conflict["conflict_id"])
    for item_id, item in items.items():
        item["active_conflicts"] = conflicts_by_item[item_id]
        if item["active_conflicts"]:
            item["status"] = "contradicted"
            item["last_updated_step"] = step_idx

    state["unresolved_requirements"] = [
        item["item_id"]
        for item in state["checklist_items"]
        if item["status"] != "satisfied"
    ]
    return validate_state(state, checklist), trace


def potential(state, config=None):
    state = validate_state(state)
    cfg = {**DEFAULT_POTENTIAL_CONFIG, **(config or {})}
    numerator = 0.0
    denominator = 0.0
    for item in state["checklist_items"]:
        weight = IMPORTANCE_WEIGHTS[item["importance"]]
        numerator += weight * STATUS_VALUES[item["status"]]
        denominator += weight
    checklist_component = numerator / denominator
    candidate = state["current_candidate_answer"]
    if not candidate.get("value"):
        candidate_component = 0.0
    elif candidate["supported"]:
        candidate_component = float(cfg["candidate_supported_bonus"])
    else:
        candidate_component = -float(cfg["candidate_unsupported_penalty"])
    conflict_component = min(
        len(state["active_contradictions"])
        * float(cfg["conflict_per_item_penalty"]),
        float(cfg["conflict_total_penalty_cap"]),
    )
    return {
        "potential_version": POTENTIAL_VERSION,
        "Phi_checklist": checklist_component,
        "candidate_component": candidate_component,
        "active_conflict_component": conflict_component,
        "Phi": checklist_component + candidate_component - conflict_component,
    }


def edge_diagnostics(state_before, state_after, trace=None, config=None):
    before = potential(state_before, config)
    after = potential(state_after, config)
    component_deltas = {
        "checklist": after["Phi_checklist"] - before["Phi_checklist"],
        "candidate": (
            after["candidate_component"] - before["candidate_component"]
        ),
        "active_conflict": -(
            after["active_conflict_component"]
            - before["active_conflict_component"]
        ),
    }
    positives = sum(max(value, 0.0) for value in component_deltas.values())
    negatives = sum(min(value, 0.0) for value in component_deltas.values())
    semantic = semantic_regression(state_before, state_after, trace)
    return {
        "potential_version": POTENTIAL_VERSION,
        "Phi_before": before["Phi"],
        "Phi_after": after["Phi"],
        "component_deltas": component_deltas,
        "positive_component": positives,
        "negative_component": negatives,
        "net_gain": after["Phi"] - before["Phi"],
        "semantic_regression": semantic,
    }


def semantic_regression(state_before, state_after, trace=None):
    before_items = {
        item["item_id"]: item for item in state_before["checklist_items"]
    }
    after_items = {
        item["item_id"]: item for item in state_after["checklist_items"]
    }
    downgrades = []
    for item_id in before_items:
        if STATUS_VALUES[after_items[item_id]["status"]] < STATUS_VALUES[
            before_items[item_id]["status"]
        ]:
            downgrades.append(item_id)
    before_candidate = state_before["current_candidate_answer"]
    after_candidate = state_after["current_candidate_answer"]
    candidate_degraded = bool(
        before_candidate.get("value")
        and (
            not after_candidate.get("value")
            or (
                before_candidate.get("supported")
                and not after_candidate.get("supported")
            )
        )
    )
    new_conflicts = max(
        len(state_after["active_contradictions"])
        - len(state_before["active_contradictions"]),
        0,
    )
    invalidations = len((trace or {}).get("invalidated_claim_ids", []))
    answer_op = (trace or {}).get("answer_operation")
    detected = bool(
        downgrades
        or candidate_degraded
        or new_conflicts
        or invalidations
        or answer_op in {"REPLACE", "RETRACT", "CONFLICT"}
    )
    return {
        "detected": detected,
        "checklist_downgrades": downgrades,
        "candidate_degraded": candidate_degraded,
        "new_active_conflicts": new_conflicts,
        "invalidated_active_claims": invalidations,
        "answer_operation": answer_op,
    }


def builder_detected_regression(proposal):
    if any(
        op["op"] in REGRESSION_CLAIM_OPS for op in proposal["claim_ops"]
    ):
        return True
    if proposal["answer_op"]["op"] in {"REPLACE", "RETRACT", "CONFLICT"}:
        return True
    return any(
        op["status"] in {"partial", "contradicted"}
        for op in proposal["checklist_ops"]
    )


def cache_identity(
    *,
    judge_name,
    prompt_version,
    model,
    task_id,
    path_id,
    step_idx,
    prompt,
):
    return {
        "judge_name": judge_name,
        "prompt_version": prompt_version,
        "state_schema_version": STATE_SCHEMA_VERSION,
        "update_schema_version": UPDATE_SCHEMA_VERSION,
        "compact_context_version": COMPACT_CONTEXT_VERSION,
        "potential_version": POTENTIAL_VERSION,
        "model": model,
        "task_id": str(task_id),
        "path_id": str(path_id),
        "step_idx": int(step_idx),
        "input_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
