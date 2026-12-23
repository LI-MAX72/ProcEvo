"""Synchronous local state used only for policy action validity.

This module deliberately has no dependency on Builder, Delta Judge, canonical
reward state, maturity, or futures.  It consumes only action results that are
already available before the next policy sample.
"""

from __future__ import annotations

import copy
import re


STATE_VERSION = "policy_runtime_state_v1"

_SPACE = re.compile(r"\s+")
_FINAL_ANSWER = re.compile(
    r"(?:\bfinal\s+answer|^answer)\s*[:：]\s*\S+",
    re.IGNORECASE,
)
_CALCULATION = re.compile(
    r"(?:\d[\d,.]*\s*[-+*/=]\s*\d)|"
    r"(?:\b(?:because|therefore|thus|hence|computed?|calculated?|"
    r"verified?|evidence|supports?)\b)",
    re.IGNORECASE,
)
_CODE_OUTPUT = re.compile(
    r"```(?:python)?|(?:^|\n)\s*(?:def |class |print\s*\()",
    re.IGNORECASE,
)
_EXPLICIT_FATAL = re.compile(
    r"(?:<fatal_contradiction>|fatal[\s_-]+contradiction|"
    r"unresolved[\s_-]+fatal[\s_-]+conflict|cannot[\s_-]+reconcile"
    r"[\s_-]+(?:the[\s_-]+)?contradiction)",
    re.IGNORECASE,
)
_EXPLICIT_RESOLUTION = re.compile(
    r"(?:</fatal_contradiction>|fatal[\s_-]+contradiction[\s_-]+resolved|"
    r"no[\s_-]+fatal[\s_-]+contradiction[\s_-]+remains)",
    re.IGNORECASE,
)
_ERROR_RESULT = re.compile(
    r"^\s*(?:error|failed|failure|file not exists|traceback)\b",
    re.IGNORECASE,
)

_CANDIDATE_ACTIONS = {"conclude", "summarize"}
_TOOL_ACTIONS = {
    "search_arxiv",
    "search_bing",
    "access_website",
    "run_python",
    "read_file",
}


def _text(value, limit=4000):
    return _SPACE.sub(" ", str(value or "")).strip()[:limit]


def initial_policy_runtime_state(task=None):
    task = task if isinstance(task, dict) else {}
    requirement_text = " ".join(
        _text(task.get(key), 1200)
        for key in ("Question", "req", "type")
        if task.get(key) not in (None, "")
    )
    requires_code = bool(
        str(task.get("req") or "").strip().lower() == "code"
        or re.search(
            r"\b(?:write|provide|supply|return)\b.{0,30}\b"
            r"(?:python\s+)?(?:program|code|script)\b",
            requirement_text,
            re.IGNORECASE,
        )
    )
    return {
        "schema_version": STATE_VERSION,
        "candidate_exists": False,
        "candidate_source_step": None,
        "candidate_source_action": None,
        "candidate_preview": "",
        "local_support_exists": False,
        "local_support_sources": [],
        "critical_output_required": "code" if requires_code else "answer",
        "critical_output_present": False,
        "explicit_fatal_contradiction": False,
        "fatal_contradiction_source_step": None,
        "updated_step_ids": [],
        "last_updated_step": None,
    }


def _valid_local_tool_result(step, action, output):
    provenance = step.get("tool_provenance")
    if not isinstance(provenance, dict):
        return False
    return bool(
        action in _TOOL_ACTIONS
        and provenance.get("execution_success") is True
        and _text(provenance.get("result_text"))
        and not _ERROR_RESULT.search(output)
    )


def _step_identifier(step):
    return str(
        step.get("step_uid")
        or step.get("agent_call_judge_step_uid")
        or f"step:{int(step.get('step_idx') or 0)}"
    )


def update_policy_runtime_state(state, step, task=None):
    """Return state updated from one already-completed local action."""
    current = (
        copy.deepcopy(state)
        if isinstance(state, dict)
        and state.get("schema_version") == STATE_VERSION
        else initial_policy_runtime_state(task)
    )
    if not isinstance(step, dict):
        return current
    step_id = _step_identifier(step)
    if step_id in current["updated_step_ids"]:
        return current

    action = _text(
        step.get("executed_action_name")
        or step.get("workflow_executed_action_name")
        or step.get("action"),
        100,
    ).lower()
    output = _text(
        step.get("raw_agent_output_text")
        or step.get("agent_output_text"),
        4000,
    )
    card = (
        step.get("process_card")
        if isinstance(step.get("process_card"), dict)
        else {}
    )
    used_evidence = [
        _text(item, 600)
        for item in card.get("used_evidence") or []
        if _text(item, 600)
    ]
    new_contribution = _text(card.get("new_contribution"), 1000)
    combined_local_text = " ".join(
        value
        for value in (
            output,
            new_contribution,
            _text(card.get("remaining_risk"), 1000),
        )
        if value
    )
    valid_tool = _valid_local_tool_result(step, action, output)
    meaningful_output = bool(output and not _ERROR_RESULT.search(output))

    candidate = bool(
        _FINAL_ANSWER.search(output)
        or (action in _CANDIDATE_ACTIONS and meaningful_output)
        or (action == "run_python" and valid_tool)
    )
    if candidate and not current["candidate_exists"]:
        current["candidate_exists"] = True
        current["candidate_source_step"] = int(step.get("step_idx") or 0)
        current["candidate_source_action"] = action
        current["candidate_preview"] = output[:600]

    support_sources = []
    if valid_tool:
        support_sources.append("completed_tool_result")
    if used_evidence:
        support_sources.append("process_card_used_evidence")
    if meaningful_output and _CALCULATION.search(output):
        support_sources.append("explicit_local_reasoning_or_calculation")
    if candidate and action in _CANDIDATE_ACTIONS and len(output.split()) >= 8:
        support_sources.append("substantive_conclusion")
    for source in support_sources:
        if source not in current["local_support_sources"]:
            current["local_support_sources"].append(source)
    if support_sources:
        current["local_support_exists"] = True

    if current["critical_output_required"] == "code":
        output_present = bool(
            (valid_tool and action == "run_python")
            or _CODE_OUTPUT.search(output)
        )
    else:
        output_present = candidate
    current["critical_output_present"] = bool(
        current["critical_output_present"] or output_present
    )

    if _EXPLICIT_RESOLUTION.search(combined_local_text):
        current["explicit_fatal_contradiction"] = False
        current["fatal_contradiction_source_step"] = None
    elif _EXPLICIT_FATAL.search(combined_local_text):
        current["explicit_fatal_contradiction"] = True
        current["fatal_contradiction_source_step"] = int(
            step.get("step_idx") or 0
        )

    current["updated_step_ids"].append(step_id)
    current["last_updated_step"] = int(step.get("step_idx") or 0)
    return current


def policy_runtime_readiness(state):
    state = (
        state
        if isinstance(state, dict)
        and state.get("schema_version") == STATE_VERSION
        else initial_policy_runtime_state()
    )
    reasons = []
    if not state.get("candidate_exists"):
        reasons.append("no_local_candidate")
    if not state.get("local_support_exists"):
        reasons.append("no_local_support")
    if state.get("explicit_fatal_contradiction"):
        reasons.append("explicit_fatal_contradiction")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "candidate_exists": bool(state.get("candidate_exists")),
        "local_support_exists": bool(state.get("local_support_exists")),
        "critical_output_required": state.get(
            "critical_output_required", "answer"
        ),
        "critical_output_present": bool(
            state.get("critical_output_present")
        ),
        "explicit_fatal_contradiction": bool(
            state.get("explicit_fatal_contradiction")
        ),
        "last_updated_step": state.get("last_updated_step"),
        "state_version": STATE_VERSION,
        "source": "synchronous_local_action_results",
        "judge_future_dependency": False,
    }


def can_terminate(runtime_state):
    """Natural termination validity from synchronous local evidence only."""
    return policy_runtime_readiness(runtime_state)["valid"]
