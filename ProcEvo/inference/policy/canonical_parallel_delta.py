"""Stateless per-edge extraction and deterministic canonical-state reduction."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from inference.policy.agent_call_judge_utils import (
    prepare_agent_call_judge_request_kwargs,
)
from inference.policy.canonical_edge_gain_v3 import (
    UPDATE_SCHEMA_VERSION,
    apply_update,
    compact_text,
    stable_id,
)
from inference.policy.edge_gain import STATUSES, normalize_task_checklist


DELTA_SCHEMA_VERSION = "canonical_parallel_delta_v1"
DELTA_PROMPT_VERSION = "canonical_parallel_delta_v1"
_PROMPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "prompts"
    / "canonical_parallel_delta_v1.txt"
)
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
CLAIM_KINDS = {"assert", "supersede", "retract", "contradict", "resolve"}
ANSWER_KINDS = {"keep", "set", "replace", "retract", "conflict"}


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
    matching = [
        value
        for value in values
        if value.get("schema_version") == DELTA_SCHEMA_VERSION
    ]
    if matching:
        # Some reasoning models echo a schema example before their answer.
        # The last schema-matching object is the actual response.
        return matching[-1]
    if len(values) != 1:
        raise ValueError(f"expected one delta JSON object, found {len(values)}")
    return values[0]


def _task_text(task):
    if isinstance(task, dict):
        for key in ("Question", "question", "prompt", "task", "task_text"):
            if task.get(key):
                return compact_text(task[key], 3000)
        return compact_text(json.dumps(task, ensure_ascii=False), 3000)
    return compact_text(task, 3000)


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def build_delta_prompt(task, checklist, step, previous_step=None):
    template = _PROMPT_PATH.read_text(encoding="utf-8")
    compact_checklist = [
        {
            "id": item["item_id"],
            "importance": item["importance"],
            "description": compact_text(item["description"], 320),
        }
        for item in normalize_task_checklist(checklist)
    ]
    previous_step = previous_step if isinstance(previous_step, dict) else {}
    values = {
        "task": _task_text(task),
        "checklist": _json(compact_checklist),
        "previous_action": compact_text(
            previous_step.get("executed_action_name")
            or previous_step.get("workflow_executed_action_name")
            or previous_step.get("action")
            or "none",
            80,
        ),
        "previous_output": compact_text(
            previous_step.get("raw_agent_output_text")
            or previous_step.get("agent_output_text")
            or "",
            900,
        ),
        "action": compact_text(
            step.get("executed_action_name")
            or step.get("workflow_executed_action_name")
            or step.get("action")
            or "unknown",
            80,
        ),
        "agent_output": compact_text(
            step.get("raw_agent_output_text")
            or step.get("agent_output_text")
            or "",
            1400,
        ),
    }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def parse_delta(raw, checklist):
    parsed = _extract_object(raw)
    if parsed.get("schema_version") != DELTA_SCHEMA_VERSION:
        raise ValueError("invalid delta schema_version")
    checklist_ids = {
        item["item_id"] for item in normalize_task_checklist(checklist)
    }
    raw_claims = parsed.get("claim_events")
    raw_answer = parsed.get("answer_event")
    raw_checklist = parsed.get("checklist_events")
    if not isinstance(raw_claims, list):
        raise ValueError("claim_events must be a list")
    if not isinstance(raw_answer, dict):
        raise ValueError("answer_event must be an object")
    if not isinstance(raw_checklist, list):
        raise ValueError("checklist_events must be a list")
    claims = []
    for raw_event in raw_claims:
        if not isinstance(raw_event, dict):
            raise ValueError("claim event must be an object")
        kind = str(raw_event.get("kind") or "").lower()
        if kind not in CLAIM_KINDS:
            raise ValueError(f"invalid claim event kind {kind!r}")
        claim = compact_text(raw_event.get("claim"), 600) or None
        target_text = compact_text(raw_event.get("target_text"), 600) or None
        item_ids = list(
            dict.fromkeys(
                str(value)
                for value in raw_event.get("checklist_item_ids", [])
            )
        )
        item_ids = [item_id for item_id in item_ids if item_id in checklist_ids]
        if kind in {"assert", "supersede", "contradict"} and not claim:
            continue
        if kind in {"supersede", "retract", "resolve"} and not target_text:
            continue
        claims.append(
            {
                "kind": kind,
                "claim": claim,
                "target_text": target_text,
                "checklist_item_ids": item_ids,
                "evidence": compact_text(raw_event.get("evidence"), 300)
                or None,
            }
        )
    answer_kind = str(raw_answer.get("kind") or "").lower()
    if answer_kind not in ANSWER_KINDS:
        raise ValueError("invalid answer event kind")
    answer_value = compact_text(raw_answer.get("value"), 800) or None
    if answer_kind in {"set", "replace", "conflict"} and not answer_value:
        answer_kind = "keep"
    checklist_events = []
    seen = set()
    for raw_event in raw_checklist:
        if not isinstance(raw_event, dict):
            raise ValueError("checklist event must be an object")
        item_id = str(raw_event.get("id") or "")
        status = str(raw_event.get("status") or "").lower()
        if item_id not in checklist_ids or item_id in seen:
            continue
        if status not in STATUSES:
            raise ValueError("invalid checklist event status")
        checklist_events.append(
            {
                "id": item_id,
                "status": status,
                "evidence": compact_text(raw_event.get("evidence"), 300)
                or None,
            }
        )
        seen.add(item_id)
    return {
        "schema_version": DELTA_SCHEMA_VERSION,
        "claim_events": claims,
        "answer_event": {
            "kind": answer_kind,
            "value": answer_value,
            "supported": bool(raw_answer.get("supported", False)),
            "evidence": compact_text(raw_answer.get("evidence"), 300) or None,
        },
        "checklist_events": checklist_events,
        "ambiguous": bool(parsed.get("ambiguous", False)),
    }


def _normalized(value):
    return _SPACE.sub(" ", str(value or "")).strip().casefold()


def _tokens(value):
    return set(_TOKEN.findall(_normalized(value)))


def _resolve_target(state, target_text, *, conflicts=False):
    target = _normalized(target_text)
    if not target:
        return None, "missing_target"
    if conflicts:
        candidates = [
            (row["conflict_id"], row.get("description") or "")
            for row in state.get("active_contradictions", [])
        ]
    else:
        candidates = [
            (row["claim_id"], row.get("value") or "")
            for bucket in ("supported_claims", "tentative_claims")
            for row in state.get(bucket, [])
        ]
    for candidate_id, value in candidates:
        if target in {candidate_id.casefold(), _normalized(value)}:
            return candidate_id, None
    target_tokens = _tokens(target)
    scored = []
    for candidate_id, value in candidates:
        value_tokens = _tokens(value)
        union = target_tokens | value_tokens
        score = len(target_tokens & value_tokens) / len(union) if union else 0.0
        scored.append((score, candidate_id))
    scored.sort(reverse=True)
    if scored and scored[0][0] >= 0.72:
        if len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.12:
            return scored[0][1], None
    return None, "unresolved_target"


def delta_to_update(state, delta, checklist):
    """Resolve text targets against current state and emit a v3 proposal."""
    ambiguous_reasons = []
    claim_ops = []
    newly_supported = {}
    for event in delta["claim_events"]:
        kind = event["kind"]
        target = None
        if kind in {"supersede", "retract", "resolve"}:
            target, reason = _resolve_target(
                state,
                event["target_text"],
                conflicts=kind == "resolve",
            )
            if target is None:
                ambiguous_reasons.append(
                    f"{kind}:{reason}:{event['target_text']}"
                )
                continue
        op = {
            "op": {
                "assert": "ADD",
                "supersede": "SUPERSEDE",
                "retract": "RETRACT",
                "contradict": "CONTRADICT",
                "resolve": "RESOLVE",
            }[kind],
            "target": target,
            "claim": event["claim"],
            "evidence": event["evidence"],
            "checklist_item_ids": event["checklist_item_ids"],
            "operation_index": len(claim_ops),
        }
        claim_ops.append(op)
        if kind in {"assert", "supersede"} and event["claim"]:
            claim_id = stable_id("claim", event["claim"])
            for item_id in event["checklist_item_ids"]:
                newly_supported.setdefault(item_id, []).append(claim_id)

    answer = delta["answer_event"]
    current = state["current_candidate_answer"]
    answer_kind = answer["kind"]
    if answer_kind == "set" and current.get("value"):
        answer_op = (
            "SET"
            if _normalized(current.get("value")) == _normalized(answer["value"])
            else "REPLACE"
        )
    elif answer_kind == "replace" and not current.get("value"):
        answer_op = "SET"
    else:
        answer_op = answer_kind.upper()

    active_ids_by_item = {}
    for bucket in ("supported_claims", "tentative_claims"):
        for claim in state.get(bucket, []):
            for item_id in claim.get("checklist_item_ids", []):
                active_ids_by_item.setdefault(item_id, []).append(
                    claim["claim_id"]
                )
    checklist_ops = []
    for event in delta["checklist_events"]:
        support_ids = list(
            dict.fromkeys(
                active_ids_by_item.get(event["id"], [])
                + newly_supported.get(event["id"], [])
            )
        )
        checklist_ops.append(
            {
                "id": event["id"],
                "status": event["status"],
                "evidence": event["evidence"],
                "supporting_claim_ids": support_ids,
            }
        )
    proposal = {
        "schema_version": UPDATE_SCHEMA_VERSION,
        "claim_ops": claim_ops,
        "answer_op": {
            "op": answer_op,
            "value": answer["value"],
            "supported": answer["supported"],
            "evidence": answer["evidence"],
        },
        "checklist_ops": checklist_ops,
    }
    if delta.get("ambiguous"):
        ambiguous_reasons.append("model_marked_ambiguous")
    return proposal, ambiguous_reasons


def apply_delta(state, delta, checklist, step_idx):
    proposal, ambiguous_reasons = delta_to_update(state, delta, checklist)
    state_after, trace = apply_update(state, proposal, checklist, step_idx)
    trace = copy.deepcopy(trace)
    trace["parallel_delta_ambiguous_reasons"] = ambiguous_reasons
    return state_after, trace, proposal, ambiguous_reasons


class JsonCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(identity):
        return hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

    def get(self, key):
        path = self.root / f"{key}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, key, value):
        path = self.root / f"{key}.json"
        temporary = path.with_suffix(f".{threading.get_ident()}.tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)


class DeltaCaller:
    def __init__(
        self,
        *,
        cache,
        model,
        run_judge,
        api_key,
        base_url,
        timeout,
        max_tokens,
        max_retries,
    ):
        self.cache = cache
        self.model = model
        self.run_judge = run_judge
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_tokens = max(int(max_tokens), 1)
        self.max_retries = max(int(max_retries), 0)
        self._local = threading.local()
        self._lock = threading.Lock()
        self.api_attempts = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.failures = 0

    def _client(self):
        client = getattr(self._local, "client", None)
        if client is None:
            from openai import OpenAI

            kwargs = {"api_key": self.api_key, "timeout": self.timeout}
            if self.base_url:
                kwargs["base_url"] = self.base_url
            # Disable the SDK's implicit transport retries. The caller and
            # outer hard-deadline orchestrator own retry/fallback policy.
            kwargs["max_retries"] = 0
            client = OpenAI(**kwargs)
            self._local.client = client
        return client

    def call(self, *, entry, prompt):
        identity = {
            "judge_name": "canonical_parallel_delta",
            "prompt_version": DELTA_PROMPT_VERSION,
            "delta_schema_version": DELTA_SCHEMA_VERSION,
            "model": self.model,
            "task_id": str(entry["task_id"]),
            "path_id": str(entry["path_id"]),
            "step_idx": int(entry["step_idx"]),
            "prompt_sha256": hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest(),
        }
        key = self.cache.key(identity)
        cached = self.cache.get(key)
        if cached is not None:
            with self._lock:
                self.cache_hits += 1
            return {
                "ok": cached["status"] == "ok",
                "cache_hit": True,
                "cache_key": key,
                "parsed": cached.get("parsed"),
                "usage": cached.get("usage", {}),
                "error": cached.get("error"),
                "raw_output": cached.get("raw_output"),
                "latency_seconds": 0.0,
            }
        with self._lock:
            self.cache_misses += 1
        if not self.run_judge:
            return {
                "ok": False,
                "cache_hit": False,
                "cache_key": key,
                "usage": {},
                "error": "cache_miss_and_run_judge_disabled",
                "latency_seconds": 0.0,
            }
        errors = []
        started = time.monotonic()
        for attempt in range(self.max_retries + 1):
            try:
                kwargs = {
                    "model": self.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Extract a compact semantic delta. Return "
                                "exactly one JSON object matching the schema."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens": self.max_tokens,
                }
                kwargs, _, _ = prepare_agent_call_judge_request_kwargs(
                    kwargs, self.model
                )
                with self._lock:
                    self.api_attempts += 1
                response = self._client().chat.completions.create(**kwargs)
                raw = response.choices[0].message.content or ""
                parsed = parse_delta(raw, entry["checklist"])
                usage = getattr(response, "usage", None)
                usage_data = {
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                }
                payload = {
                    "status": "ok",
                    "identity": identity,
                    "parsed": parsed,
                    "raw_output": raw,
                    "usage": usage_data,
                    "attempts": attempt + 1,
                }
                self.cache.put(key, payload)
                return {
                    "ok": True,
                    "cache_hit": False,
                    "cache_key": key,
                    "parsed": parsed,
                    "usage": usage_data,
                    "error": None,
                    "raw_output": raw,
                    "latency_seconds": time.monotonic() - started,
                }
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                if attempt < self.max_retries:
                    time.sleep(min(0.25 * (2**attempt), 1.0))
        payload = {
            "status": "error",
            "identity": identity,
            "error": errors[-1],
            "errors": errors,
            "attempts": self.max_retries + 1,
        }
        self.cache.put(key, payload)
        with self._lock:
            self.failures += 1
        return {
            "ok": False,
            "cache_hit": False,
            "cache_key": key,
            "usage": {},
            "error": errors[-1],
            "latency_seconds": time.monotonic() - started,
        }
