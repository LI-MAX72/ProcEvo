"""Cached API client used by ProcEvo's pairwise edge judge."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

from inference.policy.agent_call_judge_utils import (  # noqa: E402
    prepare_agent_call_judge_request_kwargs,
)
from inference.policy.canonical_edge_gain_v3 import (  # noqa: E402
    POTENTIAL_VERSION,
    STATE_SCHEMA_VERSION,
    compact_text,
)
from inference.policy.edge_gain import (  # noqa: E402
    STATUS_VALUES,
    normalize_task_checklist,
)

PROMPT = REPO_ROOT / "prompts/edge_gain_pairwise_v2.txt"
PROMPT_VERSION = "edge_gain_pairwise_v2"


def extract_object(raw):
    if isinstance(raw, dict):
        return raw
    decoder = json.JSONDecoder()
    text = str(raw or "")
    found = []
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
            found.append(value)
        cursor = max(end, start + 1)
    if len(found) != 1:
        raise ValueError(f"expected one JSON object, found {len(found)}")
    return found[0]


def parse_response(raw, checklist, before, after):
    parsed = extract_object(raw)
    if parsed.get("schema_version") != "edge_gain_v2":
        raise ValueError("Edge Judge schema must be edge_gain_v2")
    expected = [item["item_id"] for item in normalize_task_checklist(checklist)]
    before_status = {
        item["item_id"]: item["status"] for item in before["checklist_items"]
    }
    after_status = {
        item["item_id"]: item["status"] for item in after["checklist_items"]
    }
    changes = parsed.get("checklist_changes")
    if not isinstance(changes, list) or len(changes) != len(expected):
        raise ValueError("Edge Judge must return every checklist item")
    seen = set()
    for change in changes:
        item_id = str(change.get("item_id") or "")
        if item_id not in before_status or item_id in seen:
            raise ValueError("unknown or duplicate checklist item")
        if change.get("before_status") != before_status[item_id]:
            raise ValueError("before status differs from authoritative state")
        if change.get("after_status") != after_status[item_id]:
            raise ValueError("after status differs from authoritative state")
        delta = (
            STATUS_VALUES[after_status[item_id]]
            - STATUS_VALUES[before_status[item_id]]
        )
        expected_change = (
            "progress"
            if delta > 0
            else "regression"
            if delta < 0
            else "unchanged"
        )
        if change.get("change") != expected_change:
            raise ValueError("change direction differs from authoritative state")
        seen.add(item_id)
    if set(seen) != set(expected):
        raise ValueError("checklist ids differ")
    if parsed.get("regression") not in {"none", "minor", "major"}:
        raise ValueError("invalid regression label")
    if parsed.get("edge_verdict") not in {
        "beneficial",
        "neutral",
        "harmful",
        "uncertain",
    }:
        raise ValueError("invalid edge verdict")
    return parsed


def build_prompt(entry, row):
    template = PROMPT.read_text()
    values = {
        "task_id": entry["task_id"],
        "path_id": entry["path_id"],
        "step_idx": entry["step_idx"],
        "task": compact_text(entry["task"], 4000),
        "checklist": json.dumps(
            normalize_task_checklist(entry["checklist"]),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
        "state_before": json.dumps(
            row["state_before"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
        "action": compact_text(entry["action"], 120),
        "agent_output": compact_text(entry["latest_output"], 2400),
        "state_after": json.dumps(
            row["state_after"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ),
        "raw_history_excerpt": '{"used":false,"snippets":[]}',
    }
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


class Cache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, value):
        return hashlib.sha256(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

    def get(self, key):
        path = self.root / f"{key}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def put(self, key, value):
        path = self.root / f"{key}.json"
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n")
        os.replace(tmp, path)


class Caller:
    def __init__(self, args, api_key, base_url):
        self.args = args
        self.api_key = api_key
        self.base_url = base_url
        self.cache = Cache(REPO_ROOT / args.cache_dir)
        self.local = threading.local()
        self.lock = threading.Lock()
        self.api_attempts = 0
        self.successes = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.failures = 0

    def client(self):
        client = getattr(self.local, "client", None)
        if client is not None:
            return client
        from openai import OpenAI

        kwargs = {"api_key": self.api_key, "timeout": self.args.timeout}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        client = OpenAI(**kwargs)
        self.local.client = client
        return client

    def call(self, entry, row, prompt):
        identity = {
            "judge_name": "checklist_edge_gain_pairwise_v2",
            "prompt_version": PROMPT_VERSION,
            "state_schema_version": STATE_SCHEMA_VERSION,
            "potential_version": POTENTIAL_VERSION,
            "model": self.args.model,
            "task_id": entry["task_id"],
            "path_id": entry["path_id"],
            "step_idx": entry["step_idx"],
            "input_hash": hashlib.sha256(prompt.encode()).hexdigest(),
        }
        key = self.cache.key(identity)
        cached = self.cache.get(key)
        if cached:
            with self.lock:
                self.cache_hits += 1
            return {
                "ok": cached["status"] == "ok",
                "cache_hit": True,
                "cache_key": key,
                "parsed": cached.get("parsed"),
                "usage": cached.get("usage", {}),
                "error": cached.get("error"),
            }
        with self.lock:
            self.cache_misses += 1
        if not self.args.run_judge:
            return {
                "ok": False,
                "cache_hit": False,
                "cache_key": key,
                "usage": {},
                "error": "cache_miss_and_run_judge_disabled",
            }
        errors = []
        for attempt in range(self.args.max_retries + 1):
            try:
                client = self.client()
                kwargs = {
                    "model": self.args.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Evaluate only the authoritative state "
                                "transition and return one strict JSON object."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "max_tokens": self.args.max_tokens,
                }
                kwargs, _, _ = prepare_agent_call_judge_request_kwargs(
                    kwargs, self.args.model
                )
                with self.lock:
                    self.api_attempts += 1
                response = client.chat.completions.create(**kwargs)
                raw = response.choices[0].message.content or ""
                parsed = parse_response(
                    raw, entry["checklist"], row["state_before"], row["state_after"]
                )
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
                with self.lock:
                    self.successes += 1
                return {
                    "ok": True,
                    "cache_hit": False,
                    "cache_key": key,
                    "parsed": parsed,
                    "usage": usage_data,
                }
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                if attempt < self.args.max_retries:
                    time.sleep(min(0.25 * 2**attempt, 1.0))
        with self.lock:
            self.failures += 1
        payload = {
            "status": "error",
            "identity": identity,
            "error": errors[-1],
            "errors": errors,
        }
        self.cache.put(key, payload)
        return {
            "ok": False,
            "cache_hit": False,
            "cache_key": key,
            "usage": {},
            "error": errors[-1],
        }
