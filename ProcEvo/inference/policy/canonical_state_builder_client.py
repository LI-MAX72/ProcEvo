"""Cached API client used by ProcEvo's canonical-state builder."""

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
    BUILDER_V3A,
    BUILDER_V3B,
    POTENTIAL_VERSION,
    STATE_SCHEMA_VERSION,
    UPDATE_SCHEMA_VERSION,
    apply_update,
    build_builder_prompt,
    builder_detected_regression,
    cache_identity,
    edge_diagnostics,
    parse_update,
    seed_state,
)

class JsonCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, identity):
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
            json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
        )
        os.replace(temporary, path)


class Caller:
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
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._local = threading.local()
        self._lock = threading.Lock()
        self.api_attempts = 0
        self.uncached_successes = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.failures = 0

    def _client(self):
        client = getattr(self._local, "client", None)
        if client is not None:
            return client
        from openai import OpenAI

        kwargs = {"api_key": self.api_key, "timeout": self.timeout}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        client = OpenAI(**kwargs)
        self._local.client = client
        return client

    def call(self, *, entry, prompt_version, prompt):
        identity = cache_identity(
            judge_name="canonical_state_builder_v3",
            prompt_version=prompt_version,
            model=self.model,
            task_id=entry["task_id"],
            path_id=entry["path_id"],
            step_idx=entry["step_idx"],
            prompt=prompt,
        )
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
            }
        with self._lock:
            self.cache_misses += 1
        if not self.run_judge:
            return {
                "ok": False,
                "cache_hit": False,
                "cache_key": key,
                "error": "cache_miss_and_run_judge_disabled",
                "usage": {},
            }
        messages = [
            {
                "role": "system",
                "content": (
                    "You maintain a compact authoritative task state. Return "
                    "exactly one JSON object matching the requested schema."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        errors = []
        for attempt in range(self.max_retries + 1):
            try:
                client = self._client()
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": self.max_tokens,
                }
                kwargs, _, _ = prepare_agent_call_judge_request_kwargs(
                    kwargs, self.model
                )
                with self._lock:
                    self.api_attempts += 1
                response = client.chat.completions.create(**kwargs)
                raw = response.choices[0].message.content or ""
                parsed = parse_update(raw, entry["checklist"])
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
                with self._lock:
                    self.uncached_successes += 1
                return {
                    "ok": True,
                    "cache_hit": False,
                    "cache_key": key,
                    "parsed": parsed,
                    "usage": usage_data,
                }
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                if attempt < self.max_retries:
                    time.sleep(min(0.25 * (2**attempt), 1.0))
        with self._lock:
            self.failures += 1
        payload = {
            "status": "error",
            "identity": identity,
            "error": errors[-1],
            "errors": errors,
            "attempts": self.max_retries + 1,
        }
        self.cache.put(key, payload)
        return {
            "ok": False,
            "cache_hit": False,
            "cache_key": key,
            "error": errors[-1],
            "usage": {},
        }
