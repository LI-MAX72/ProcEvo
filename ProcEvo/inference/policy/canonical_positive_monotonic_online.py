"""Online adapter for the Canonical gain-preserving v1 candidate.

The v3 Builder state chain is sequential within each path.  Its shadow-only
Edge Judge can run concurrently with the next Builder and with other paths.
"""

from __future__ import annotations

import copy
import concurrent.futures
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from inference.policy.canonical_edge_gain_v3 import (
    BUILDER_V3A,
    apply_update,
    build_builder_prompt,
    initial_state,
)
from inference.policy.canonical_parallel_delta import (
    DELTA_PROMPT_VERSION,
    DeltaCaller,
    JsonCache as DeltaJsonCache,
    apply_delta,
    build_delta_prompt,
)
from inference.policy.canonical_positive_monotonic import (
    GAIN_PRESERVING_MAPPING_VERSION as MAPPING_VERSION,
    POSITIVE_PATH_BUDGET,
    PROCESS_WEIGHT,
    CanonicalPositiveMonotonicBridge,
    inject_monotonic_positive_step_reward,
    map_gain_preserving_positive_path,
)
from inference.policy.edge_gain import build_task_checklist
from inference.policy.verified_progress_credit import (
    VerifiedProgressReducer,
    termination_readiness,
)
from inference.policy import canonical_state_builder_client as builder_api
from inference.policy import edge_judge_client as edge_api


CANDIDATE_NAME = "checklist_canonical_gain_preserving_v1"


def _task_text(task):
    if isinstance(task, dict):
        for key in ("Question", "question", "prompt", "task", "task_text"):
            if task.get(key):
                return str(task[key])
    return str(task or "")


def _usage_total(rows, stage):
    return sum(
        int((row.get(stage) or {}).get("usage", {}).get("total_tokens") or 0)
        for row in rows
        if not (row.get(stage) or {}).get("cache_hit")
    )


class CanonicalPositiveMonotonicOnline:
    """Canonical transition evaluator with parallel-Delta and legacy modes."""

    def __init__(
        self,
        *,
        model,
        api_key,
        base_url,
        cache_root,
        timeout=90.0,
        max_tokens=1200,
        builder_max_tokens=None,
        edge_max_tokens=None,
        delta_max_tokens=448,
        parallel_delta_enabled=False,
        parallel_delta_fallback_enabled=False,
        delta_primary_hard_timeout_sec=40.0,
        delta_fallback_enabled=True,
        delta_fallback_model="gpt-4.1-mini",
        delta_fallback_api_key=None,
        delta_fallback_base_url=None,
        delta_fallback_hard_timeout_sec=30.0,
        delta_request_max_workers=40,
        max_retries=2,
        run_judge=True,
    ):
        root = Path(cache_root)
        builder_max_tokens = max(
            int(
                max_tokens
                if builder_max_tokens is None
                else builder_max_tokens
            ),
            1,
        )
        edge_max_tokens = max(
            int(max_tokens if edge_max_tokens is None else edge_max_tokens),
            1,
        )
        builder_cache = builder_api.JsonCache(root / "builder_v3a")
        self.builder_caller = builder_api.Caller(
            cache=builder_cache,
            model=model,
            run_judge=run_judge,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_tokens=builder_max_tokens,
            max_retries=max(int(max_retries), 0),
        )
        edge_args = SimpleNamespace(
            cache_dir=str(root / "edge_v2"),
            model=model,
            run_judge=run_judge,
            timeout=timeout,
            max_tokens=edge_max_tokens,
            max_retries=max(int(max_retries), 0),
        )
        self.edge_caller = edge_api.Caller(edge_args, api_key, base_url)
        self.delta_caller = DeltaCaller(
            cache=DeltaJsonCache(root / "parallel_delta_v1"),
            model=model,
            run_judge=run_judge,
            api_key=api_key,
            base_url=base_url,
            timeout=delta_primary_hard_timeout_sec,
            max_tokens=delta_max_tokens,
            max_retries=max(int(max_retries), 0),
        )
        self.delta_fallback_caller = None
        if (
            delta_fallback_enabled
            and str(delta_fallback_model or "").strip()
            and str(delta_fallback_model) != str(model)
        ):
            self.delta_fallback_caller = DeltaCaller(
                cache=DeltaJsonCache(root / "parallel_delta_v1_fallback"),
                model=str(delta_fallback_model),
                run_judge=run_judge,
                api_key=(
                    api_key
                    if delta_fallback_api_key is None
                    else delta_fallback_api_key
                ),
                base_url=(
                    base_url
                    if delta_fallback_base_url is None
                    else delta_fallback_base_url
                ),
                timeout=delta_fallback_hard_timeout_sec,
                max_tokens=delta_max_tokens,
                max_retries=0,
            )
        self.model = model
        self.builder_max_tokens = builder_max_tokens
        self.edge_max_tokens = edge_max_tokens
        self.delta_max_tokens = max(int(delta_max_tokens), 1)
        self.parallel_delta_enabled = bool(parallel_delta_enabled)
        self.parallel_delta_fallback_enabled = bool(
            parallel_delta_fallback_enabled
        )
        self.delta_primary_hard_timeout_sec = max(
            float(delta_primary_hard_timeout_sec), 0.01
        )
        self.delta_fallback_enabled = bool(
            delta_fallback_enabled and self.delta_fallback_caller is not None
        )
        self.delta_fallback_model = str(delta_fallback_model or "")
        self.delta_fallback_hard_timeout_sec = max(
            float(delta_fallback_hard_timeout_sec), 0.01
        )
        request_workers = max(int(delta_request_max_workers), 1)
        self._delta_primary_request_executor = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=request_workers,
                thread_name_prefix="canonical_delta_primary_request",
            )
        )
        self._delta_fallback_request_executor = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=request_workers,
                thread_name_prefix="canonical_delta_fallback_request",
            )
        )
        self._delta_shutdown_lock = threading.Lock()
        self._delta_shutdown = False

    @staticmethod
    def _delta_attempt_metadata(result, model, *, hard_timed_out=False):
        result = result if isinstance(result, dict) else {}
        return {
            "model": str(model),
            "ok": bool(result.get("ok")),
            "cache_hit": bool(result.get("cache_hit")),
            "cache_key": result.get("cache_key"),
            "usage": copy.deepcopy(result.get("usage") or {}),
            "error": result.get("error"),
            "latency_seconds": result.get("latency_seconds"),
            "hard_timed_out": bool(hard_timed_out),
        }

    @staticmethod
    def _hard_timeout_delta_result(stage, timeout_sec):
        return {
            "ok": False,
            "cache_hit": False,
            "cache_key": None,
            "parsed": None,
            "usage": {},
            "raw_output": None,
            "error": (
                f"TimeoutError: {stage} exceeded strict "
                f"{float(timeout_sec):g}s wall-clock limit"
            ),
            "latency_seconds": float(timeout_sec),
        }

    def _call_delta_with_hard_deadline(
        self,
        *,
        entry,
        prompt,
        progress_callback=None,
    ):
        """Run primary then fallback with strict, independently bounded walls."""
        started = time.monotonic()
        primary_future = self._delta_primary_request_executor.submit(
            self.delta_caller.call,
            entry=entry,
            prompt=prompt,
        )
        primary_hard_timeout = False
        try:
            primary_result = primary_future.result(
                timeout=self.delta_primary_hard_timeout_sec
            )
        except concurrent.futures.TimeoutError:
            primary_hard_timeout = True
            primary_result = self._hard_timeout_delta_result(
                "primary_delta",
                self.delta_primary_hard_timeout_sec,
            )
            if progress_callback is not None:
                progress_callback(
                    "delta_primary_hard_timeout",
                    {
                        "model": self.model,
                        "hard_timeout_seconds": (
                            self.delta_primary_hard_timeout_sec
                        ),
                    },
                )

            def report_late_primary(completed_future):
                if progress_callback is None:
                    return
                try:
                    late = completed_future.result()
                    progress_callback(
                        "delta_primary_late_complete",
                        {
                            "model": self.model,
                            "ok": bool(late.get("ok")),
                            "cache_hit": bool(late.get("cache_hit")),
                            "usage": copy.deepcopy(late.get("usage") or {}),
                            "error": late.get("error"),
                            "latency_seconds": late.get(
                                "latency_seconds"
                            ),
                            "ignored_for_current_reward": True,
                        },
                    )
                except BaseException as exc:
                    progress_callback(
                        "delta_primary_late_complete",
                        {
                            "model": self.model,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "ignored_for_current_reward": True,
                        },
                    )

            primary_future.add_done_callback(report_late_primary)
        except BaseException as exc:
            primary_result = {
                "ok": False,
                "cache_hit": False,
                "cache_key": None,
                "parsed": None,
                "usage": {},
                "raw_output": None,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_seconds": time.monotonic() - started,
            }

        primary_meta = self._delta_attempt_metadata(
            primary_result,
            self.model,
            hard_timed_out=primary_hard_timeout,
        )
        if primary_result.get("ok"):
            selected = copy.deepcopy(primary_result)
            selected.update(
                {
                    "selected_model": self.model,
                    "fallback_used": False,
                    "fallback_success": False,
                    "fallback_reason": None,
                    "primary_call": primary_meta,
                    "fallback_call": None,
                    "orchestrator_latency_seconds": (
                        time.monotonic() - started
                    ),
                }
            )
            return selected

        if not self.delta_fallback_enabled:
            selected = copy.deepcopy(primary_result)
            selected.update(
                {
                    "selected_model": self.model,
                    "fallback_used": False,
                    "fallback_success": False,
                    "fallback_reason": (
                        "primary_hard_timeout"
                        if primary_hard_timeout
                        else "primary_failure"
                    ),
                    "primary_call": primary_meta,
                    "fallback_call": None,
                    "orchestrator_latency_seconds": (
                        time.monotonic() - started
                    ),
                }
            )
            return selected

        fallback_reason = (
            "primary_hard_timeout"
            if primary_hard_timeout
            else "primary_failure"
        )
        if progress_callback is not None:
            progress_callback(
                "delta_fallback_start",
                {
                    "model": self.delta_fallback_model,
                    "reason": fallback_reason,
                    "hard_timeout_seconds": (
                        self.delta_fallback_hard_timeout_sec
                    ),
                },
            )
        fallback_started = time.monotonic()
        fallback_future = self._delta_fallback_request_executor.submit(
            self.delta_fallback_caller.call,
            entry=entry,
            prompt=prompt,
        )
        fallback_hard_timeout = False
        try:
            fallback_result = fallback_future.result(
                timeout=self.delta_fallback_hard_timeout_sec
            )
        except concurrent.futures.TimeoutError:
            fallback_hard_timeout = True
            fallback_result = self._hard_timeout_delta_result(
                "fallback_delta",
                self.delta_fallback_hard_timeout_sec,
            )
            if progress_callback is not None:
                progress_callback(
                    "delta_fallback_hard_timeout",
                    {
                        "model": self.delta_fallback_model,
                        "hard_timeout_seconds": (
                            self.delta_fallback_hard_timeout_sec
                        ),
                    },
                )

            def report_late_fallback(completed_future):
                if progress_callback is None:
                    return
                try:
                    late = completed_future.result()
                    progress_callback(
                        "delta_fallback_late_complete",
                        {
                            "model": self.delta_fallback_model,
                            "ok": bool(late.get("ok")),
                            "cache_hit": bool(late.get("cache_hit")),
                            "usage": copy.deepcopy(late.get("usage") or {}),
                            "error": late.get("error"),
                            "latency_seconds": late.get(
                                "latency_seconds"
                            ),
                            "ignored_for_current_reward": True,
                        },
                    )
                except BaseException as exc:
                    progress_callback(
                        "delta_fallback_late_complete",
                        {
                            "model": self.delta_fallback_model,
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "ignored_for_current_reward": True,
                        },
                    )

            fallback_future.add_done_callback(report_late_fallback)
        except BaseException as exc:
            fallback_result = {
                "ok": False,
                "cache_hit": False,
                "cache_key": None,
                "parsed": None,
                "usage": {},
                "raw_output": None,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_seconds": time.monotonic() - fallback_started,
            }
        fallback_meta = self._delta_attempt_metadata(
            fallback_result,
            self.delta_fallback_model,
            hard_timed_out=fallback_hard_timeout,
        )
        if progress_callback is not None:
            progress_callback(
                "delta_fallback_complete",
                {
                    **fallback_meta,
                    "elapsed_seconds": time.monotonic() - fallback_started,
                },
            )
        selected = copy.deepcopy(fallback_result)
        selected.update(
            {
                "selected_model": (
                    self.delta_fallback_model
                    if fallback_result.get("ok")
                    else None
                ),
                "fallback_used": True,
                "fallback_success": bool(fallback_result.get("ok")),
                "fallback_reason": fallback_reason,
                "primary_call": primary_meta,
                "fallback_call": fallback_meta,
                "orchestrator_latency_seconds": time.monotonic() - started,
            }
        )
        return selected

    def shutdown(self):
        with self._delta_shutdown_lock:
            if self._delta_shutdown:
                return
            self._delta_shutdown = True
        for executor in (
            self._delta_primary_request_executor,
            self._delta_fallback_request_executor,
        ):
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)

    def evaluate_parallel_delta_step(
        self,
        *,
        task_id,
        path_id,
        task,
        step,
        previous_step=None,
        progress_callback=None,
    ):
        """Extract one state-independent edge delta."""
        started = time.monotonic()
        checklist = build_task_checklist(task)
        entry = {
            "task_id": str(task_id),
            "path_id": str(path_id),
            "step_idx": int(step.get("step_idx", 0)),
            "checklist": checklist,
        }
        prompt = build_delta_prompt(task, checklist, step, previous_step)
        if progress_callback is not None:
            progress_callback("delta_start", {"prompt_characters": len(prompt)})
        result = self._call_delta_with_hard_deadline(
            entry=entry,
            prompt=prompt,
            progress_callback=progress_callback,
        )
        elapsed = time.monotonic() - started
        if progress_callback is not None:
            progress_callback(
                "delta_complete",
                {
                    "ok": bool(result.get("ok")),
                    "cache_hit": bool(result.get("cache_hit")),
                    "elapsed_seconds": elapsed,
                    "error": result.get("error"),
                },
            )
        parsed_delta = copy.deepcopy(result.get("parsed"))
        conservative_noop = False
        action_name = str(
            step.get("executed_action_name")
            or step.get("workflow_executed_action_name")
            or step.get("action")
            or ""
        ).strip().lower()
        if (
            result.get("ok")
            and parsed_delta
            and action_name in {"reflect"}
            and not (
                (parsed_delta.get("answer_event") or {}).get("supported")
            )
        ):
            # Stateless extraction tends to over-credit meta-level plans as
            # checklist progress. They remain in probes but are a local no-op
            # unless they contain a supported answer.
            parsed_delta["claim_events"] = []
            parsed_delta["checklist_events"] = []
            parsed_delta["answer_event"] = {
                "kind": "keep",
                "value": None,
                "supported": False,
                "evidence": None,
            }
            parsed_delta["ambiguous"] = False
            conservative_noop = True
        return {
            "complete": bool(result.get("ok")),
            "task_id": str(task_id),
            "runtime_path_id": str(path_id),
            "step_idx": int(step.get("step_idx", 0)),
            "step_uid": step.get("step_uid"),
            "action": (
                step.get("executed_action_name")
                or step.get("workflow_executed_action_name")
                or step.get("action")
                or "unknown"
            ),
            "agent_output": (
                step.get("raw_agent_output_text")
                or step.get("agent_output_text")
                or ""
            ),
            "step_snapshot": copy.deepcopy(step),
            "delta": parsed_delta,
            "delta_call": {
                "ok": bool(result.get("ok")),
                "cache_hit": bool(result.get("cache_hit")),
                "cache_key": result.get("cache_key"),
                "usage": result.get("usage", {}),
                "error": result.get("error"),
                "raw_output": result.get("raw_output"),
                "prompt_version": DELTA_PROMPT_VERSION,
                "prompt_characters": len(prompt),
                "latency_seconds": result.get("latency_seconds", elapsed),
                "conservative_meta_action_noop": conservative_noop,
                "selected_model": result.get("selected_model"),
                "fallback_used": bool(result.get("fallback_used")),
                "fallback_success": bool(result.get("fallback_success")),
                "fallback_reason": result.get("fallback_reason"),
                "primary_call": copy.deepcopy(result.get("primary_call")),
                "fallback_call": copy.deepcopy(result.get("fallback_call")),
                "primary_hard_timeout_seconds": (
                    self.delta_primary_hard_timeout_sec
                ),
                "fallback_hard_timeout_seconds": (
                    self.delta_fallback_hard_timeout_sec
                ),
                "orchestrator_latency_seconds": result.get(
                    "orchestrator_latency_seconds"
                ),
            },
            "error": (
                None
                if result.get("ok")
                else {
                    "stage": "parallel_delta",
                    "message": result.get("error"),
                }
            ),
        }

    def reduce_parallel_delta_path(
        self,
        *,
        task_id,
        path_id,
        task,
        delta_results,
    ):
        """Reduce independently extracted deltas in order, with rare fallback."""
        checklist = build_task_checklist(task)
        state = initial_state(checklist)
        bridge = CanonicalPositiveMonotonicBridge(state)
        verified_reducer = VerifiedProgressReducer(checklist)
        reduced = []
        fallback_count = 0
        for ordinal, delta_result in enumerate(delta_results):
            step = delta_result.get("step_snapshot") or {}
            step_idx = int(delta_result.get("step_idx", ordinal))
            state_before = state
            ambiguous_reasons = []
            proposal = None
            if delta_result.get("complete") and delta_result.get("delta"):
                state_after, trace, proposal, ambiguous_reasons = apply_delta(
                    state_before,
                    delta_result["delta"],
                    checklist,
                    step_idx,
                )
            else:
                ambiguous_reasons = [
                    "delta_call_failed:"
                    + str((delta_result.get("error") or {}).get("message"))
                ]
                state_after = None
                trace = None

            fallback_call = None
            if ambiguous_reasons and self.parallel_delta_fallback_enabled:
                entry = {
                    "task_id": str(task_id),
                    "path_id": str(path_id),
                    "step_idx": step_idx,
                    "task": _task_text(task),
                    "checklist": checklist,
                    "action": (
                        step.get("executed_action_name")
                        or step.get("workflow_executed_action_name")
                        or step.get("action")
                        or "unknown"
                    ),
                    "latest_output": (
                        step.get("raw_agent_output_text")
                        or step.get("agent_output_text")
                        or ""
                    ),
                }
                prompt = build_builder_prompt(
                    entry["task"],
                    checklist,
                    state_before,
                    action=entry["action"],
                    agent_output=entry["latest_output"],
                    prompt_version=BUILDER_V3A,
                )
                builder_result = self.builder_caller.call(
                    entry=entry,
                    prompt_version=BUILDER_V3A,
                    prompt=prompt,
                )
                fallback_call = {
                    "ok": bool(builder_result.get("ok")),
                    "cache_hit": bool(builder_result.get("cache_hit")),
                    "cache_key": builder_result.get("cache_key"),
                    "usage": builder_result.get("usage", {}),
                    "error": builder_result.get("error"),
                    "reasons": ambiguous_reasons,
                }
                if not builder_result.get("ok"):
                    return {
                        "complete": False,
                        "path_id": str(path_id),
                        "error": {
                            "stage": "parallel_delta_fallback",
                            "step_idx": step_idx,
                            "message": builder_result.get("error"),
                        },
                    }
                proposal = builder_result["parsed"]
                state_after, trace = apply_update(
                    state_before, proposal, checklist, step_idx
                )
                fallback_count += 1
            elif state_after is None:
                proposal = {
                    "schema_version": "canonical_state_update_v3",
                    "claim_ops": [],
                    "answer_op": {
                        "op": "KEEP",
                        "value": None,
                        "supported": False,
                        "evidence": None,
                    },
                    "checklist_ops": [],
                }
                state_after, trace = apply_update(
                    state_before, proposal, checklist, step_idx
                )
                ambiguous_reasons.append(
                    "failed_delta_conservative_noop"
                )

            shadow = {
                "status": "deferred_offline",
                "stage": "edge_judge",
                "reason": "online_edge_shadow_disabled",
                "reward_effect": "none",
            }
            transition = bridge.advance(
                state_after,
                reducer_trace=trace,
                edge_judge_shadow=shadow,
            )
            verified_transition = verified_reducer.advance(
                delta_result.get("delta") or {},
                step_idx=step_idx,
                source_edge_id=step.get("step_uid")
                or f"{path_id}:{step_idx}",
                tool_provenance=step.get("tool_provenance"),
            )
            reduced.append(
                {
                    **copy.deepcopy(delta_result),
                    "complete": True,
                    "state_after": copy.deepcopy(state_after),
                    "train_reward_state_after": copy.deepcopy(
                        transition.train_reward_state_after
                    ),
                    "train_phi_after": transition.train_phi_after,
                    "transition": transition.as_dict(),
                    "verified_transition": verified_transition.as_dict(),
                    "termination_readiness_after": termination_readiness(
                        verified_transition.state_after
                    ),
                    "builder_update": proposal,
                    "builder_call": fallback_call,
                    "parallel_delta": copy.deepcopy(delta_result.get("delta")),
                    "parallel_delta_call": copy.deepcopy(
                        delta_result.get("delta_call")
                    ),
                    "parallel_delta_ambiguous_reasons": ambiguous_reasons,
                    "parallel_delta_fallback_used": fallback_call is not None,
                    "edge_judge_shadow": {
                        "ok": False,
                        "skipped": True,
                        "deferred_offline": True,
                        "cache_hit": False,
                        "cache_key": None,
                        "usage": {},
                        "error": None,
                        "failure_kind": None,
                        "shadow": shadow,
                    },
                }
            )
            state = state_after
        return {
            "complete": True,
            "path_id": str(path_id),
            "results": reduced,
            "fallback_count": fallback_count,
        }

    def evaluate_step(
        self,
        *,
        task_id,
        path_id,
        task,
        step,
        predecessor=None,
        progress_callback=None,
    ):
        """Evaluate one edge synchronously for tests and offline callers."""
        state_result = self.evaluate_state_step(
            task_id=task_id,
            path_id=path_id,
            task=task,
            step=step,
            predecessor=predecessor,
            progress_callback=progress_callback,
        )
        if not state_result.get("complete"):
            return state_result
        return self.evaluate_edge_shadow(
            state_result,
            progress_callback=progress_callback,
        )

    def evaluate_state_step(
        self,
        *,
        task_id,
        path_id,
        task,
        step,
        predecessor=None,
        progress_callback=None,
    ):
        """Run the causally ordered Builder portion of one transition."""
        started = time.monotonic()

        def emit_progress(stage, **payload):
            if progress_callback is None:
                return
            try:
                progress_callback(stage, payload)
            except Exception:
                # Probe emission must never change the frozen evaluation result.
                pass

        checklist = build_task_checklist(task)
        if predecessor is not None and not predecessor.get("complete"):
            return {
                "complete": False,
                "path_id": str(path_id),
                "step_idx": step.get("step_idx"),
                "error": {
                    "stage": "predecessor",
                    "message": predecessor.get("error"),
                },
            }
        if predecessor is None:
            state_before = initial_state(checklist)
            bridge = CanonicalPositiveMonotonicBridge(state_before)
        else:
            state_before = copy.deepcopy(predecessor["state_after"])
            bridge = CanonicalPositiveMonotonicBridge(state_before)
            bridge.train_reward_state = copy.deepcopy(
                predecessor["train_reward_state_after"]
            )
            bridge.train_phi = float(predecessor["train_phi_after"])

        step_idx = int(step.get("step_idx", 0))
        entry = {
            "task_id": str(task_id),
            "path_id": str(path_id),
            "step_idx": step_idx,
            "task": _task_text(task),
            "checklist": checklist,
            "action": (
                step.get("executed_action_name")
                or step.get("workflow_executed_action_name")
                or step.get("action")
                or "unknown"
            ),
            "latest_output": (
                step.get("raw_agent_output_text")
                or step.get("agent_output_text")
                or ""
            ),
        }
        builder_prompt = build_builder_prompt(
            entry["task"],
            checklist,
            state_before,
            action=entry["action"],
            agent_output=entry["latest_output"],
            prompt_version=BUILDER_V3A,
        )
        builder_started = time.monotonic()
        emit_progress("builder_start")
        builder_result = self.builder_caller.call(
            entry=entry,
            prompt_version=BUILDER_V3A,
            prompt=builder_prompt,
        )
        emit_progress(
            "builder_complete",
            ok=bool(builder_result.get("ok")),
            cache_hit=bool(builder_result.get("cache_hit")),
            elapsed_seconds=time.monotonic() - builder_started,
            error=builder_result.get("error"),
        )
        if not builder_result["ok"]:
            return {
                "complete": False,
                "path_id": str(path_id),
                "step_idx": step_idx,
                "error": {
                    "stage": "builder",
                    "message": builder_result.get("error"),
                },
            }
        state_after, reducer_trace = apply_update(
            state_before,
            builder_result["parsed"],
            checklist,
            step_idx,
        )
        transition = bridge.advance(
            state_after,
            reducer_trace=reducer_trace,
            edge_judge_shadow=None,
        )
        state_latency = time.monotonic() - started
        return {
            "complete": True,
            "task_id": str(task_id),
            "runtime_path_id": str(path_id),
            "step_idx": step_idx,
            "step_uid": step.get("step_uid"),
            "action": entry["action"],
            "agent_output": entry["latest_output"],
            "state_after": copy.deepcopy(state_after),
            "train_reward_state_after": copy.deepcopy(
                transition.train_reward_state_after
            ),
            "train_phi_after": transition.train_phi_after,
            "transition": transition.as_dict(),
            "builder_update": builder_result["parsed"],
            "builder_call": {
                "cache_hit": builder_result["cache_hit"],
                "cache_key": builder_result["cache_key"],
                "usage": builder_result.get("usage", {}),
            },
            "_edge_context": {
                "entry": entry,
                "state_before": copy.deepcopy(state_before),
                "state_after": copy.deepcopy(state_after),
            },
            "state_latency_seconds": state_latency,
            "latency_seconds": state_latency,
        }

    def evaluate_edge_shadow(
        self,
        state_result,
        *,
        progress_callback=None,
    ):
        """Run the shadow-only Edge Judge independently of the state chain."""
        result = copy.deepcopy(state_result)
        context = result.pop("_edge_context")
        entry = context["entry"]
        states = {
            "state_before": context["state_before"],
            "state_after": context["state_after"],
        }

        def emit_progress(stage, **payload):
            if progress_callback is None:
                return
            try:
                progress_callback(stage, payload)
            except Exception:
                # Probe emission must never change the frozen evaluation result.
                pass

        edge_prompt = edge_api.build_prompt(entry, states)
        edge_started = time.monotonic()
        emit_progress("edge_start")
        edge_result = self.edge_caller.call(
            entry,
            states,
            edge_prompt,
        )
        edge_elapsed = time.monotonic() - edge_started
        emit_progress(
            "edge_complete",
            ok=bool(edge_result.get("ok")),
            cache_hit=bool(edge_result.get("cache_hit")),
            elapsed_seconds=edge_elapsed,
            error=edge_result.get("error"),
        )
        edge_error = str(edge_result.get("error") or "")
        edge_failure_kind = (
            None
            if edge_result["ok"]
            else (
                "parse_validation"
                if edge_error.startswith(("ValueError:", "JSONDecodeError:"))
                else "transport_or_api"
            )
        )
        edge_shadow = (
            edge_result["parsed"]
            if edge_result["ok"]
            else {
                "status": "invalid_shadow",
                "stage": "edge_judge",
                "error": edge_result.get("error", "unknown_error"),
                "cache_hit": bool(edge_result.get("cache_hit")),
                "cache_key": edge_result.get("cache_key"),
                "failure_kind": edge_failure_kind,
                "reward_effect": "none",
            }
        )
        result["transition"]["edge_judge_shadow"] = copy.deepcopy(edge_shadow)
        result["edge_judge_shadow"] = {
            "ok": bool(edge_result["ok"]),
            "cache_hit": edge_result["cache_hit"],
            "cache_key": edge_result["cache_key"],
            "usage": edge_result.get("usage", {}),
            "error": edge_result.get("error"),
            "failure_kind": edge_failure_kind,
            "shadow": edge_shadow,
        }
        result["edge_latency_seconds"] = edge_elapsed
        result["latency_seconds"] = (
            float(result.get("state_latency_seconds") or 0.0) + edge_elapsed
        )
        return result

    def evaluate_path(self, *, task_id, path_id, task, trajectory):
        """Evaluate and atomically inject one complete trajectory."""
        started = time.monotonic()
        checklist = build_task_checklist(task)
        state = initial_state(checklist)
        bridge = CanonicalPositiveMonotonicBridge(state)
        transitions = []
        rows = []

        for ordinal, step in enumerate(trajectory):
            step_idx = int(step.get("step_idx", ordinal))
            entry = {
                "task_id": str(task_id),
                "path_id": str(path_id),
                "step_idx": step_idx,
                "task": _task_text(task),
                "checklist": checklist,
                "action": (
                    step.get("executed_action_name")
                    or step.get("workflow_executed_action_name")
                    or step.get("action")
                    or "unknown"
                ),
                "latest_output": (
                    step.get("raw_agent_output_text")
                    or step.get("agent_output_text")
                    or ""
                ),
            }
            state_before = state
            builder_prompt = build_builder_prompt(
                entry["task"],
                checklist,
                state_before,
                action=entry["action"],
                agent_output=entry["latest_output"],
                prompt_version=BUILDER_V3A,
            )
            builder_result = self.builder_caller.call(
                entry=entry,
                prompt_version=BUILDER_V3A,
                prompt=builder_prompt,
            )
            if not builder_result["ok"]:
                return self._failure(
                    path_id, ordinal, "builder", builder_result, rows, started
                )

            state_after, reducer_trace = apply_update(
                state_before,
                builder_result["parsed"],
                checklist,
                step_idx,
            )
            edge_prompt = edge_api.build_prompt(
                entry,
                {"state_before": state_before, "state_after": state_after},
            )
            edge_result = self.edge_caller.call(
                entry,
                {"state_before": state_before, "state_after": state_after},
                edge_prompt,
            )
            edge_error = str(edge_result.get("error") or "")
            edge_failure_kind = (
                None
                if edge_result["ok"]
                else (
                    "parse_validation"
                    if edge_error.startswith(("ValueError:", "JSONDecodeError:"))
                    else "transport_or_api"
                )
            )
            edge_shadow = (
                edge_result["parsed"]
                if edge_result["ok"]
                else {
                    "status": "invalid_shadow",
                    "stage": "edge_judge",
                    "error": edge_result.get("error", "unknown_error"),
                    "cache_hit": bool(edge_result.get("cache_hit")),
                    "cache_key": edge_result.get("cache_key"),
                    "failure_kind": edge_failure_kind,
                    "reward_effect": "none",
                }
            )

            transition = bridge.advance(
                state_after,
                reducer_trace=reducer_trace,
                edge_judge_shadow=edge_shadow,
            )
            transitions.append(transition)
            rows.append(
                {
                    "step_idx": step_idx,
                    "action": entry["action"],
                    "agent_output": entry["latest_output"],
                    "builder_update": builder_result["parsed"],
                    "builder": {
                        "cache_hit": builder_result["cache_hit"],
                        "cache_key": builder_result["cache_key"],
                        "usage": builder_result.get("usage", {}),
                    },
                    "edge": {
                        "ok": bool(edge_result["ok"]),
                        "cache_hit": edge_result["cache_hit"],
                        "cache_key": edge_result["cache_key"],
                        "usage": edge_result.get("usage", {}),
                        "error": edge_result.get("error"),
                        "failure_kind": edge_failure_kind,
                        "shadow": edge_shadow,
                    },
                }
            )
            state = state_after

        mapped = map_gain_preserving_positive_path(
            transitions,
            positive_path_budget=POSITIVE_PATH_BUDGET,
            process_weight=PROCESS_WEIGHT,
            apply_to_ppo=True,
        )
        # Injection is deliberately delayed until both frozen calls succeeded
        # for every edge, so a partial API failure cannot partially shape a path.
        for step, transition, reward in zip(trajectory, transitions, mapped):
            baseline = float(step.get("reward", step.get("step_reward", 0.0)))
            step.setdefault("reward_without_process", baseline)
            step["canonical_positive_monotonic_transition"] = transition.as_dict()
            step["canonical_positive_monotonic_mapping"] = dict(reward)
            inject_monotonic_positive_step_reward(step, reward)
            step["final_reward_after_shaping"] = step["reward"]
            step["judge_process_reward_added_to_step_reward"] = reward[
                "added_to_step_reward"
            ]
            step["agent_call_judge_reward_mapping_version"] = MAPPING_VERSION

        process_l1 = sum(item["added_to_step_reward"] for item in mapped)
        edge_probe_records = []
        for step, row, transition, reward in zip(
            trajectory,
            rows,
            transitions,
            mapped,
        ):
            edge_probe_records.append(
                {
                    "task_id": str(task_id),
                    "path_id": str(path_id),
                    "step_idx": row["step_idx"],
                    "action": row["action"],
                    "agent_output": row["agent_output"],
                    "builder_update": row["builder_update"],
                    "builder_call": row["builder"],
                    "edge_judge_shadow": row["edge"],
                    "transition": transition.as_dict(),
                    "mapping": dict(reward),
                    "reward_without_process": step.get(
                        "reward_without_process"
                    ),
                    "reward_with_process": step.get("reward"),
                    "raw_outcome_reward": step.get("raw_reward"),
                    "done": bool(step.get("done", False)),
                }
            )
        return {
            "complete": True,
            "path_id": str(path_id),
            "num_edges": len(mapped),
            "positive_edges": sum(
                item["added_to_step_reward"] > 0.0 for item in mapped
            ),
            "process_l1": process_l1,
            "budget_violation": process_l1 > POSITIVE_PATH_BUDGET * PROCESS_WEIGHT + 1e-12,
            "edge_shadow_parse_failures": sum(
                row["edge"]["failure_kind"] == "parse_validation"
                for row in rows
            ),
            "edge_shadow_transport_failures": sum(
                row["edge"]["failure_kind"] == "transport_or_api"
                for row in rows
            ),
            "builder_cache_hits": sum(row["builder"]["cache_hit"] for row in rows),
            "edge_cache_hits": sum(row["edge"]["cache_hit"] for row in rows),
            "new_builder_tokens": _usage_total(rows, "builder"),
            "new_edge_tokens": _usage_total(rows, "edge"),
            "edge_probe_records": edge_probe_records,
            "latency_seconds": time.monotonic() - started,
            "error": None,
        }

    @staticmethod
    def _failure(path_id, step_idx, stage, result, rows, started):
        return {
            "complete": False,
            "path_id": str(path_id),
            "num_edges": len(rows),
            "positive_edges": 0,
            "process_l1": 0.0,
            "budget_violation": False,
            "edge_shadow_parse_failures": sum(
                row["edge"].get("failure_kind") == "parse_validation"
                for row in rows
            ),
            "edge_shadow_transport_failures": sum(
                row["edge"].get("failure_kind") == "transport_or_api"
                for row in rows
            ),
            "builder_cache_hits": sum(row["builder"]["cache_hit"] for row in rows),
            "edge_cache_hits": sum(row["edge"]["cache_hit"] for row in rows),
            "new_builder_tokens": _usage_total(rows, "builder"),
            "new_edge_tokens": _usage_total(rows, "edge"),
            "edge_probe_records": [],
            "latency_seconds": time.monotonic() - started,
            "error": {
                "stage": stage,
                "step_idx": step_idx,
                "message": result.get("error", "unknown_error"),
            },
        }
