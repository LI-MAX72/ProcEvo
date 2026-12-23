import time

from inference.policy.canonical_positive_monotonic_online import (
    CanonicalPositiveMonotonicOnline,
)


class _BuilderStub:
    def __init__(self):
        self.calls = 0

    def call(self, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            proposal = {
                "schema_version": "canonical_state_update_v3",
                "claim_ops": [],
                "answer_op": {
                    "op": "SET",
                    "value": "42",
                    "supported": True,
                    "evidence": "computed result",
                },
                "checklist_ops": [
                    {
                        "id": "task_answer",
                        "status": "partial",
                        "evidence": "candidate answer exists",
                        "supporting_claim_ids": [],
                    },
                    {
                        "id": "answer_support",
                        "status": "partial",
                        "evidence": "computed result",
                        "supporting_claim_ids": [],
                    }
                ],
            }
        else:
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
        return {
            "ok": True,
            "cache_hit": False,
            "cache_key": f"builder-{self.calls}",
            "usage": {"total_tokens": 10},
            "parsed": proposal,
        }


class _EdgeStub:
    def __init__(self):
        self.calls = 0

    def call(self, *_args):
        self.calls += 1
        return {
            "ok": True,
            "cache_hit": False,
            "cache_key": f"edge-{self.calls}",
            "usage": {"total_tokens": 5},
            "parsed": {"schema_version": "edge_gain_v2"},
        }


class _InvalidEdgeShadowStub(_EdgeStub):
    def call(self, *_args):
        self.calls += 1
        return {
            "ok": False,
            "cache_hit": True,
            "cache_key": f"invalid-edge-{self.calls}",
            "usage": {},
            "error": "ValueError: change direction differs from authoritative state",
        }


class _DeltaStub:
    def __init__(self, parsed=None, ok=True):
        self.parsed = parsed
        self.ok = ok

    def call(self, **_kwargs):
        return {
            "ok": self.ok,
            "cache_hit": False,
            "cache_key": "delta",
            "usage": {"total_tokens": 12},
            "parsed": self.parsed,
            "error": None if self.ok else "temporary API failure",
            "latency_seconds": 0.01,
            "raw_output": "{}",
        }


class _SlowDeltaStub(_DeltaStub):
    def __init__(self, delay, parsed=None, ok=True):
        super().__init__(parsed=parsed, ok=ok)
        self.delay = delay

    def call(self, **kwargs):
        time.sleep(self.delay)
        return super().call(**kwargs)


def _runtime(tmp_path, edge_caller=None):
    runtime = CanonicalPositiveMonotonicOnline(
        model="test",
        api_key="unused",
        base_url="",
        cache_root=tmp_path,
        run_judge=False,
    )
    runtime.builder_caller = _BuilderStub()
    runtime.edge_caller = edge_caller or _EdgeStub()
    return runtime


def test_path_is_sequential_and_reward_is_injected_once(tmp_path):
    runtime = _runtime(tmp_path)
    trajectory = [
        {
            "step_idx": 0,
            "executed_action_name": "reasoning",
            "agent_output_text": "The answer is 42.",
            "step_reward": 0.1,
            "reward": 1.1,
        },
        {
            "step_idx": 1,
            "executed_action_name": "reasoning",
            "agent_output_text": "The answer is still 42.",
            "step_reward": 0.2,
            "reward": 0.2,
        },
    ]

    result = runtime.evaluate_path(
        task_id="task",
        path_id="path",
        task={"Question": "Compute the answer."},
        trajectory=trajectory,
    )

    assert result["complete"]
    assert runtime.builder_caller.calls == 2
    assert runtime.edge_caller.calls == 2
    assert result["positive_edges"] == 1
    assert result["process_l1"] <= 0.0006 + 1e-12
    assert trajectory[0]["reward_without_process"] == 1.1
    assert trajectory[0]["reward"] > trajectory[0]["reward_without_process"]
    assert trajectory[1]["reward"] == trajectory[1]["reward_without_process"]


def test_invalid_edge_shadow_is_recorded_without_blocking_reward(tmp_path):
    runtime = _runtime(tmp_path, _InvalidEdgeShadowStub())
    trajectory = [
        {
            "step_idx": 0,
            "executed_action_name": "reasoning",
            "agent_output_text": "The answer is 42.",
            "reward": 1.0,
        }
    ]

    result = runtime.evaluate_path(
        task_id="task",
        path_id="path",
        task={"Question": "Compute the answer."},
        trajectory=trajectory,
    )

    assert result["complete"]
    assert result["edge_shadow_parse_failures"] == 1
    assert result["edge_shadow_transport_failures"] == 0
    assert result["positive_edges"] == 1
    shadow = trajectory[0]["canonical_positive_monotonic_transition"][
        "edge_judge_shadow"
    ]
    assert shadow["status"] == "invalid_shadow"
    assert shadow["failure_kind"] == "parse_validation"
    assert shadow["reward_effect"] == "none"
    assert trajectory[0]["reward"] > trajectory[0]["reward_without_process"]


def test_step_pipeline_carries_authoritative_state_forward(tmp_path):
    runtime = _runtime(tmp_path)
    task = {"Question": "Compute the answer."}
    first = runtime.evaluate_step(
        task_id="task",
        path_id="path",
        task=task,
        step={
            "step_idx": 0,
            "step_uid": "step-0",
            "executed_action_name": "reasoning",
            "agent_output_text": "The answer is 42.",
        },
    )
    second = runtime.evaluate_step(
        task_id="task",
        path_id="path",
        task=task,
        step={
            "step_idx": 1,
            "step_uid": "step-1",
            "executed_action_name": "reasoning",
            "agent_output_text": "The answer is still 42.",
        },
        predecessor=first,
    )

    assert first["complete"] and second["complete"]
    assert first["state_after"] == second["transition"]["semantic_state_before"]
    assert (
        first["train_reward_state_after"]
        == second["transition"]["train_reward_state_before"]
    )
    assert second["transition"]["raw_positive_delta_phi"] == 0.0


def test_builder_and_edge_token_caps_are_independent(tmp_path):
    runtime = CanonicalPositiveMonotonicOnline(
        model="test",
        api_key="unused",
        base_url="",
        cache_root=tmp_path,
        run_judge=False,
        max_tokens=1200,
        builder_max_tokens=768,
        edge_max_tokens=640,
    )

    assert runtime.builder_caller.max_tokens == 768
    assert runtime.edge_caller.args.max_tokens == 640


def test_reflect_without_supported_answer_is_conservative_noop(tmp_path):
    runtime = _runtime(tmp_path)
    runtime.delta_caller = _DeltaStub(
        {
            "schema_version": "canonical_parallel_delta_v1",
            "claim_events": [
                {
                    "kind": "assert",
                    "claim": "We should form an equation.",
                    "target_text": None,
                    "checklist_item_ids": ["answer_support"],
                    "evidence": "plan only",
                }
            ],
            "answer_event": {
                "kind": "keep",
                "value": None,
                "supported": False,
                "evidence": None,
            },
            "checklist_events": [
                {
                    "id": "answer_support",
                    "status": "partial",
                    "evidence": "plan only",
                }
            ],
            "ambiguous": False,
        }
    )
    result = runtime.evaluate_parallel_delta_step(
        task_id="task",
        path_id="path",
        task={"Question": "Compute the answer."},
        step={
            "step_idx": 0,
            "step_uid": "step-0",
            "executed_action_name": "reflect",
            "agent_output_text": "We should form an equation.",
        },
    )
    assert result["complete"]
    assert result["delta"]["claim_events"] == []
    assert result["delta"]["checklist_events"] == []
    assert result["delta_call"]["conservative_meta_action_noop"]


def test_failed_delta_becomes_noop_when_online_fallback_disabled(tmp_path):
    runtime = _runtime(tmp_path)
    runtime.parallel_delta_fallback_enabled = False
    failed = {
        "complete": False,
        "step_idx": 0,
        "step_uid": "step-0",
        "step_snapshot": {
            "step_idx": 0,
            "step_uid": "step-0",
            "executed_action_name": "reasoning",
            "agent_output_text": "",
        },
        "delta": None,
        "delta_call": {"usage": {}, "cache_hit": False},
        "error": {
            "stage": "parallel_delta",
            "message": "temporary API failure",
        },
    }
    reduced = runtime.reduce_parallel_delta_path(
        task_id="task",
        path_id="path",
        task={"Question": "Compute the answer."},
        delta_results=[failed],
    )
    assert reduced["complete"]
    result = reduced["results"][0]
    assert result["transition"]["raw_positive_delta_phi"] == 0.0
    assert "failed_delta_conservative_noop" in result[
        "parallel_delta_ambiguous_reasons"
    ]


def test_primary_hard_timeout_switches_to_fallback(tmp_path):
    runtime = _runtime(tmp_path)
    parsed = {
        "schema_version": "canonical_parallel_delta_v1",
        "claim_events": [],
        "answer_event": {
            "kind": "keep",
            "value": None,
            "supported": False,
            "evidence": None,
        },
        "checklist_events": [],
        "ambiguous": False,
    }
    runtime.delta_caller = _SlowDeltaStub(0.12, parsed=parsed)
    runtime.delta_fallback_caller = _SlowDeltaStub(0.005, parsed=parsed)
    runtime.delta_fallback_enabled = True
    runtime.delta_primary_hard_timeout_sec = 0.02
    runtime.delta_fallback_hard_timeout_sec = 0.03
    started = time.monotonic()
    try:
        result = runtime.evaluate_parallel_delta_step(
            task_id="task",
            path_id="path",
            task={"Question": "Compute the answer."},
            step={
                "step_idx": 0,
                "step_uid": "step-0",
                "executed_action_name": "reasoning",
                "agent_output_text": "No new result.",
            },
        )
        elapsed = time.monotonic() - started
        assert result["complete"]
        assert elapsed < 0.09
        call = result["delta_call"]
        assert call["fallback_used"]
        assert call["fallback_success"]
        assert call["fallback_reason"] == "primary_hard_timeout"
        assert call["primary_call"]["hard_timed_out"]
        assert not call["fallback_call"]["hard_timed_out"]
    finally:
        runtime.shutdown()


def test_primary_and_fallback_hard_timeout_end_as_noop(tmp_path):
    runtime = _runtime(tmp_path)
    runtime.delta_caller = _SlowDeltaStub(0.15, parsed={})
    runtime.delta_fallback_caller = _SlowDeltaStub(0.15, parsed={})
    runtime.delta_fallback_enabled = True
    runtime.delta_primary_hard_timeout_sec = 0.02
    runtime.delta_fallback_hard_timeout_sec = 0.02
    started = time.monotonic()
    try:
        result = runtime.evaluate_parallel_delta_step(
            task_id="task",
            path_id="path",
            task={"Question": "Compute the answer."},
            step={
                "step_idx": 0,
                "step_uid": "step-0",
                "executed_action_name": "reasoning",
                "agent_output_text": "No new result.",
            },
        )
        elapsed = time.monotonic() - started
        assert not result["complete"]
        assert elapsed < 0.09
        assert result["delta_call"]["fallback_used"]
        assert not result["delta_call"]["fallback_success"]
        assert result["delta_call"]["fallback_call"]["hard_timed_out"]
        reduced = runtime.reduce_parallel_delta_path(
            task_id="task",
            path_id="path",
            task={"Question": "Compute the answer."},
            delta_results=[result],
        )
        assert reduced["complete"]
        assert (
            reduced["results"][0]["transition"]["raw_positive_delta_phi"]
            == 0.0
        )
    finally:
        runtime.shutdown()
