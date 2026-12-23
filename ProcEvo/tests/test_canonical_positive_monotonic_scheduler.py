import concurrent.futures
import threading
import time
from collections import defaultdict
from types import SimpleNamespace

from inference.policy.procevo_policy import ProcEvoPolicy


class _RuntimeStub:
    def __init__(self, builder_delay=0.01, edge_delay=0.01):
        self.calls = []
        self.edge_calls = []
        self.events = []
        self.lock = threading.Lock()
        self.builder_delay = builder_delay
        self.edge_delay = edge_delay

    def _event(self, name, step_idx):
        with self.lock:
            self.events.append((name, step_idx, time.monotonic()))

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
        self._event("builder_start", step["step_idx"])
        if progress_callback is not None:
            progress_callback("builder_start", {})
        time.sleep(self.builder_delay)
        if predecessor is not None:
            assert predecessor["step_idx"] == step["step_idx"] - 1
        self.calls.append(step["step_idx"])
        self._event("builder_end", step["step_idx"])
        return {
            "complete": True,
            "step_idx": step["step_idx"],
            "builder_call": {},
            "transition": {},
        }

    def evaluate_edge_shadow(self, state_result, *, progress_callback=None):
        self._event("edge_start", state_result["step_idx"])
        if progress_callback is not None:
            progress_callback("edge_start", {})
        time.sleep(self.edge_delay)
        result = dict(state_result)
        self.edge_calls.append(result["step_idx"])
        result["edge_judge_shadow"] = {}
        self._event("edge_end", result["step_idx"])
        return result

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
        self._event("delta_start", step["step_idx"])
        time.sleep(self.builder_delay)
        self.calls.append(step["step_idx"])
        self._event("delta_end", step["step_idx"])
        return {
            "complete": True,
            "step_idx": step["step_idx"],
            "step_uid": step["step_uid"],
            "delta_call": {},
        }


def _policy(
    max_workers,
    *,
    builder_workers=None,
    builder_delay=0.01,
    edge_delay=0.01,
):
    policy_class = next(
        cell.cell_contents
        for cell in ProcEvoPolicy.__closure__
        if isinstance(cell.cell_contents, type)
    )
    policy = object.__new__(policy_class)
    policy.canonical_positive_monotonic_online_enabled = True
    policy.canonical_positive_monotonic_online = _RuntimeStub(
        builder_delay=builder_delay,
        edge_delay=edge_delay,
    )
    policy.canonical_positive_monotonic_pending = defaultdict(list)
    policy.canonical_positive_monotonic_submitted_uids = defaultdict(set)
    policy.canonical_positive_monotonic_path_tails = {}
    policy.canonical_positive_monotonic_parallel_delta_enabled = False
    policy._agent_call_judge_pending_lock = threading.Lock()
    policy._policy_runtime_state_lock = threading.Lock()
    policy.policy_runtime_states = {}
    policy.verified_progress_termination_mask_enabled = True
    policy.actions_dim = 3
    policy.end_action_idx = 2
    policy.agent_call_judge_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    )
    policy.canonical_positive_monotonic_builder_executor = (
        concurrent.futures.ThreadPoolExecutor(max_workers=builder_workers)
        if builder_workers is not None
        else None
    )
    policy.canonical_positive_monotonic_delta_executor = None
    policy._print_probe = lambda *_args, **_kwargs: None
    return policy


def _submit_chain(policy, length):
    for step_idx in range(length):
        submitted = policy._submit_canonical_positive_monotonic_step(
            task={"Question": "test"},
            task_hash="task",
            runtime_path_id="path",
            step={
                "step_idx": step_idx,
                "step_uid": f"step-{step_idx}",
                "executed_action_name": "reasoning",
                "agent_output_text": str(step_idx),
            },
            submit_stage="test",
        )
        assert submitted


def _wait_for_chain(policy):
    pending = policy.canonical_positive_monotonic_pending["task"]
    for item in pending:
        assert item["future"].result(timeout=2)["complete"]


def _shutdown(policy):
    builder_executor = policy.canonical_positive_monotonic_builder_executor
    if builder_executor is not None:
        builder_executor.shutdown(wait=True)
    delta_executor = policy.canonical_positive_monotonic_delta_executor
    if delta_executor is not None:
        delta_executor.shutdown(wait=True)
    policy.agent_call_judge_executor.shutdown(wait=True)


def test_dependency_chain_does_not_consume_waiting_worker():
    policy = _policy(max_workers=1)
    try:
        _submit_chain(policy, 8)
        _wait_for_chain(policy)
        assert policy.canonical_positive_monotonic_online.calls == list(range(8))
        assert sorted(
            policy.canonical_positive_monotonic_online.edge_calls
        ) == list(range(8))
    finally:
        _shutdown(policy)


def test_next_builder_overlaps_previous_shadow_edge():
    policy = _policy(max_workers=2)
    try:
        _submit_chain(policy, 4)
        _wait_for_chain(policy)
        event_times = {
            (name, step_idx): event_time
            for name, step_idx, event_time in (
                policy.canonical_positive_monotonic_online.events
            )
        }
        assert event_times[("builder_start", 1)] < event_times[("edge_end", 0)]
    finally:
        _shutdown(policy)


def test_dedicated_builder_pool_is_not_blocked_by_slow_edges():
    policy = _policy(
        max_workers=1,
        builder_workers=1,
        builder_delay=0.005,
        edge_delay=0.1,
    )
    try:
        _submit_chain(policy, 4)
        _wait_for_chain(policy)
        event_times = {
            (name, step_idx): event_time
            for name, step_idx, event_time in (
                policy.canonical_positive_monotonic_online.events
            )
        }
        assert event_times[("builder_end", 3)] < event_times[("edge_end", 0)]
    finally:
        _shutdown(policy)


def test_deferred_shadow_uses_no_online_edge_calls():
    policy = _policy(max_workers=2, builder_workers=2)
    policy.canonical_positive_monotonic_online_edge_shadow_enabled = False
    try:
        _submit_chain(policy, 4)
        _wait_for_chain(policy)
        assert policy.canonical_positive_monotonic_online.calls == list(range(4))
        assert policy.canonical_positive_monotonic_online.edge_calls == []
        results = [
            item["future"].result(timeout=2)
            for item in policy.canonical_positive_monotonic_pending["task"]
        ]
        assert all(
            result["edge_judge_shadow"]["deferred_offline"]
            for result in results
        )
        assert all(
            result["transition"]["edge_judge_shadow"]["reward_effect"] == "none"
            for result in results
        )
    finally:
        _shutdown(policy)


def test_parallel_delta_removes_within_path_dependency():
    policy = _policy(max_workers=1, builder_delay=0.05)
    policy.canonical_positive_monotonic_parallel_delta_enabled = True
    policy.canonical_positive_monotonic_delta_executor = (
        concurrent.futures.ThreadPoolExecutor(max_workers=8)
    )
    started = time.monotonic()
    try:
        _submit_chain(policy, 8)
        _wait_for_chain(policy)
        elapsed = time.monotonic() - started
        assert elapsed < 0.20
        starts = [
            timestamp
            for name, _, timestamp in policy.canonical_positive_monotonic_online.events
            if name == "delta_start"
        ]
        assert max(starts) - min(starts) < 0.05
    finally:
        _shutdown(policy)


def test_runtime_readiness_updates_while_judge_future_is_pending():
    class _PendingFuture:
        def __init__(self):
            self.result_calls = 0

        def done(self):
            return False

        def result(self, *args, **kwargs):
            self.result_calls += 1
            raise AssertionError("pending Judge future must not be awaited")

    policy = _policy(max_workers=1)
    pending = _PendingFuture()
    global_info = SimpleNamespace(
        task={"Question": "nonblocking termination test"},
        runtime_path_id="path",
        path_id="path",
    )
    task_hash = policy._get_task_hash(global_info)
    step = {
        "step_idx": 0,
        "step_uid": "pending-step",
        "executed_action_name": "run_python",
        "raw_agent_output_text": "42",
        "tool_provenance": {
            "execution_success": True,
            "result_text": "42",
        },
    }
    policy.canonical_positive_monotonic_pending[task_hash] = [
        {"step_uid": "pending-step", "future": pending}
    ]
    try:
        policy._update_policy_runtime_state_action_complete(
            task_hash=task_hash,
            runtime_path_id="path",
            task=global_info.task,
            step=step,
        )
        mask = policy._state_valid_action_mask(global_info)
        assert pending.result_calls == 0
        assert mask[policy.end_action_idx].item() is True
    finally:
        _shutdown(policy)


def test_empty_state_masks_natural_but_forced_max_turn_is_allowed():
    policy = _policy(max_workers=1)
    global_info = SimpleNamespace(
        task={"Question": "empty state"},
        runtime_path_id="path",
        path_id="path",
    )
    try:
        natural_mask = policy._state_valid_action_mask(global_info)
        forced_mask = policy._state_valid_action_mask(
            global_info, forced_termination=True
        )
        assert natural_mask[policy.end_action_idx].item() is False
        assert forced_mask[policy.end_action_idx].item() is True
    finally:
        _shutdown(policy)
