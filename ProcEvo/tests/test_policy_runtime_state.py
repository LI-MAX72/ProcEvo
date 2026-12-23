import ast
import math
from pathlib import Path

import torch

from inference.policy.policy_runtime_state import (
    can_terminate,
    initial_policy_runtime_state,
    policy_runtime_readiness,
    update_policy_runtime_state,
)
from inference.policy.verified_progress_credit import apply_action_mask


def _tool_step(step_idx=0):
    return {
        "step_idx": step_idx,
        "step_uid": f"step-{step_idx}",
        "executed_action_name": "run_python",
        "raw_agent_output_text": "42",
        "tool_provenance": {
            "execution_success": True,
            "result_text": "42",
        },
    }


def test_empty_runtime_state_cannot_terminate():
    state = initial_policy_runtime_state({"Question": "Answer the task"})
    assert not can_terminate(state)
    assert policy_runtime_readiness(state)["reasons"] == [
        "no_local_candidate",
        "no_local_support",
    ]


def test_candidate_plus_local_support_can_terminate():
    state = update_policy_runtime_state(
        initial_policy_runtime_state(
            {"Question": "Write a Python program to compute the answer"}
        ),
        _tool_step(),
    )
    assert state["candidate_exists"]
    assert state["local_support_exists"]
    assert state["critical_output_present"]
    assert can_terminate(state)


def test_explicit_fatal_contradiction_blocks_until_resolved():
    state = update_policy_runtime_state(
        initial_policy_runtime_state(),
        {
            "step_idx": 0,
            "step_uid": "answer",
            "executed_action_name": "conclude",
            "raw_agent_output_text": (
                "FINAL ANSWER: 42 because 40 + 2 = 42. "
                "<fatal_contradiction>"
            ),
        },
    )
    assert not can_terminate(state)
    resolved = update_policy_runtime_state(
        state,
        {
            "step_idx": 1,
            "step_uid": "resolve",
            "executed_action_name": "critique",
            "raw_agent_output_text": "fatal contradiction resolved",
        },
    )
    assert can_terminate(resolved)


def test_sampling_and_ppo_recomputed_logprob_use_identical_mask():
    raw_probs = torch.tensor([[0.15, 0.25, 0.60]])
    stored_mask = torch.tensor([True, True, False])
    behavior_probs = apply_action_mask(raw_probs, stored_mask)
    sampled_action = torch.tensor([1])
    old_logprob = torch.distributions.Categorical(
        behavior_probs
    ).log_prob(sampled_action)

    ppo_probs = apply_action_mask(raw_probs.clone(), stored_mask.clone())
    new_logprob = torch.distributions.Categorical(ppo_probs).log_prob(
        sampled_action
    )
    assert torch.equal(behavior_probs, ppo_probs)
    assert math.isclose(old_logprob.item(), new_logprob.item(), abs_tol=1e-8)


def test_runtime_mask_source_has_no_judge_future_or_maturity_dependency():
    source_path = (
        Path(__file__).resolve().parents[1]
        / "inference/policy/procevo_policy.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "_get_policy_runtime_state",
            "_state_valid_action_mask",
            "_run_rollout_policy",
        }
    }
    runtime_source = "\n".join(
        ast.unparse(functions[name]) for name in sorted(functions)
    )
    for forbidden in (
        "canonical_positive_monotonic_pending",
        "future",
        "VerifiedProgressReducer",
        "SUPPORTED",
        "VERIFIED",
        "maturity",
    ):
        assert forbidden not in runtime_source
