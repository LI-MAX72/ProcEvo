import math

import pytest
import torch

from inference.policy.verified_progress_credit import (
    VerifiedProgressReducer,
    apply_action_mask,
    build_tool_provenance,
    map_verified_progress_path,
    sample_requested_siblings,
    termination_readiness,
)


CHECKLIST = [
    {
        "item_id": "task_answer",
        "description": "Provide the answer",
        "importance": "critical",
    },
    {
        "item_id": "answer_support",
        "description": "Support the answer",
        "importance": "critical",
    },
    {
        "item_id": "constraint",
        "description": "Respect the constraint",
        "importance": "major",
    },
]


def delta(*, answer=None, evidence=None, item="answer_support"):
    return {
        "claim_events": [
            {
                "kind": "assert",
                "claim": "the relevant claim",
                "checklist_item_ids": [item],
                "evidence": evidence,
            }
        ]
        if evidence
        else [],
        "answer_event": {
            "kind": "set" if answer else "keep",
            "value": answer,
            "supported": bool(answer),
            "evidence": evidence if answer else None,
        },
        "checklist_events": [
            {"id": item, "status": "satisfied", "evidence": evidence}
        ]
        if evidence
        else [],
    }


def test_same_edge_answer_and_support_get_zero_credit():
    reducer = VerifiedProgressReducer(CHECKLIST)
    transition = reducer.advance(
        delta(answer="42", evidence="42 follows from my explanation"),
        step_idx=0,
        source_edge_id="e0",
    )
    assert transition.verified_gain == 0
    assert any(
        row["reason"] == "same_edge_candidate_self_certification"
        for row in transition.suppressions
    )


def test_candidate_onset_has_zero_potential():
    reducer = VerifiedProgressReducer(CHECKLIST)
    transition = reducer.advance(
        delta(answer="42"), step_idx=0, source_edge_id="e0"
    )
    assert transition.phi_before == transition.phi_after == 0


def test_later_novel_support_advances_tentative_to_supported():
    reducer = VerifiedProgressReducer(CHECKLIST)
    reducer.advance(
        delta(evidence="constraint value is ten", item="constraint"),
        step_idx=0,
        source_edge_id="e0",
    )
    transition = reducer.advance(
        delta(evidence="the input separately states a limit of 10", item="constraint"),
        step_idx=1,
        source_edge_id="e1",
    )
    assert transition.state_after["items"]["constraint"]["maturity"] == "SUPPORTED"
    assert transition.verified_gain == pytest.approx(1.0)


def test_later_explicit_check_can_verify():
    reducer = VerifiedProgressReducer(CHECKLIST)
    reducer.advance(
        delta(evidence="the limit is ten", item="constraint"),
        step_idx=0,
        source_edge_id="e0",
    )
    transition = reducer.advance(
        delta(
            evidence="independently checked: 12 - 2 = 10",
            item="constraint",
        ),
        step_idx=1,
        source_edge_id="e1",
    )
    assert transition.state_after["items"]["constraint"]["maturity"] == "VERIFIED"
    assert transition.verified_gain == pytest.approx(2.0)


def test_paraphrase_does_not_advance_maturity():
    reducer = VerifiedProgressReducer(CHECKLIST)
    reducer.advance(
        delta(evidence="the constraint limit equals exactly ten", item="constraint"),
        step_idx=0,
        source_edge_id="e0",
    )
    transition = reducer.advance(
        delta(evidence="the constraint limit is exactly ten", item="constraint"),
        step_idx=1,
        source_edge_id="e1",
    )
    assert transition.verified_gain == 0
    assert transition.state_after["items"]["constraint"]["maturity"] == "TENTATIVE"


def test_trusted_tool_result_verifies_local_support_not_task_answer():
    reducer = VerifiedProgressReducer(CHECKLIST)
    provenance = build_tool_provenance(
        action_name="run_python",
        result="42",
        success=True,
        source_step=0,
    )
    transition = reducer.advance(
        delta(answer="42", evidence="program returned 42"),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=provenance,
    )
    assert transition.state_after["items"]["answer_support"]["maturity"] == "VERIFIED"
    assert transition.state_after["items"]["task_answer"]["maturity"] == "TENTATIVE"
    assert transition.verified_gain > 0


def test_forged_tool_label_without_hash_is_not_tool_exception():
    reducer = VerifiedProgressReducer(CHECKLIST)
    transition = reducer.advance(
        delta(answer="42", evidence="program returned 42"),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance={"source_kind": "external_tool_result"},
    )
    assert transition.verified_gain == 0


def test_proportional_cap_preserves_gain_ratio():
    reducer = VerifiedProgressReducer(
        [
            {
                "item_id": "execution_result",
                "description": "Record the tool execution result",
                "importance": "major",
            },
            {
                "item_id": "computed_value",
                "description": "Record the locally computed value",
                "importance": "critical",
            },
        ]
    )
    tool = build_tool_provenance(
        action_name="tool", result="verified", success=True, source_step=0
    )
    first = reducer.advance(
        delta(evidence="tool executed successfully", item="execution_result"),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool,
    )
    second = reducer.advance(
        delta(evidence="computed value is 42", item="computed_value"),
        step_idx=1,
        source_edge_id="e1",
        tool_provenance=tool,
    )
    mapped = map_verified_progress_path(
        [first, second], alpha=1.0, positive_path_budget=0.012
    )
    assert sum(row["path_scaled_gain"] for row in mapped) == pytest.approx(0.012)
    assert (
        mapped[1]["path_scaled_gain"] / mapped[0]["path_scaled_gain"]
        == pytest.approx(second.verified_gain / first.verified_gain)
    )


def test_final_weighted_path_reward_never_exceeds_point0006():
    reducer = VerifiedProgressReducer(CHECKLIST)
    tool = build_tool_provenance(
        action_name="tool", result="verified", success=True, source_step=0
    )
    transitions = [
        reducer.advance(
            delta(evidence=f"verified evidence {i}", item=item),
            step_idx=i,
            source_edge_id=f"e{i}",
            tool_provenance=tool,
        )
        for i, item in enumerate(("constraint", "answer_support"))
    ]
    mapped = map_verified_progress_path(transitions, alpha=100)
    assert sum(row["added_to_step_reward"] for row in mapped) <= 0.0006 + 1e-12


def test_canonical_termination_requires_independent_task_answer_check():
    reducer = VerifiedProgressReducer(CHECKLIST)
    assert not termination_readiness(reducer.state)["valid"]
    tool = build_tool_provenance(
        action_name="tool", result="42", success=True, source_step=0
    )
    transition = reducer.advance(
        delta(answer="42", evidence="tool returned 42"),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool,
    )
    assert not termination_readiness(transition.state_after)["valid"]
    checked = reducer.advance(
        delta(
            evidence="independently checked by substitution: 40 + 2 = 42",
            item="task_answer",
        ),
        step_idx=1,
        source_edge_id="e1",
    )
    assert termination_readiness(checked.state_after)["valid"]


def test_fatal_contradiction_blocks_termination():
    reducer = VerifiedProgressReducer(CHECKLIST)
    tool = build_tool_provenance(
        action_name="tool", result="42", success=True, source_step=0
    )
    reducer.advance(
        delta(answer="42", evidence="tool returned 42"),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool,
    )
    contradiction = {
        "claim_events": [
            {
                "kind": "contradict",
                "claim": "support is invalid",
                "checklist_item_ids": ["answer_support"],
            }
        ],
        "answer_event": {"kind": "keep"},
        "checklist_events": [],
    }
    transition = reducer.advance(
        contradiction, step_idx=1, source_edge_id="e1"
    )
    assert not termination_readiness(transition.state_after)["valid"]


def test_behavior_and_ppo_mask_use_same_renormalization():
    probs = torch.tensor([[0.2, 0.3, 0.5]])
    mask = torch.tensor([True, True, False])
    behavior = apply_action_mask(probs, mask)
    ppo = apply_action_mask(probs.clone(), mask)
    assert torch.allclose(behavior, ppo)
    assert behavior[0, 2].item() == 0
    assert math.isclose(behavior.sum().item(), 1.0)


def test_four_requested_siblings_retain_duplicate_actions():
    dummy = type(
        "Dummy",
        (),
        {
            "agent_call_judge_reward_mapping_version": "verified_progress_credit_v1",
            "verified_progress_requested_siblings": 4,
            "max_path": 4,
        },
    )()
    sampled = sample_requested_siblings(torch.tensor([[1.0, 0.0]]), 4)
    assert sampled.shape == (1, 4)
    assert sampled.tolist() == [[0, 0, 0, 0]]
