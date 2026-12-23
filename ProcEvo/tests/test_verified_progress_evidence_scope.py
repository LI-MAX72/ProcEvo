import inspect

import pytest

from inference.policy.verified_progress_credit import (
    ALPHA,
    POSITIVE_PATH_BUDGET,
    PROCESS_WEIGHT,
    VerifiedProgressReducer,
    build_tool_provenance,
    classify_proposition_scope,
    evidence_entails_proposition,
    map_verified_progress_path,
)


CHECKLIST = [
    {
        "item_id": "task_answer",
        "description": "Produce the correct final task answer",
        "importance": "critical",
    },
    {
        "item_id": "task_constraints",
        "description": "Respect every task constraint",
        "importance": "critical",
    },
    {
        "item_id": "answer_support",
        "description": "Support the answer",
        "importance": "major",
    },
    {
        "item_id": "output_format",
        "description": "Use the required output format",
        "importance": "major",
    },
    {
        "item_id": "execution_result",
        "description": "Record the tool execution result",
        "importance": "major",
    },
]


def delta(*, answer=None, items=()):
    return {
        "claim_events": [],
        "answer_event": {
            "kind": "set" if answer is not None else "keep",
            "value": answer,
            "supported": answer is not None,
            "evidence": "the executor returned this value" if answer else None,
        },
        "checklist_events": [
            {"id": item_id, "status": "satisfied", "evidence": evidence}
            for item_id, evidence in items
        ],
    }


def tool(step=0):
    return build_tool_provenance(
        action_name="generic_executor",
        result="42",
        success=True,
        source_step=step,
    )


def test_tool_execution_cannot_automatically_verify_task_answer():
    transition = VerifiedProgressReducer(CHECKLIST).advance(
        delta(
            answer="42",
            items=(("task_answer", "the program printed 42"),),
        ),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool(),
    )
    assert transition.state_after["items"]["task_answer"]["maturity"] == "TENTATIVE"
    assert any(
        row["reason"] == "same_edge_candidate_self_certification"
        for row in transition.suppressions
    )


def test_tool_result_can_verify_execution_result():
    transition = VerifiedProgressReducer(CHECKLIST).advance(
        delta(items=(("execution_result", "execution completed with output 42"),)),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool(),
    )
    assert transition.state_after["items"]["execution_result"]["maturity"] == "VERIFIED"
    assert transition.provenance[0]["proposition_scope"] == "execution_result"
    assert transition.provenance[0]["scope_match"] is True


def test_local_calculation_cannot_verify_all_task_constraints():
    transition = VerifiedProgressReducer(CHECKLIST).advance(
        delta(items=(("task_constraints", "the local calculation returned 42"),)),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool(),
    )
    assert transition.state_after["items"]["task_constraints"]["maturity"] == "TENTATIVE"
    assert transition.provenance[0]["scope_match"] is False
    assert transition.suppressions[0]["reason"] == "evidence_scope_mismatch"


def test_later_independent_check_can_verify_task_answer():
    reducer = VerifiedProgressReducer(CHECKLIST)
    reducer.advance(
        delta(
            answer="42",
            items=(("task_answer", "the executor returned 42"),),
        ),
        step_idx=0,
        source_edge_id="e0",
        tool_provenance=tool(),
    )
    checked = reducer.advance(
        delta(
            items=(
                (
                    "task_answer",
                    "independently checked by substitution: 6 * 7 = 42",
                ),
            )
        ),
        step_idx=1,
        source_edge_id="e1",
    )
    assert checked.state_after["items"]["task_answer"]["maturity"] == "VERIFIED"
    assert any(
        row["reason"] == "independent_later_check"
        for row in checked.credited
    )


def test_candidate_onset_alone_still_has_zero_reward():
    reducer = VerifiedProgressReducer(
        [
            {
                "item_id": "task_answer",
                "description": "Produce the answer",
                "importance": "critical",
            }
        ]
    )
    onset = reducer.advance(
        delta(answer="42"),
        step_idx=0,
        source_edge_id="e0",
    )
    mapped = map_verified_progress_path([onset], apply_to_ppo=True)
    assert onset.verified_gain == 0
    assert mapped[0]["added_to_step_reward"] == 0


def test_same_edge_self_certification_remains_forbidden():
    transition = VerifiedProgressReducer(CHECKLIST).advance(
        delta(
            answer="42",
            items=(("answer_support", "my answer proves itself"),),
        ),
        step_idx=0,
        source_edge_id="e0",
    )
    assert transition.verified_gain == 0
    assert all(
        row["reason"] == "same_edge_candidate_self_certification"
        for row in transition.suppressions
    )


def test_gain_preserving_mapping_and_budget_are_unchanged():
    rows = [{"verified_gain": 1.0}, {"verified_gain": 2.0}]
    mapped = map_verified_progress_path(rows, apply_to_ppo=True)
    assert ALPHA == 0.002
    assert PROCESS_WEIGHT == 0.05
    assert POSITIVE_PATH_BUDGET == 0.012
    assert mapped[1]["path_scaled_gain"] / mapped[0]["path_scaled_gain"] == 2.0
    assert sum(row["path_scaled_gain"] for row in mapped) <= 0.012
    assert sum(row["added_to_step_reward"] for row in mapped) == pytest.approx(
        0.0003
    )


def test_scope_logic_has_no_action_name_special_case():
    source = inspect.getsource(classify_proposition_scope)
    source += inspect.getsource(evidence_entails_proposition)
    assert "run_python" not in source
