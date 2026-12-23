import copy
import math

from inference.policy.canonical_edge_gain_v3 import initial_state, potential
from inference.policy.canonical_positive_monotonic import (
    GAIN_PRESERVING_MAPPING_VERSION,
    map_gain_preserving_positive_path,
    process_relevant_gain,
)


CHECKLIST = [
    {
        "item_id": "task_answer",
        "description": "answer",
        "importance": "critical",
    },
    {
        "item_id": "task_constraints",
        "description": "constraints",
        "importance": "critical",
    },
    {
        "item_id": "answer_support",
        "description": "support",
        "importance": "major",
    },
    {
        "item_id": "output_format",
        "description": "format",
        "importance": "major",
    },
]


def _transition(*, statuses=None, candidate=None):
    before = initial_state(CHECKLIST)
    after = copy.deepcopy(before)
    statuses = statuses or {}
    for item in after["checklist_items"]:
        if item["item_id"] in statuses:
            item["status"] = statuses[item["item_id"]]
            item["current_evidence"] = [
                f"evidence for {item['item_id']}"
            ]
            item["last_updated_step"] = 0
    if candidate is not None:
        after["current_candidate_answer"] = {
            "value": candidate,
            "supported": True,
            "evidence": ["computed"],
            "source_step": 0,
        }
    after["unresolved_requirements"] = [
        item["item_id"]
        for item in after["checklist_items"]
        if item["status"] != "satisfied"
    ]
    raw = max(potential(after)["Phi"] - potential(before)["Phi"], 0.0)
    return {
        "raw_positive_delta_phi": raw,
        "train_reward_state_before": before,
        "train_reward_state_after": after,
    }


def test_pure_answer_onset_has_zero_process_relevant_gain():
    transition = _transition(
        statuses={"task_answer": "satisfied"},
        candidate="42",
    )
    diagnostic = process_relevant_gain(transition)

    assert diagnostic["answer_onset"]
    assert diagnostic["pure_answer_onset"]
    assert diagnostic["raw_positive_gain"] > 0.0
    assert diagnostic["process_relevant_gain"] == 0.0
    mapped = map_gain_preserving_positive_path(
        [transition],
        apply_to_ppo=True,
    )[0]
    assert mapped["weighted_process_reward"] == 0.0
    assert mapped["added_to_step_reward"] == 0.0


def test_answer_plus_real_progress_keeps_only_process_component():
    transition = _transition(
        statuses={
            "task_answer": "satisfied",
            "answer_support": "partial",
        },
        candidate="42",
    )
    diagnostic = process_relevant_gain(transition)

    assert diagnostic["answer_onset"]
    assert not diagnostic["pure_answer_onset"]
    assert diagnostic["genuine_progress"]
    assert diagnostic["non_answer_status_advances"] == ["answer_support"]
    assert diagnostic["process_relevant_gain"] > 0.0
    assert math.isclose(
        diagnostic["raw_positive_gain"],
        diagnostic["answer_onset_component"]
        + diagnostic["process_relevant_gain"],
        abs_tol=1e-12,
    )


def test_proportional_cap_preserves_magnitude_and_later_credit():
    weaker = _transition(statuses={"answer_support": "partial"})
    stronger = _transition(statuses={"answer_support": "satisfied"})
    mapped = map_gain_preserving_positive_path(
        [weaker, stronger],
        gain_scale=1.0,
        apply_to_ppo=True,
    )

    assert all(
        row["mapping_version"] == GAIN_PRESERVING_MAPPING_VERSION
        for row in mapped
    )
    assert mapped[0]["path_total_pre_cap_credit"] > 0.012
    assert mapped[0]["proportional_cap_scale"] < 1.0
    assert mapped[0]["path_scaled_gain"] > 0.0
    assert mapped[1]["path_scaled_gain"] > mapped[0]["path_scaled_gain"]
    assert math.isclose(
        mapped[1]["path_scaled_gain"] / mapped[0]["path_scaled_gain"],
        (
            mapped[1]["process_relevant_gain"]
            / mapped[0]["process_relevant_gain"]
        ),
        rel_tol=1e-12,
    )
    assert math.isclose(
        sum(row["path_scaled_gain"] for row in mapped),
        0.012,
        abs_tol=1e-12,
    )
    assert math.isclose(
        sum(row["weighted_process_reward"] for row in mapped),
        0.0006,
        abs_tol=1e-12,
    )


def test_path_budget_is_an_upper_bound_not_a_target():
    transition = _transition(statuses={"answer_support": "partial"})
    mapped = map_gain_preserving_positive_path([transition])

    assert 0.0 < mapped[0]["path_scaled_gain"] < 0.012
    assert mapped[0]["proportional_cap_scale"] == 1.0
