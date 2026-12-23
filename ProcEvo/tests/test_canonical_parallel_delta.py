from inference.policy.canonical_edge_gain_v3 import initial_state, potential
from inference.policy.canonical_parallel_delta import (
    DELTA_SCHEMA_VERSION,
    apply_delta,
    build_delta_prompt,
    parse_delta,
)


CHECKLIST = [
    {
        "item_id": "task_answer",
        "importance": "critical",
        "description": "Produce the supported final answer.",
    },
    {
        "item_id": "reasoning",
        "importance": "major",
        "description": "Show a valid derivation.",
    },
]


def _delta(**overrides):
    value = {
        "schema_version": DELTA_SCHEMA_VERSION,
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
    value.update(overrides)
    return value


def test_independent_delta_adds_claim_answer_and_checklist_progress():
    state = initial_state(CHECKLIST)
    delta = _delta(
        claim_events=[
            {
                "kind": "assert",
                "claim": "6 * 7 = 42",
                "target_text": None,
                "checklist_item_ids": ["reasoning"],
                "evidence": "direct calculation",
            }
        ],
        answer_event={
            "kind": "set",
            "value": "42",
            "supported": True,
            "evidence": "6 * 7 = 42",
        },
        checklist_events=[
            {
                "id": "reasoning",
                "status": "satisfied",
                "evidence": "direct calculation",
            },
            {
                "id": "task_answer",
                "status": "satisfied",
                "evidence": "answer derived",
            },
        ],
    )
    after, trace, proposal, ambiguous = apply_delta(
        state, delta, CHECKLIST, 0
    )
    assert not ambiguous
    assert proposal["claim_ops"][0]["op"] == "ADD"
    assert after["current_candidate_answer"]["value"] == "42"
    assert potential(after)["Phi"] > potential(state)["Phi"]
    assert trace["parallel_delta_ambiguous_reasons"] == []


def test_text_target_is_resolved_locally_for_supersede():
    state = initial_state(CHECKLIST)
    first = _delta(
        claim_events=[
            {
                "kind": "assert",
                "claim": "the answer is 41",
                "target_text": None,
                "checklist_item_ids": ["task_answer"],
                "evidence": "initial attempt",
            }
        ]
    )
    state, _, _, _ = apply_delta(state, first, CHECKLIST, 0)
    second = _delta(
        claim_events=[
            {
                "kind": "supersede",
                "claim": "the answer is 42",
                "target_text": "The answer is 41",
                "checklist_item_ids": ["task_answer"],
                "evidence": "corrected arithmetic",
            }
        ]
    )
    after, _, proposal, ambiguous = apply_delta(
        state, second, CHECKLIST, 1
    )
    assert not ambiguous
    assert proposal["claim_ops"][0]["op"] == "SUPERSEDE"
    assert [row["value"] for row in after["supported_claims"]] == [
        "the answer is 42"
    ]


def test_unresolved_reference_is_flagged_for_fallback():
    state = initial_state(CHECKLIST)
    delta = _delta(
        claim_events=[
            {
                "kind": "retract",
                "claim": None,
                "target_text": "a missing earlier assertion",
                "checklist_item_ids": ["reasoning"],
                "evidence": None,
            }
        ]
    )
    _, _, proposal, ambiguous = apply_delta(state, delta, CHECKLIST, 1)
    assert proposal["claim_ops"] == []
    assert ambiguous and ambiguous[0].startswith("retract:unresolved_target")


def test_prompt_is_bounded_and_parser_normalizes():
    prompt = build_delta_prompt(
        {"Question": "Compute 6 * 7."},
        CHECKLIST,
        {
            "executed_action_name": "run_python",
            "agent_output_text": "42",
        },
        {
            "executed_action_name": "planning",
            "agent_output_text": "x" * 5000,
        },
    )
    assert len(prompt) < 5000
    parsed = parse_delta(_delta(), CHECKLIST)
    assert parsed["schema_version"] == DELTA_SCHEMA_VERSION
