from inference.policy.verified_progress_credit import (
    VerifiedProgressReducer,
    build_tool_provenance,
    map_verified_progress_path,
)
from inference.policy.verified_progress_local_metrics import (
    grouped_concordance,
    match_treated_edges,
    pairwise_concordance,
    path_length_bucket,
    promotion_decision,
)


def path(run, task, path_id, correct, credit):
    return {
        "run_id": run,
        "task_id": task,
        "path_id": path_id,
        "correct": correct,
        "credit": credit,
    }


def edge(run, task, path_id, *, treated, action="reasoning"):
    return {
        "edge_id": f"{run}:{task}:{path_id}:{treated}",
        "run_id": run,
        "task_id": task,
        "path_id": path_id,
        "treated": treated,
        "step_bucket": 1,
        "candidate_readiness": (True, False),
        "pre_maturity_counts": {
            "TENTATIVE": 2,
            "SUPPORTED": 0,
            "VERIFIED": 0,
        },
        "remaining_opportunity": 2,
        "path_length": 4,
        "action": action,
        "correct": treated,
        "terminal_reward": 1.0 if treated else -1.0,
        "later_verified": False,
        "later_supported_candidate": treated,
    }


def test_sibling_pair_concordance_counts_win_tie_loss():
    rows = [
        path("r", "t", "c1", True, 3),
        path("r", "t", "c2", True, 1),
        path("r", "t", "w1", False, 2),
        path("r", "t", "w2", False, 1),
    ]
    result = pairwise_concordance(rows)
    assert (result["wins"], result["ties"], result["losses"]) == (2, 1, 1)
    assert result["concordance"] == 0.625


def test_task_macro_aggregation_weights_tasks_equally():
    rows = [
        path("r", "large", "c", True, 2),
        path("r", "large", "w1", False, 1),
        path("r", "large", "w2", False, 1),
        path("r", "large", "w3", False, 1),
        path("r", "small", "c", True, 0),
        path("r", "small", "w", False, 1),
    ]
    result = grouped_concordance(rows)
    assert result["micro_concordance"] == 0.75
    assert result["macro_concordance"] == 0.5


def test_matched_uplift_never_matches_across_task():
    treated = edge("r", "task_a", "p1", treated=True)
    control = edge("r", "task_b", "p2", treated=False)
    pairs, unmatched = match_treated_edges([treated, control])
    assert pairs == []
    assert unmatched == [treated]


def test_sibling_and_matching_never_cross_run():
    rows = [
        path("r1", "same_task", "c", True, 1),
        path("r2", "same_task", "w", False, 0),
    ]
    assert grouped_concordance(rows)["informative_pairs"] == 0
    treated = edge("r1", "same_task", "p1", treated=True)
    control = edge("r2", "same_task", "p2", treated=False)
    assert match_treated_edges([treated, control])[0] == []


def test_path_length_stratification_boundaries():
    assert path_length_bucket(1) == "1-2"
    assert path_length_bucket(2) == "1-2"
    assert path_length_bucket(3) == "3-4"
    assert path_length_bucket(4) == "3-4"
    assert path_length_bucket(5) == "5+"


def test_alpha_change_preserves_credited_set_and_pre_cap_ranking():
    checklist = [
        {
            "item_id": "answer_support",
            "description": "support",
            "importance": "major",
        },
        {
            "item_id": "constraint",
            "description": "constraint",
            "importance": "minor",
        },
    ]
    reducer = VerifiedProgressReducer(checklist)
    tool = build_tool_provenance(
        action_name="tool", result="verified", success=True, source_step=0
    )
    transitions = []
    for index, item in enumerate(("constraint", "answer_support")):
        transitions.append(
            reducer.advance(
                {
                    "claim_events": [
                        {
                            "kind": "assert",
                            "claim": item,
                            "checklist_item_ids": [item],
                            "evidence": f"verified {item}",
                        }
                    ],
                    "answer_event": {"kind": "keep"},
                    "checklist_events": [],
                },
                step_idx=index,
                source_edge_id=f"e{index}",
                tool_provenance=tool,
            )
        )
    current = map_verified_progress_path(transitions, alpha=0.002)
    alternate = map_verified_progress_path(transitions, alpha=0.004)
    assert [row["path_scaled_gain"] > 0 for row in current] == [
        row["path_scaled_gain"] > 0 for row in alternate
    ]
    assert sorted(range(2), key=lambda i: current[i]["pre_cap_credit"]) == sorted(
        range(2), key=lambda i: alternate[i]["pre_cap_credit"]
    )


def test_global_auc_below_point70_is_not_a_promotion_gate():
    result = promotion_decision(
        semantic_safety=True,
        runs=[
            {"micro_concordance": 0.51},
            {"micro_concordance": 0.52},
            {"micro_concordance": 0.49},
        ],
        pooled={"micro_concordance": 0.55, "informative_pairs": 100},
        matched={
            "matched_pairs": 100,
            "att_correctness": 0.01,
            "att_terminal_reward": 0.02,
        },
        confounding=False,
        shortcut=False,
    )
    assert result["decision"] == "PASS"


def test_init_forward_routes_mask_to_step_not_trajectory_store():
    source = (
        Path(__file__).resolve().parents[1]
        / "inference/policy/procevo_policy.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(source)
    init = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "init_forward"
    )
    calls = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
    ]
    store = next(
        node
        for node in calls
        if node.func.attr == "_store_new_trajectory_buffer"
    )
    build = next(
        node for node in calls if node.func.attr == "_build_step_data"
    )
    assert "action_mask" not in {keyword.arg for keyword in store.keywords}
    assert "action_mask" in {keyword.arg for keyword in build.keywords}
import ast
from pathlib import Path
