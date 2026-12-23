import ast
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_CONFIG = REPO_ROOT / "config" / "policy.json"
POLICY_SOURCE = (
    REPO_ROOT / "inference" / "policy" / "procevo_policy.py"
)


def _selected_training_config():
    training = json.loads(POLICY_CONFIG.read_text(encoding="utf-8"))["training"]
    selected = training["agent_call_judge_online_candidate_name"]
    candidate = training["agent_call_judge_online_candidates"][selected]
    effective = dict(training)
    effective.update(
        {key: value for key, value in candidate.items() if key != "candidate_name"}
    )
    return selected, candidate, effective


def _call_keywords(tree, function_name):
    matches = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func.id if isinstance(node.func, ast.Name) else None
        if called == function_name:
            matches.append({item.arg: item.value for item in node.keywords})
    return matches


def _is_runtime_process_weight(node):
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and node.attr == "agent_call_judge_reward_weight"
    )


def test_selected_verified_progress_weight_resolves_to_005():
    selected, candidate, effective = _selected_training_config()

    assert selected == "checklist_verified_progress_credit_v1"
    assert candidate["candidate_name"] == selected
    assert candidate["agent_call_judge_reward_weight"] == 0.05
    assert effective["agent_call_judge_reward_weight"] == 0.05


def test_online_mappers_receive_the_resolved_runtime_weight():
    tree = ast.parse(POLICY_SOURCE.read_text(encoding="utf-8"))

    for function_name in (
        "map_verified_progress_path",
        "map_gain_preserving_positive_path",
    ):
        calls = _call_keywords(tree, function_name)
        assert len(calls) == 1
        assert _is_runtime_process_weight(calls[0].get("process_weight"))


def test_runtime_does_not_log_or_validate_against_a_weight_constant():
    source = POLICY_SOURCE.read_text(encoding="utf-8")

    assert "CANONICAL_POSITIVE_MONOTONIC_PROCESS_WEIGHT" not in source
    assert source.count('"process_weight": self.agent_call_judge_reward_weight') == 2
    assert source.count("* self.agent_call_judge_reward_weight") == 2
