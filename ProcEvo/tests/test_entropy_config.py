import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_CONFIG = REPO_ROOT / "config" / "policy.json"

FIXED_ENTROPY_COEF = 0.0034


def _load_policy_config():
    return json.loads(POLICY_CONFIG.read_text(encoding="utf-8"))


def test_entropy_coefficient_matches_current_fixed_contract():
    config = _load_policy_config()

    assert math.isclose(
        float(config["training"]["entropy_coef"]),
        FIXED_ENTROPY_COEF,
        rel_tol=0.0,
        abs_tol=1e-12,
    )


def test_verified_progress_candidate_and_parallel_contract_remain_selected():
    training = _load_policy_config()["training"]
    candidate_name = training["agent_call_judge_online_candidate_name"]
    candidate = training["agent_call_judge_online_candidates"][candidate_name]

    assert candidate_name == "checklist_verified_progress_credit_v1"
    assert candidate["candidate_name"] == candidate_name
    assert candidate["verified_progress_alpha"] == 0.002
    assert candidate["agent_call_judge_reward_weight"] == 0.05
    assert candidate["positive_path_budget"] == 0.012
    assert candidate["canonical_positive_monotonic_parallel_delta_enabled"] is True
    assert candidate["canonical_positive_monotonic_delta_max_workers"] == 20
    assert training["canonical_positive_monotonic_parallel_delta_enabled"] is True
    assert training["canonical_positive_monotonic_delta_max_workers"] == 20
