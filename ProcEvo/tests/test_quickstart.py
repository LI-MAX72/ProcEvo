import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("procevo_quickstart", ROOT / "quickstart.py")
QUICKSTART = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUICKSTART)


def test_quickstart_contains_three_synthetic_tasks():
    assert len(QUICKSTART.TOY_TASKS) == 3
    assert {task["type"] for task in QUICKSTART.TOY_TASKS} == {"MMLU-Pro"}
    assert all(task["Answer"] in {"A", "B", "C", "D"} for task in QUICKSTART.TOY_TASKS)


def test_quickstart_uses_complete_training_candidate_without_loading():
    config = QUICKSTART.build_runtime_policy_config(3)
    training = config["training"]
    assert training["loading"] is False
    assert training["training"] is True
    assert training["state_representation_type"] == "api_embedding"
    assert training["sample_size"] == 3
    assert training["personas_path"] == QUICKSTART.QUICKSTART_PERSONAS
    assert training["enable_probe"] is False

    name = training["agent_call_judge_online_candidate_name"]
    candidate = training["agent_call_judge_online_candidates"][name]
    assert candidate["canonical_positive_monotonic_online_enabled"] is True
    assert candidate["canonical_positive_monotonic_online_run_judge"] is True
    assert candidate["agent_call_judge_reward_enabled"] is True
    assert candidate["agent_call_judge_reward_apply_to_ppo"] is True
    assert candidate["verified_progress_termination_mask_enabled"] is True
    assert candidate["canonical_positive_monotonic_online_model"] == "deepseek-v3.2"
    assert candidate["canonical_positive_monotonic_delta_fallback_model"] == "gpt-4.1-mini"


def test_quickstart_personas_do_not_expose_external_tools():
    persona_path = ROOT / QUICKSTART.QUICKSTART_PERSONAS
    personas = [
        __import__("json").loads(line)
        for line in persona_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    actions = {action for persona in personas for action in persona["actions"]}
    assert actions == {
        "reasoning",
        "critique",
        "question",
        "reflect",
        "conclude",
        "summarize",
        "planning",
        "modify",
        "terminate",
    }
