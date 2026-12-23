"""Run three synthetic ProcEvo tasks without downloading benchmark data."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_POLICY_CONFIG = PROJECT_ROOT / "config" / "policy.json"
DEFAULT_GLOBAL_CONFIG = PROJECT_ROOT / "config" / "global.yaml"
RUNTIME_ROOT = PROJECT_ROOT / "results" / "quickstart"
QUICKSTART_PERSONAS = "personas/quickstart.jsonl"

TOY_TASKS = [
    {
        "id": "toy_arithmetic",
        "type": "MMLU-Pro",
        "Question": (
            "A container starts with 12 tokens and 5 are removed. "
            "How many remain? Options: A. 5; B. 7; C. 12; D. 17."
        ),
        "Answer": "B",
    },
    {
        "id": "toy_ordering",
        "type": "MMLU-Pro",
        "Question": (
            "Item A is before item B, and item B is before item C. "
            "Which item is earliest? Options: A. Item A; B. Item B; "
            "C. Item C; D. Cannot be determined."
        ),
        "Answer": "A",
    },
    {
        "id": "toy_fraction",
        "type": "MMLU-Pro",
        "Question": (
            "Write 0.125 as a fraction in lowest terms. "
            "Options: A. 1/4; B. 1/5; C. 1/8; D. 1/10."
        ),
        "Answer": "C",
    },
]


def build_runtime_policy_config(task_count: int) -> dict:
    config = json.loads(DEFAULT_POLICY_CONFIG.read_text(encoding="utf-8"))
    training = config["training"]
    training["loading"] = False
    training["training"] = True
    training["state_representation_type"] = "api_embedding"
    training["sample_size"] = task_count
    training["verified_progress_requested_siblings"] = 2
    training["personas_path"] = QUICKSTART_PERSONAS
    training["enable_probe"] = False
    training["probe_print_rollout"] = False
    training["probe_print_policy_phase"] = False
    training["probe_print_aux_phase"] = False
    training["probe_print_termination"] = False

    config["device"]["type"] = "cpu"
    config["paths"]["model_path"] = ""
    config["paths"]["checkpoint_path"] = "results/quickstart/checkpoints"
    config["agent"]["max_path"] = 2

    candidate_name = training["agent_call_judge_online_candidate_name"]
    candidate = training["agent_call_judge_online_candidates"][candidate_name]
    if not (
        candidate["canonical_positive_monotonic_online_enabled"]
        and candidate["canonical_positive_monotonic_online_run_judge"]
        and candidate["agent_call_judge_reward_enabled"]
        and candidate["agent_call_judge_reward_apply_to_ppo"]
        and candidate["verified_progress_termination_mask_enabled"]
    ):
        raise RuntimeError("Quick Start requires the complete ProcEvo candidate")
    if candidate["canonical_positive_monotonic_online_model"] != "deepseek-v3.2":
        raise RuntimeError("Quick Start Judge must remain deepseek-v3.2")
    if candidate["canonical_positive_monotonic_delta_fallback_model"] != "gpt-4.1-mini":
        raise RuntimeError("Quick Start fallback Judge must remain gpt-4.1-mini")
    return config


def validate_environment() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "OPENAI_API_KEY is required. JUDGE_API_KEY may be set separately; "
            "otherwise the Judge reuses OPENAI_API_KEY."
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run ProcEvo on three built-in synthetic tasks"
    )
    parser.add_argument(
        "--tasks",
        type=int,
        choices=range(1, len(TOY_TASKS) + 1),
        default=len(TOY_TASKS),
        metavar="1..3",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2,
        help="Reasoning steps per toy task (default: 2)",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate the complete Quick Start configuration without API calls",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    tasks = TOY_TASKS[: args.tasks]
    policy_config = build_runtime_policy_config(len(tasks))
    if args.check_config:
        print(
            "Quick Start configuration is valid: loading=false, training=true, "
            "Judge=deepseek-v3.2, fallback=gpt-4.1-mini."
        )
        return 0

    validate_environment()
    os.environ.setdefault("PROCEVO_QUIET", "1")
    os.environ["PROCEVO_EXTERNAL_TOOLS_ENABLED"] = "0"
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    runtime_config_path = RUNTIME_ROOT / "policy.runtime.json"
    runtime_config_path.write_text(
        json.dumps(policy_config, indent=2) + "\n",
        encoding="utf-8",
    )

    global_config = yaml.safe_load(DEFAULT_GLOBAL_CONFIG.read_text(encoding="utf-8"))
    global_config["graph"]["max_step_num"] = args.max_steps
    global_config["external_tools_enabled"] = False

    from tasks.evaluator import BenchmarkEvaluator
    from tasks.runner import BenchmarkRunner

    runner = BenchmarkRunner(
        QUICKSTART_PERSONAS,
        global_config,
        policy_config_path=str(runtime_config_path),
        visualize=False,
    )

    correct = 0
    for index, task in enumerate(tasks, start=1):
        print(f"\n=== Toy task {index}/{len(tasks)}: {task['id']} ===")
        answer = runner.run_reasoning(task)
        passed = BenchmarkEvaluator.check_choice(answer, task["Answer"])
        correct += int(passed)
        print(f"Result: {answer}")
        print(f"Expected option: {task['Answer']} | matched: {passed}")

    print(f"\nQuick Start completed: {correct}/{len(tasks)} toy answers matched.")
    print("Training mode remained enabled and no checkpoint was loaded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
