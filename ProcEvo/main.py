import argparse
import json
import os
from pathlib import Path

import yaml
import random
import numpy as np
import torch

from tasks.runner import BenchmarkRunner
from tasks.evaluator import BenchmarkEvaluator
from tasks import creative_writing, gsm_hard, hle, humaneval, mmlu_pro, srdd


PROJECT_ROOT = Path(__file__).resolve().parent


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="Run ProcEvo benchmark tasks")
    parser.add_argument("task", choices=["MMLU-Pro", "gsm-hard", "SRDD", "CW", "HE", "HLE"])
    parser.add_argument("mode", choices=["train", "validation", "test", "tmp"])
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--index", type=int, default=-1)
    parser.add_argument("--data_limit", type=int, default=1)
    parser.add_argument("--personas", type=str, default="personas/personas.jsonl")
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    if args.mode == "train" and args.task != "gsm-hard":
        parser.error("The train mode is only supported for gsm-hard.")

    set_seed(args.seed)
    print(f"Using seed: {args.seed}")

    os.chdir(PROJECT_ROOT)

    with open("config/global.yaml", "r", encoding="utf-8") as f:
        global_config = yaml.safe_load(f)

    config_path = "config/policy.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    runner = BenchmarkRunner(args.personas, global_config)
    evaluator = BenchmarkEvaluator()

    results_dir = os.path.join(os.getcwd(), "results", f"{args.task}_{args.mode}")
    os.makedirs(results_dir, exist_ok=True)

    config["dataset_name"] = args.task
    config["dataset_mode"] = args.mode
    config["paths"]["checkpoint_path"] = f"checkpoints/{args.task}_{args.mode}"

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    task_map = {
        "MMLU-Pro": mmlu_pro.run,
        "gsm-hard": gsm_hard.run,
        "SRDD": srdd.run,
        "CW": creative_writing.run,
        "HE": humaneval.run,
        "HLE": hle.run,
    }

    if args.task in task_map:
        task_map[args.task](runner, evaluator, results_dir, args.mode, args.data_limit)
    else:
        print(f"Unknown task: {args.task}")


if __name__ == "__main__":
    main()
