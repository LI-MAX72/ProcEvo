import os
import string
import json
import pandas as pd
from tqdm import tqdm
from tasks.base.base_task import BaseTask
from tasks.evaluator import BenchmarkEvaluator
from tasks.metrics import (
    INVALID_LABEL,
    compute_macro_metrics,
    print_metrics,
    write_metrics_summary,
)

def load_dataset(mode, data_limit=None):
    path = os.path.join("data", "MMLU-Pro", f"{mode}.parquet")
    data = pd.read_parquet(path)
    return data[:data_limit] if data_limit else data

def format_question(task):
    options = [f"{letter}: {op}" for letter, op in zip(string.ascii_uppercase, task["options"])]
    prompt = f"The following are multiple choice questions (with answers) about {task['category']}."
    question = prompt + "\n" + task["question"] + "\n" + " ".join(options)
    return {
        "type": "MMLU-Pro",
        "Question": question,
        "Answer": task["answer"],
        "id": task["question_id"]
    }

def run(runner, evaluator, results_dir, mode, data_limit=None):
    dataset = load_dataset(mode, data_limit)
    result_path = os.path.join(results_dir, f"MMLU-Pro_{mode}_{data_limit}.jsonl")
    metric_predictions = []
    metric_references = []
    cnt = 0
    with open(result_path, "w", encoding="utf-8") as fd:
        for _, row in tqdm(dataset.iterrows(), total=len(dataset)):
            print("Processing question ID:", cnt)
            cnt = cnt + 1
            task = format_question(row)
            final_ans = runner.run_reasoning(task)
            flag = evaluator.check_mmlu(final_ans, task["Answer"])
            gold_label = str(task["Answer"]).strip().upper()
            pred_label = BenchmarkEvaluator.extract_choice_answer(final_ans)
            pred_label = "" if pred_label is None else str(pred_label).strip().upper()
            if flag:
                pred_label = gold_label
            elif pred_label not in string.ascii_uppercase or pred_label == gold_label:
                pred_label = INVALID_LABEL
            metric_predictions.append(pred_label)
            metric_references.append(gold_label)
            record = {
            "id": task["id"],
            "pred": final_ans,
            "gold": task["Answer"],
            "correct": flag
            }
            fd.write(json.dumps(record, ensure_ascii=False) + "\n")
    metrics = compute_macro_metrics(metric_predictions, metric_references)
    write_metrics_summary(result_path, metrics)
    print_metrics(metrics)
