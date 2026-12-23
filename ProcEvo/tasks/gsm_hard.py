import os
import json
import pandas as pd
from tqdm import tqdm
from tasks.base.base_task import BaseTask
from tasks.metrics import (
    INVALID_LABEL,
    compute_macro_metrics,
    print_metrics,
    write_metrics_summary,
)


def numeric_label(value):
    """Return a stable class label for an extracted numeric answer."""
    if value is None:
        return INVALID_LABEL
    return format(float(value), ".15g")

def load_dataset(mode, data_limit=None):
    if mode not in ("train", "validation", "test", "tmp"):
        raise ValueError(f"Unsupported GSM-Hard mode {mode!r}. Expected train, validation, test or tmp.")
    path = os.path.join("data", "GSM-Hard", f"{mode}.parquet")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing GSM-Hard {mode} split: {path}")
    data = pd.read_parquet(path)
    data = data.sample(frac=1).reset_index(drop=True)
    return data[:data_limit] if data_limit else data

def format_question(row, idx):
    return {
        "type": "GSM-Hard",
        "Question": "You need to write python program to solve math problems:\n" + row["input"],
        "Answer": row["target"],
        "id": idx
    }

def run(runner, evaluator, results_dir, mode, data_limit=None):
    dataset = load_dataset(mode, data_limit)
    result_path = os.path.join(results_dir, "gsm-hard.jsonl")
    metric_predictions = []
    metric_references = []
    cnt = 0 
    with open(result_path, "w", encoding="utf-8") as fd:
        for idx, row in enumerate(tqdm(dataset.iterrows(), total=len(dataset))):
            print("Processing question ID:", cnt)
            cnt = cnt + 1
            task = format_question(row[1], idx)
            final_ans = runner.run_reasoning(task)
            flag = evaluator.check_gsm8k(final_ans, task["Answer"])
            gold_label = numeric_label(task["Answer"])
            pred_label = numeric_label(evaluator.extract_math_answer(final_ans))
            if flag:
                pred_label = gold_label
            elif pred_label == gold_label:
                pred_label = INVALID_LABEL
            metric_predictions.append(pred_label)
            metric_references.append(gold_label)
            record = {
            "id": task["id"],
            "pred": final_ans,
            "correct": flag
            }
            fd.write(json.dumps(record, ensure_ascii=False) + "\n")
    metrics = compute_macro_metrics(metric_predictions, metric_references)
    write_metrics_summary(result_path, metrics)
    print_metrics(metrics)
