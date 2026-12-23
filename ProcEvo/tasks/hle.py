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
    path = os.path.join("data", "HLE", f"{mode}.parquet")
    data = pd.read_parquet(path)
    return data[:data_limit] if data_limit else data


def format_question(task):
    if task.get("answer_type") not in (None, "multipleChoice"):
        raise ValueError(
            f"Unsupported HLE answer_type={task.get('answer_type')!r}. "
            "Current integration only supports the text multiple-choice subset."
        )
    if task.get("image"):
        raise ValueError(
            "Unsupported HLE sample with non-empty image field. "
            "Current integration only supports the text multiple-choice subset."
        )

    prompt = f"The following are multiple choice questions (with answers) about {task['category']}."
    question = prompt + "\n" + task["question"]
    return {
        "type": "HLE",
        "Question": question,
        "Answer": task["answer"],
        "id": task["id"]
    }


def extract_answer_letter(text: str) -> str:
    answer = BenchmarkEvaluator.extract_choice_answer(text)
    answer = "" if answer is None else str(answer).strip().upper()
    return answer if answer in string.ascii_uppercase else ""


def check_hle(pred: str, gold: str) -> bool:
    return BenchmarkEvaluator.check_choice(pred, gold)


def run(runner, evaluator, results_dir, mode, data_limit=None):
    dataset = load_dataset(mode, data_limit)
    result_path = os.path.join(results_dir, f"HLE_{mode}_{data_limit}.jsonl")

    metric_predictions = []
    metric_references = []
    cnt = 0

    with open(result_path, "w", encoding="utf-8") as fd:
        for _, row in tqdm(dataset.iterrows(), total=len(dataset)):
            print("Processing question ID:", cnt)
            cnt += 1

            task = format_question(row)
            final_ans = runner.run_reasoning(task)
            normalized_pred = extract_answer_letter(final_ans)
            pred_for_eval = normalized_pred or final_ans

            flag = check_hle(pred_for_eval, task["Answer"])
            gold_label = extract_answer_letter(task["Answer"])
            metric_predictions.append(normalized_pred or INVALID_LABEL)
            metric_references.append(gold_label)

            record = {
                "id": task["id"],
                "pred": pred_for_eval,
                "pred_raw": final_ans,
                "gold": task["Answer"],
                "correct": flag
            }
            fd.write(json.dumps(record, ensure_ascii=False) + "\n")

    metrics = compute_macro_metrics(metric_predictions, metric_references)
    write_metrics_summary(result_path, metrics)
    print_metrics(metrics)
