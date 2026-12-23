import os
import json
from tqdm import tqdm
from human_eval.data import write_jsonl, read_problems
import itertools

def run(runner, evaluator, results_dir, mode, data_limit=None):
    """
    Generate HumanEval samples and write them to a JSONL file.

    The runner produces a file for each completion.
    Read the generated code from that file before saving the sample.

    :param runner: Object providing run_reasoning(task_dict).
    :param results_dir: Directory for the generated samples.
    :param mode: Benchmark mode supplied by the caller.
    :param data_limit: Optional limit on the number of tasks.
    """
    num_samples_per_task = 1
    try:
        problems = read_problems()
    except FileNotFoundError as e:
        print(f"错误: 无法找到 HumanEval 数据集。")
        print(f"详情: {e}")
        print("请确保 'human-eval-v2.jsonl.gz' 位于预期的位置 (例如 './human-eval/data/')。")
        return
    except ImportError as e:
        print(f"错误: {e}。请安装 'human_eval' 包: pip install human-eval")
        return

    problem_task_ids = list(problems.keys())
    if data_limit:
        problem_task_ids = problem_task_ids[:data_limit]
    
    total_problems = len(problem_task_ids)
    if total_problems == 0:
        print("没有要处理的问题。")
        return

    total_samples = total_problems * num_samples_per_task
    print(f"正在为 {total_problems} 个 HumanEval 问题中的每一个生成 {num_samples_per_task} 个样本（共 {total_samples} 个）...")

    os.makedirs(results_dir, exist_ok=True)
    result_path = os.path.join(results_dir, "humaneval_samples.jsonl")

    samples = []

    with tqdm(total=total_samples, desc="正在生成样本") as pbar:
        for task_id in problem_task_ids:
            problem = problems[task_id]

            for _ in range(num_samples_per_task):
                # Use the same task schema as SRDD.
                task = {
                    "type": "HE",
                    "Question": problem["prompt"],
                    "id": task_id,
                    "req": "code" # Match the SRDD code task format.
                }
                
                try:
                    completion = runner.run_reasoning(task)
                except Exception as e:
                    print(f"运行任务 {task_id} 时出错: {e}")
                    completion = f"    # Error during generation: {e}"
                # The runner returns the path to the generated code.
                file_path = completion

                try:
                    with open(file_path, "r", encoding="utf-8") as file:
                        content = file.read()
                        print(content)
                except FileNotFoundError:
                    print(f"文件 {file_path} 未找到。")
                except Exception as e:
                    print(f"读取文件时发生错误: {e}")
                # Store the task ID and completion together.
                sample = {
                    "task_id": task_id,
                    "completion": content
                }
                samples.append(sample)
                pbar.update(1)

    try:
        write_jsonl(result_path, samples)
        print(f"\n成功将 {len(samples)} 个样本写入到 {result_path}")
    except Exception as e:
        print(f"\n将结果写入 {result_path} 时出错: {e}")