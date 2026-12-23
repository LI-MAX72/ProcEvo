import json
import os


INVALID_LABEL = "__INVALID__"


def compute_macro_metrics(predictions, references):
    """Compute accuracy and macro P/R/F1 for single-label predictions."""
    predictions = [str(value) for value in predictions]
    references = [str(value) for value in references]
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    total = len(references)
    correct = sum(pred == gold for pred, gold in zip(predictions, references))
    labels = sorted(set(predictions) | set(references))

    precisions = []
    recalls = []
    f1_scores = []
    for label in labels:
        true_positive = sum(
            pred == label and gold == label
            for pred, gold in zip(predictions, references)
        )
        false_positive = sum(
            pred == label and gold != label
            for pred, gold in zip(predictions, references)
        )
        false_negative = sum(
            pred != label and gold == label
            for pred, gold in zip(predictions, references)
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    class_count = len(labels)
    accuracy = correct / total if total else 0.0
    precision = sum(precisions) / class_count if class_count else 0.0
    recall = sum(recalls) / class_count if class_count else 0.0
    f1 = sum(f1_scores) / class_count if class_count else 0.0

    return {
        "metric_average": "macro",
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def write_metrics_summary(result_path, metrics):
    stem, _ = os.path.splitext(result_path)
    metrics_path = f"{stem}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fd:
        json.dump(metrics, fd, ensure_ascii=False, indent=2)
        fd.write("\n")
    return metrics_path


def print_metrics(metrics):
    print("Accuracy: {:.2f}%".format(metrics["accuracy"] * 100))
    print("Precision (macro): {:.2f}%".format(metrics["precision"] * 100))
    print("Recall (macro): {:.2f}%".format(metrics["recall"] * 100))
    print("F1 (macro): {:.2f}%".format(metrics["f1"] * 100))
