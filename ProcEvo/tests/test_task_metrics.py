import math

from tasks.metrics import compute_macro_metrics


def test_macro_metrics_all_correct():
    metrics = compute_macro_metrics(["A", "B"], ["A", "B"])
    assert metrics["metric_average"] == "macro"
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_macro_metrics_differ_from_accuracy():
    metrics = compute_macro_metrics(
        ["A", "B", "B", "B"],
        ["A", "A", "B", "B"],
    )
    assert metrics["accuracy"] == 0.75
    assert math.isclose(metrics["precision"], 5 / 6)
    assert math.isclose(metrics["recall"], 3 / 4)
    assert math.isclose(metrics["f1"], 11 / 15)


def test_macro_metrics_empty_input():
    metrics = compute_macro_metrics([], [])
    assert metrics["accuracy"] == 0.0
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_macro_metrics_reject_mismatched_lengths():
    try:
        compute_macro_metrics(["A"], [])
    except ValueError:
        return
    raise AssertionError("expected ValueError")
