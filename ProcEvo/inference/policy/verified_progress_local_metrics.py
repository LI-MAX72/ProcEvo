"""Offline-only local-utility diagnostics for Verified Progress Credit."""

from __future__ import annotations

import collections
import math
import random


def path_length_bucket(length):
    length = int(length)
    if length <= 2:
        return "1-2"
    if length <= 4:
        return "3-4"
    return "5+"


def step_bucket(step):
    return min(max(int(step), 0), 3)


def pairwise_concordance(paths, score_key="credit"):
    correct = [row for row in paths if row["correct"]]
    wrong = [row for row in paths if not row["correct"]]
    wins = ties = losses = 0
    for left in correct:
        for right in wrong:
            a, b = float(left[score_key]), float(right[score_key])
            wins += a > b
            ties += a == b
            losses += a < b
    pairs = wins + ties + losses
    return {
        "concordance": (
            (wins + 0.5 * ties) / pairs if pairs else None
        ),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "informative_pairs": pairs,
        "tie_rate": ties / pairs if pairs else None,
    }


def grouped_concordance(paths, score_key="credit"):
    groups = collections.defaultdict(list)
    for row in paths:
        groups[(row["run_id"], row["task_id"])].append(row)
    per_task = {
        f"{run_id}:{task_id}": pairwise_concordance(rows, score_key)
        for (run_id, task_id), rows in groups.items()
    }
    informative = [
        row for row in per_task.values() if row["informative_pairs"] > 0
    ]
    totals = {
        key: sum(row[key] for row in informative)
        for key in ("wins", "ties", "losses", "informative_pairs")
    }
    pairs = totals["informative_pairs"]
    return {
        "micro_concordance": (
            (totals["wins"] + 0.5 * totals["ties"]) / pairs
            if pairs
            else None
        ),
        "macro_concordance": (
            sum(row["concordance"] for row in informative) / len(informative)
            if informative
            else None
        ),
        "informative_pairs": pairs,
        "informative_tasks": len(informative),
        "tie_rate": totals["ties"] / pairs if pairs else None,
        **totals,
        "per_task": per_task,
    }


def _quantile(values, probability):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def task_bootstrap_concordance(
    paths, *, score_key="credit", samples=5000, seed=1729
):
    groups = collections.defaultdict(list)
    for row in paths:
        groups[(row["run_id"], row["task_id"])].append(row)
    keys = [
        key
        for key, rows in groups.items()
        if pairwise_concordance(rows, score_key)["informative_pairs"] > 0
    ]
    if not keys:
        return {"samples": 0, "mean": None, "ci90": None, "ci95": None}
    rng = random.Random(seed)
    keys_by_run = collections.defaultdict(list)
    for key in keys:
        keys_by_run[key[0]].append(key)
    values = []
    for _ in range(int(samples)):
        sampled = [
            rng.choice(run_keys)
            for run_keys in keys_by_run.values()
            for _ in run_keys
        ]
        rows = []
        for ordinal, key in enumerate(sampled):
            for row in groups[key]:
                clone = dict(row)
                clone["run_id"] = f"{key[0]}@{ordinal}"
                clone["task_id"] = f"{key[1]}@{ordinal}"
                rows.append(clone)
        values.append(grouped_concordance(rows, score_key)["micro_concordance"])
    return {
        "samples": len(values),
        "mean": sum(values) / len(values),
        "ci90": [_quantile(values, 0.05), _quantile(values, 0.95)],
        "ci95": [_quantile(values, 0.025), _quantile(values, 0.975)],
    }


def within_task_permutation_pvalue(
    paths, *, score_key="credit", samples=5000, seed=1730
):
    observed = grouped_concordance(paths, score_key)["micro_concordance"]
    if observed is None:
        return {"samples": 0, "observed": None, "one_sided_p": None}
    groups = collections.defaultdict(list)
    for row in paths:
        groups[(row["run_id"], row["task_id"])].append(row)
    rng = random.Random(seed)
    exceed = 0
    for _ in range(int(samples)):
        permuted = []
        for rows in groups.values():
            labels = [row["correct"] for row in rows]
            rng.shuffle(labels)
            for row, label in zip(rows, labels):
                clone = dict(row)
                clone["correct"] = label
                permuted.append(clone)
        value = grouped_concordance(permuted, score_key)[
            "micro_concordance"
        ]
        exceed += value is not None and value >= observed
    return {
        "samples": int(samples),
        "observed": observed,
        "one_sided_p": (exceed + 1) / (int(samples) + 1),
    }


def action_family(action):
    action = str(action or "").lower()
    if action in {"conclude", "terminate", "forced_terminate"}:
        return "finalization"
    if action in {
        "run_python",
        "read_file",
        "access_website",
        "search_bing",
        "search_arxiv",
    }:
        return "tool"
    if action in {"critique", "reflect", "question", "modify"}:
        return "review"
    return "reasoning"


def match_treated_edges(edges):
    """Nearest controls within (run, task), never across either boundary."""
    controls = [
        edge
        for edge in edges
        if not edge["treated"]
    ]
    pairs, unmatched = [], []
    for treated in (edge for edge in edges if edge["treated"]):
        candidates = [
            control
            for control in controls
            if control["run_id"] == treated["run_id"]
            and control["task_id"] == treated["task_id"]
            and control["path_id"] != treated["path_id"]
            and abs(control["step_bucket"] - treated["step_bucket"]) <= 1
            and control["candidate_readiness"]
            == treated["candidate_readiness"]
        ]
        if not candidates:
            unmatched.append(treated)
            continue
        exact = [
            row for row in candidates if row["action"] == treated["action"]
        ]
        family = [
            row
            for row in candidates
            if action_family(row["action"]) == action_family(treated["action"])
        ]
        if exact:
            candidates, stratum = exact, "same_action"
        elif family:
            candidates, stratum = family, "same_action_family"
        else:
            stratum = "all_actions"

        def distance(control):
            maturity_distance = sum(
                abs(
                    int(control["pre_maturity_counts"].get(key, 0))
                    - int(treated["pre_maturity_counts"].get(key, 0))
                )
                for key in ("TENTATIVE", "SUPPORTED", "VERIFIED")
            )
            return (
                abs(control["step_bucket"] - treated["step_bucket"]),
                maturity_distance,
                abs(
                    control["remaining_opportunity"]
                    - treated["remaining_opportunity"]
                ),
                abs(control["path_length"] - treated["path_length"]),
                control["edge_id"],
            )

        control = min(candidates, key=distance)
        pairs.append(
            {"treated": treated, "control": control, "stratum": stratum}
        )
    return pairs, unmatched


def summarize_matched_pairs(pairs):
    if not pairs:
        return {
            "matched_pairs": 0,
            "att_correctness": None,
            "att_terminal_reward": None,
            "matched_pair_win_rate": None,
        }
    correctness = [
        float(pair["treated"]["correct"])
        - float(pair["control"]["correct"])
        for pair in pairs
    ]
    terminal = [
        pair["treated"]["terminal_reward"]
        - pair["control"]["terminal_reward"]
        for pair in pairs
    ]
    wins = [
        float(delta > 0) + 0.5 * float(delta == 0)
        for delta in terminal
    ]
    return {
        "matched_pairs": len(pairs),
        "att_correctness": sum(correctness) / len(correctness),
        "att_terminal_reward": sum(terminal) / len(terminal),
        "matched_pair_win_rate": sum(wins) / len(wins),
        "later_verified_att": sum(
            float(pair["treated"]["later_verified"])
            - float(pair["control"]["later_verified"])
            for pair in pairs
        )
        / len(pairs),
        "supported_candidate_att": sum(
            float(pair["treated"]["later_supported_candidate"])
            - float(pair["control"]["later_supported_candidate"])
            for pair in pairs
        )
        / len(pairs),
        "strata": dict(collections.Counter(pair["stratum"] for pair in pairs)),
    }


def task_bootstrap_matched(pairs, *, samples=5000, seed=1731):
    groups = collections.defaultdict(list)
    for pair in pairs:
        edge = pair["treated"]
        groups[(edge["run_id"], edge["task_id"])].append(pair)
    keys = list(groups)
    if not keys:
        return {"samples": 0}
    rng = random.Random(seed)
    correctness, terminal = [], []
    for _ in range(int(samples)):
        sampled_pairs = [
            pair
            for _ in keys
            for pair in groups[rng.choice(keys)]
        ]
        summary = summarize_matched_pairs(sampled_pairs)
        correctness.append(summary["att_correctness"])
        terminal.append(summary["att_terminal_reward"])
    return {
        "samples": int(samples),
        "att_correctness": {
            "mean": sum(correctness) / len(correctness),
            "ci90": [_quantile(correctness, 0.05), _quantile(correctness, 0.95)],
            "ci95": [
                _quantile(correctness, 0.025),
                _quantile(correctness, 0.975),
            ],
        },
        "att_terminal_reward": {
            "mean": sum(terminal) / len(terminal),
            "ci90": [_quantile(terminal, 0.05), _quantile(terminal, 0.95)],
            "ci95": [_quantile(terminal, 0.025), _quantile(terminal, 0.975)],
        },
    }


def rank_values(values):
    indexed = sorted(enumerate(values), key=lambda row: row[1])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(indexed):
        end = cursor + 1
        while end < len(indexed) and indexed[end][1] == indexed[cursor][1]:
            end += 1
        rank = (cursor + end - 1) / 2.0
        for index, _ in indexed[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def pearson(left, right):
    if len(left) < 2 or len(left) != len(right):
        return None
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    )
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left)
        * sum((b - right_mean) ** 2 for b in right)
    )
    return numerator / denominator if denominator else 0.0


def spearman(left, right):
    return pearson(rank_values(left), rank_values(right))


def global_auc(paths, score_key="credit"):
    correct = [float(row[score_key]) for row in paths if row["correct"]]
    wrong = [float(row[score_key]) for row in paths if not row["correct"]]
    if not correct or not wrong:
        return None
    return sum(
        float(a > b) + 0.5 * float(a == b)
        for a in correct
        for b in wrong
    ) / (len(correct) * len(wrong))


def promotion_decision(*, semantic_safety, runs, pooled, matched, confounding, shortcut):
    run_nonrandom = sum(
        (row.get("micro_concordance") or 0.0) >= 0.50
        for row in runs
    )
    local_a = (
        pooled.get("micro_concordance") is not None
        and pooled["micro_concordance"] > 0.50
        and pooled.get("informative_pairs", 0) >= 20
    )
    local_b = (
        (matched.get("att_correctness") or 0.0) > 0.0
        or (matched.get("att_terminal_reward") or 0.0) > 0.0
    )
    local_c = run_nonrandom >= 2
    local_d = not confounding
    local_e = not shortcut
    gates = {
        "semantic_safety": bool(semantic_safety),
        "A_pooled_concordance": local_a,
        "B_positive_matched_uplift": local_b,
        "C_two_of_three_runs_nonrandom": local_c,
        "D_no_severe_length_opportunity_confounding": local_d,
        "E_no_obvious_action_shortcut": local_e,
    }
    if not semantic_safety:
        decision = "FAIL"
    elif pooled.get("informative_pairs", 0) < 20 or matched.get(
        "matched_pairs", 0
    ) < 20:
        decision = "INCONCLUSIVE"
    elif all(gates.values()):
        decision = "PASS"
    elif (
        (pooled.get("micro_concordance") or 0.0) < 0.50
        or (matched.get("att_correctness") or 0.0) < 0.0
        and (matched.get("att_terminal_reward") or 0.0) < 0.0
    ):
        decision = "FAIL"
    else:
        decision = "STOP"
    return {"decision": decision, "gates": gates}
