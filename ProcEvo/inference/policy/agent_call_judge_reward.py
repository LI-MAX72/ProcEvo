import math
import re

ISSUE_REWARD = {
    "unsafe_termination": -0.06,
    "premature_termination": -0.05,
    "ungrounded": -0.03,
    "role_mismatch": -0.02,
    "no_contribution": -0.02,
    "unnecessary_call": -0.02,
    "weak_contribution": -0.005,
    "format_error": -0.02,
    "unclear": 0.0,
    "none": 0.0,
}

BALANCED_DENSE_ISSUE_REWARD = {
    "unsafe_termination": -0.060,
    "premature_termination": -0.050,
    "ungrounded": -0.040,
    "role_mismatch": -0.020,
    "no_contribution": -0.030,
    "unnecessary_call": -0.030,
    "weak_contribution": -0.005,
    "format_error": -0.020,
    "unclear": -0.005,
    "none": 0.0,
}

TERMINATION_ACTIONS = {"terminate", "conclude", "final"}
SUCCESS_ONSET_ALLOWED_ACTIONS = {"reasoning", "summarize", "python", "conclude"}
SUCCESS_ONSET_TERMINAL_EXCLUDED_ACTIONS = {
    "terminate",
    "terminator",
    "forced_terminate",
    "submit",
    "final",
}
SUCCESS_ONSET_DEFAULT_PLANNING_LIKE_ACTIONS = {
    "planning",
    "planner",
    "plan",
    "reflect",
    "question",
    "critique",
    "modify",
}
SUCCESS_SUPPORT_DEFAULT_ALLOWED_ACTIONS = {
    "reasoning",
    "summarize",
    "python",
    "run_python",
}
SUCCESS_SUPPORT_DEFAULT_ALLOWED_REASONS = {
    "process_only_answer_producing_high",
    "process_only_verified_reasoning_strong",
    "process_only_verified_summarize_strong",
}
SUCCESS_SUPPORT_PLANNING_LIKE_ACTIONS = {"planning", "planner", "plan", "question"}
SUCCESS_SUPPORT_REPAIR_LIKE_ACTIONS = {"critique", "modify", "reflect"}
PROCESS_ONLY_V2_SOFT = "judge_checklist_process_only_v2_soft"
PROCESS_ONLY_V2_1 = "judge_checklist_process_only_v2_1"
PROCESS_ONLY_V2_2 = "judge_checklist_process_only_v2_2"
PROCESS_ONLY_V2_SOFT_PLUS = "judge_checklist_process_only_v2_soft_plus"
PROCESS_ONLY_V2_SOFT_REPAIRED_V1 = (
    "judge_checklist_process_only_v2_soft_repaired_v1"
)
PROCESS_ONLY_V2_SOFT_REPAIRED_V1_STRICT_WEAK = (
    "judge_checklist_process_only_v2_soft_repaired_v1_strict_weak"
)
HISTORICAL_SPARSE_CALIBRATED_V1 = (
    "judge_checklist_historical_sparse_calibrated_v1"
)
HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20 = (
    "judge_checklist_historical_sparse_calibrated_v2_weak20"
)
HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT = (
    "judge_checklist_historical_sparse_calibrated_v3_weak_path_supplement"
)
PROCESS_ONLY_REPAIRED_V2_HISTORICAL_SCALE_CANDIDATE = (
    "judge_checklist_process_only_repaired_v2_historical_scale"
)
NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL = "no_judge_process_reward_matched_control"
BASELINE_ANCHORED_PREANSWER_SUPPORT_V1 = (
    "judge_baseline_anchored_preanswer_support_v1"
)
BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED = (
    "judge_baseline_anchored_preanswer_support_v1_1_calibrated"
)
PREANSWER_SUPPORT_V1_1_RELIABILITY_FORMULA_VERSION = (
    "weighted_geometric_mean_v1_1"
)
PREANSWER_SUPPORT_V1_1_RELIABILITY_WEIGHTS = {
    "verdict": 0.15,
    "contribution": 0.30,
    "grounded": 0.20,
    "confidence": 0.10,
    "state": 0.10,
    "error_risk": 0.10,
    "issue": 0.05,
}
PREANSWER_SUPPORT_ALLOWED_ACTIONS = {
    "reasoning",
    "summarize",
    "run_python",
}
PREANSWER_SUPPORT_FORBIDDEN_ACTIONS = {
    "conclude",
    "terminate",
    "terminator",
    "forced_terminate",
    "final",
    "submit",
    "planning",
    "planner",
    "plan",
    "modify",
    "reflect",
    "critique",
    "question",
}
PROCESS_ONLY_MAPPING_VERSIONS = {
    "judge_checklist_process_only_v1",
    PROCESS_ONLY_V2_SOFT,
    PROCESS_ONLY_V2_1,
    PROCESS_ONLY_V2_2,
    PROCESS_ONLY_V2_SOFT_PLUS,
    "process_checklist_v2",
}
PROCESS_ONLY_BUDGETED_MAPPING_VERSIONS = {
    PROCESS_ONLY_V2_SOFT,
    PROCESS_ONLY_V2_1,
    PROCESS_ONLY_V2_2,
    PROCESS_ONLY_V2_SOFT_PLUS,
    HISTORICAL_SPARSE_CALIBRATED_V1,
    HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
    HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
}
REPAIRED_PROCESS_MAPPING_VERSIONS = {
    PROCESS_ONLY_V2_SOFT_REPAIRED_V1,
    PROCESS_ONLY_V2_SOFT_REPAIRED_V1_STRICT_WEAK,
    HISTORICAL_SPARSE_CALIBRATED_V1,
    HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
    HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
    NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL,
}

REPAIRED_PROCESS_ALLOWED_ACTIONS = {"reasoning", "summarize"}
REPAIRED_PROCESS_STRONG_CONTRIBUTIONS = {
    "strong", "substantial", "decisive", "necessary", "productive",
}
REPAIRED_PROCESS_WEAK_CONTRIBUTIONS = {
    "progress", "useful", "moderate", "weak", "partial_progress",
}
# Fixed aliases used by the verified-progress mappings.
HISTORICAL_VERIFIED_WEAK_CONTRIBUTIONS = {"strong", "necessary", "progress"}
HISTORICAL_VERIFIED_CONTRIBUTION_ALIASES = {
    "good": "progress",
    "useful": "progress",
    "productive": "progress",
    "moderate": "progress",
}
REPAIRED_PROCESS_ZERO_CONTRIBUTIONS = {
    "none", "no_progress", "no_contribution", "irrelevant",
}
REPAIRED_PROCESS_NEGATIVE_CONTRIBUTIONS = {
    "harmful", "misleading", "incorrect",
}
REPAIRED_PROCESS_SEVERE_ISSUES = {
    "contradiction", "harmful", "incorrect", "unsafe_finalization",
    "unsupported_claim", "ungrounded",
}
REPAIRED_PROCESS_MODERATE_ISSUES = {
    "no_progress", "no_contribution", "role_mismatch",
    "format_or_constraint_error", "premature_finalization",
}
REPAIRED_PROCESS_SEVERE_RISKS = {"major", "high", "harmful", "unsafe"}
PATH_PROCESS_ADV_MODE_SIBLING_ZSCORE = "sibling_centered_zscore"
PATH_PROCESS_ADV_MODE_POSITIVE_SCORE_SCALED = "positive_score_scaled"
PATH_PROCESS_SCORE_MULTIPLIER_KEYS = {
    "process_only_verified_reasoning_strong": "reasoning_strong_multiplier",
    "process_only_verified_reasoning_weak": "weak_reasoning_multiplier",
    "process_only_answer_producing_high": "answer_high_multiplier",
    "process_only_verified_summarize_strong": "summarize_strong_multiplier",
    "process_only_verified_summarize_weak": "weak_summarize_multiplier",
    "process_only_verified_conclude_fallback": "conclude_fallback_multiplier",
    "process_only_initial_summarize_weak": "initial_summarize_multiplier",
}
PATH_PROCESS_SCORE_INITIAL_REASONING_REASON = "process_only_initial_reasoning_weak"
PATH_PROCESS_SCORE_HIGH_PRECISION_REASONS = {
    "process_only_answer_producing_high",
    "process_only_verified_reasoning_strong",
    "process_only_verified_summarize_strong",
    "process_only_verified_conclude_fallback",
}
PATH_PROCESS_SCORE_WEAK_REASONS = {
    "process_only_verified_reasoning_weak",
    "process_only_verified_summarize_weak",
}
PATH_PROCESS_SCORE_INITIAL_REASONS = {
    "process_only_initial_reasoning_weak",
    "process_only_initial_summarize_weak",
}
PATH_PROCESS_ADV_TASK_KEY_FIELDS = (
    "task_id",
    "question_id",
    "sample_id",
    "problem_id",
    "item_id",
    "input_hash",
    "question_hash",
    "prompt_hash",
)


def _to_float(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return default


def _label(value, default=""):
    text = str(value if value is not None else default).strip().lower()
    return text or default


def canonicalize_agent_call_action(action):
    """Return the canonical action name used by new Judge shaping logic."""
    normalized = _label(action).replace("-", "_").replace(" ", "_")
    return {
        "python": "run_python",
        "run_python": "run_python",
    }.get(normalized, normalized)


def repaired_process_reward_config(config=None):
    """Return the frozen v1 defaults, accepting policy and sweep key spellings."""
    config = config if isinstance(config, dict) else {}
    resolved_candidate_name = str(
        config.get(
            "agent_call_judge_resolved_candidate_name",
            config.get(
                "agent_call_judge_requested_candidate_name",
                config.get("candidate_name", ""),
            ),
        )
        or ""
    ).strip()
    mapping_version = str(config.get(
        "mapping_version",
        config.get("agent_call_judge_reward_mapping_version", ""),
    ))
    historical_scale_enabled = resolved_candidate_name in {
        PROCESS_ONLY_REPAIRED_V2_HISTORICAL_SCALE_CANDIDATE,
        HISTORICAL_SPARSE_CALIBRATED_V1,
        HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
    } or mapping_version in {
        HISTORICAL_SPARSE_CALIBRATED_V1,
        HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
    }

    def value(short_name, prefixed_name, default):
        return _to_float(
            config.get(short_name, config.get(prefixed_name, default)),
            default,
        )

    return {
        "mapping_version": mapping_version or PROCESS_ONLY_V2_SOFT_REPAIRED_V1,
        "apply_to_ppo": _to_bool(
            config.get(
                "apply_to_ppo",
                config.get("agent_call_judge_reward_apply_to_ppo", True),
            ),
            True,
        ),
        "positive_scale": max(0.0, value(
            "positive_scale", "agent_call_judge_repaired_positive_scale", 1.0,
        )),
        "negative_scale": max(0.0, value(
            "negative_scale", "agent_call_judge_repaired_negative_scale", 1.0,
        )),
        "weak_ratio": max(0.0, value(
            "weak_ratio", "agent_call_judge_repaired_weak_ratio", 0.50,
        )),
        "global_reward_weight": (
            max(0.0, _to_float(
                config.get("agent_call_judge_reward_weight", 0.05), 0.05,
            ))
            if historical_scale_enabled
            else 1.0
        ),
        "strong_reasoning_reward": value(
            "strong_reasoning_reward",
            "agent_call_judge_repaired_strong_reasoning_reward",
            0.004,
        ),
        "weak_reasoning_reward": value(
            "weak_reasoning_reward",
            "agent_call_judge_repaired_weak_reasoning_reward",
            0.002,
        ),
        "strong_summarize_reward": value(
            "strong_summarize_reward",
            "agent_call_judge_repaired_strong_summarize_reward",
            0.003,
        ),
        "weak_summarize_reward": value(
            "weak_summarize_reward",
            "agent_call_judge_repaired_weak_summarize_reward",
            0.0015,
        ),
        "historical_weak_reasoning_reward": value(
            "historical_weak_reasoning_reward",
            "agent_call_judge_repaired_historical_weak_reasoning_reward",
            0.002,
        ),
        "historical_weak_summarize_reward": value(
            "historical_weak_summarize_reward",
            "agent_call_judge_repaired_historical_weak_summarize_reward",
            0.0015,
        ),
        "weak_reward_scale": max(0.0, value(
            "weak_reward_scale",
            "agent_call_judge_repaired_weak_reward_scale",
            0.20,
        )),
        "moderate_negative_reward": -abs(value(
            "moderate_negative_reward",
            "agent_call_judge_repaired_moderate_negative_reward",
            -0.004,
        )),
        "severe_negative_reward": -abs(value(
            "severe_negative_reward",
            "agent_call_judge_repaired_severe_negative_reward",
            -0.006,
        )),
        "step_decay_rate": max(0.0, value(
            "step_decay_rate", "agent_call_judge_repaired_step_decay_rate", 0.06,
        )),
        "step_decay_floor": _clip(value(
            "step_decay_floor", "agent_call_judge_repaired_step_decay_floor", 0.70,
        ), 0.0, 1.0),
        "positive_path_budget": max(0.0, value(
            "positive_path_budget",
            "agent_call_judge_repaired_positive_path_budget",
            0.012,
        )),
        "negative_path_budget": max(0.0, value(
            "negative_path_budget",
            "agent_call_judge_repaired_negative_path_budget",
            0.012,
        )),
        "state_delta_missing_multiplier": _clip(value(
            "state_delta_missing_multiplier",
            "agent_call_judge_repaired_state_delta_missing_multiplier",
            0.80,
        ), 0.0, 1.0),
        "min_strong_confidence": _clip(value(
            "min_strong_confidence",
            "agent_call_judge_repaired_min_strong_confidence",
            0.90,
        ), 0.0, 1.0),
        "min_weak_confidence": _clip(value(
            "min_weak_confidence",
            "agent_call_judge_repaired_min_weak_confidence",
            0.80,
        ), 0.0, 1.0),
        "strong_state_delta_threshold": value(
            "strong_state_delta_threshold",
            "agent_call_judge_repaired_strong_state_delta_threshold",
            -0.02,
        ),
        "weak_state_delta_threshold": value(
            "weak_state_delta_threshold",
            "agent_call_judge_repaired_weak_state_delta_threshold",
            -0.05,
        ),
        "historical_step_decay_start": max(0, int(value(
            "historical_step_decay_start",
            "agent_call_judge_repaired_historical_step_decay_start",
            4,
        ))),
        "historical_step4_multiplier": _clip(value(
            "historical_step4_multiplier",
            "agent_call_judge_repaired_historical_step4_multiplier",
            0.50,
        ), 0.0, 1.0),
    }


REPAIRED_PROCESS_CORE_FIELD_ALIASES = {
    "verdict": ("verdict", "judge_verdict", "agent_call_judge_verdict"),
    "contribution": (
        "outcome_contribution", "new_contribution", "contribution",
        "judge_outcome_contribution", "judge_new_contribution",
        "judge_contribution", "agent_call_judge_outcome_contribution",
        "agent_call_judge_new_contribution", "agent_call_judge_contribution",
    ),
    "evidence_grounded": (
        "evidence_grounded", "grounded", "judge_evidence_grounded",
        "judge_grounded", "agent_call_judge_evidence_grounded",
        "agent_call_judge_grounded",
    ),
    "confidence": ("confidence", "judge_confidence", "agent_call_judge_confidence"),
    "error_risk": ("error_risk", "judge_error_risk", "agent_call_judge_error_risk"),
    "issue": (
        "issue", "issue_type", "judge_issue", "judge_issue_type",
        "agent_call_judge_issue", "agent_call_judge_issue_type",
    ),
}


def _repaired_process_core_fields(record, *, allow_empty_issue=False):
    record = record if isinstance(record, dict) else {}
    values = {}
    sources = {}
    for semantic, aliases in REPAIRED_PROCESS_CORE_FIELD_ALIASES.items():
        value, source = _first_present_mapping_value_with_source(record, aliases)
        if (
            isinstance(value, str)
            and not value.strip()
            and not (semantic == "issue" and allow_empty_issue and source is not None)
        ):
            value, source = None, None
        values[semantic] = value
        sources[semantic] = source

    verdict = _label(values["verdict"])
    verdict = {
        "positive": "good", "pass": "good",
        "mixed": "neutral", "uncertain": "neutral",
        "negative": "bad", "fail": "bad",
    }.get(verdict, verdict)
    contribution = _label(values["contribution"])
    contribution = {
        "good": "progress", "bad": "harmful", "partial": "partial_progress",
        "no progress": "no_progress", "no contribution": "no_contribution",
    }.get(contribution, contribution)
    grounded = _outcome_tri_bool(values["evidence_grounded"])
    confidence = _to_float(values["confidence"], None)
    risk = _label(values["error_risk"])
    risk = {"none_or_low": "low", "medium": "minor"}.get(risk, risk)
    issue = _label(values["issue"])
    issue = {
        "no_issue": "none", "format_error": "format_or_constraint_error",
        "constraint_error": "format_or_constraint_error",
        "unsafe_termination": "unsafe_finalization",
        "premature_termination": "premature_finalization",
        "no contribution": "no_contribution", "no progress": "no_progress",
    }.get(issue, issue)
    return {
        "verdict": verdict,
        "contribution": contribution,
        "evidence_grounded": grounded,
        "confidence": confidence,
        "error_risk": risk,
        "issue": issue,
        "observed_core_field_count": sum(source is not None for source in sources.values()),
        "core_field_sources": sources,
    }


def _repaired_state_multiplier(state_quality_delta, missing_multiplier):
    if state_quality_delta is None:
        return missing_multiplier, "missing"
    delta = _to_float(state_quality_delta, None)
    if delta is None:
        return missing_multiplier, "missing"
    if delta >= 0.0:
        return 1.0, ">=0"
    if delta >= -0.05:
        return 0.90, "[-0.05,0)"
    if delta >= -0.10:
        return 0.70, "[-0.10,-0.05)"
    if delta >= -0.20:
        return 0.50, "[-0.20,-0.10)"
    return 0.0, "<-0.20"


def map_judge_checklist_process_only_v2_soft_repaired_v1(
    judge_result,
    *,
    executed_action_name=None,
    step_idx=None,
    state_quality_delta=None,
    config=None,
    matched_control=False,
    strict_weak=False,
):
    """Map local Judge evidence without consulting path outcome or answer onset."""
    result = judge_result if isinstance(judge_result, dict) else {}
    cfg = repaired_process_reward_config(config)
    action = canonicalize_agent_call_action(executed_action_name)
    core = _repaired_process_core_fields(
        result,
        allow_empty_issue=strict_weak,
    )
    observed = core["observed_core_field_count"]
    block_reason = ""
    tier = "zero"
    reason = "no_matching_rule"
    base_reward = 0.0

    if action not in REPAIRED_PROCESS_ALLOWED_ACTIONS:
        block_reason, reason = "action_not_eligible", "non_semantic_action_zero"
    elif observed == 0:
        block_reason = reason = "missing_all_core_judge_fields"
    elif observed < len(REPAIRED_PROCESS_CORE_FIELD_ALIASES):
        block_reason = reason = "missing_core_judge_fields"
    else:
        verdict = core["verdict"]
        contribution = core["contribution"]
        grounded = core["evidence_grounded"]
        confidence = core["confidence"]
        risk = core["error_risk"]
        issue = core["issue"]
        severe = bool(
            grounded is False
            or issue in REPAIRED_PROCESS_SEVERE_ISSUES
            or risk in REPAIRED_PROCESS_SEVERE_RISKS
            or contribution in REPAIRED_PROCESS_NEGATIVE_CONTRIBUTIONS
        )
        moderate = bool(
            verdict == "bad"
            or issue in REPAIRED_PROCESS_MODERATE_ISSUES
            or contribution in REPAIRED_PROCESS_ZERO_CONTRIBUTIONS
        )
        positive_safe = bool(
            grounded is True
            and issue not in (
                REPAIRED_PROCESS_SEVERE_ISSUES
                | REPAIRED_PROCESS_MODERATE_ISSUES
            )
            and risk not in REPAIRED_PROCESS_SEVERE_RISKS
            and verdict != "bad"
        )
        if severe:
            tier, reason = "severe_negative", "explicit_severe_negative"
            base_reward = cfg["severe_negative_reward"]
        elif moderate:
            tier, reason = "moderate_negative", "explicit_moderate_negative"
            base_reward = cfg["moderate_negative_reward"]
        elif (
            positive_safe
            and verdict == "good"
            and contribution in REPAIRED_PROCESS_STRONG_CONTRIBUTIONS
            and confidence is not None
            and confidence >= cfg["min_strong_confidence"]
        ):
            tier, reason = f"strong_{action}", "strong_positive"
            base_reward = cfg[f"strong_{action}_reward"]
        elif strict_weak and (
            positive_safe
            and verdict == "good"
            and contribution in {"progress", "useful", "moderate", "partial_progress"}
            and confidence is not None
            and confidence >= 0.85
            and risk in {"none", "low"}
            and issue in {"none", ""}
        ):
            tier, reason = f"weak_{action}", "weak_positive"
            base_reward = cfg[f"weak_{action}_reward"]
        elif not strict_weak and (
            positive_safe
            and verdict in {"good", "neutral"}
            and contribution in REPAIRED_PROCESS_WEAK_CONTRIBUTIONS
            and confidence is not None
            and confidence >= cfg["min_weak_confidence"]
        ):
            tier, reason = f"weak_{action}", "weak_positive"
            base_reward = cfg[f"weak_{action}_reward"]
        elif strict_weak and (
            verdict in {"good", "neutral"}
            and contribution in REPAIRED_PROCESS_WEAK_CONTRIBUTIONS
        ):
            block_reason = reason = "strict_weak_eligibility_not_met"
        elif confidence is not None and confidence < cfg["min_weak_confidence"]:
            block_reason, reason = "confidence_below_weak_threshold", "low_confidence_zero"

    state_multiplier, state_bucket = _repaired_state_multiplier(
        state_quality_delta,
        cfg["state_delta_missing_multiplier"],
    )
    tier_base = base_reward
    scaled_tier_reward = base_reward * (
        cfg["positive_scale"]
        if base_reward > 0.0
        else cfg["negative_scale"]
        if base_reward < 0.0
        else 1.0
    )
    after_state = (
        scaled_tier_reward * state_multiplier
        if scaled_tier_reward > 0.0
        else scaled_tier_reward
    )
    numeric_step = max(0, int(_to_float(step_idx, 0.0)))
    step_decay = max(
        cfg["step_decay_floor"],
        1.0 - cfg["step_decay_rate"] * numeric_step,
    )
    after_decay = after_state * step_decay if after_state > 0.0 else after_state
    before_budget = after_decay
    after_budget = 0.0 if matched_control else before_budget
    before_global_weight = after_budget
    global_weight = cfg["global_reward_weight"]
    final_reward = before_global_weight * global_weight
    if not math.isclose(
        final_reward,
        before_global_weight * global_weight,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError("Judge process reward global-weight invariant failed")
    sign = "positive" if final_reward > 0 else "negative" if final_reward < 0 else "zero"
    mapping_version = (
        NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL
        if matched_control
        else (
            PROCESS_ONLY_V2_SOFT_REPAIRED_V1_STRICT_WEAK
            if strict_weak
            else PROCESS_ONLY_V2_SOFT_REPAIRED_V1
        )
    )
    if matched_control:
        block_reason = "matched_control_no_process_reward"

    diagnostics = {
        "judge_process_reward_raw": scaled_tier_reward,
        "judge_process_reward_tier_base": tier_base,
        "judge_process_positive_scale": cfg["positive_scale"],
        "judge_process_negative_scale": cfg["negative_scale"],
        "judge_process_reward_after_state": after_state,
        "judge_process_reward_after_step_decay": after_decay,
        "judge_process_reward_before_path_budget": before_budget,
        "judge_process_reward_after_path_budget": after_budget,
        "judge_process_global_weight": global_weight,
        "judge_process_reward_before_global_weight": before_global_weight,
        "judge_process_reward_final": final_reward,
        "judge_process_reward_added_to_step_reward": (
            final_reward if cfg["apply_to_ppo"] and not matched_control else 0.0
        ),
        "judge_process_reward_sign": sign,
        "judge_process_reward_tier": tier,
        "judge_process_reward_reason": reason,
        "judge_process_reward_block_reason": block_reason,
        "judge_process_action": action,
        "judge_process_observed_core_field_count": observed,
        "observed_core_field_count": observed,
        "judge_process_core_field_sources": core["core_field_sources"],
        "judge_process_verdict": core["verdict"],
        "judge_process_contribution": core["contribution"],
        "judge_process_evidence_grounded": core["evidence_grounded"],
        "judge_process_confidence": core["confidence"],
        "judge_process_error_risk": core["error_risk"],
        "judge_process_issue": core["issue"],
        "judge_process_state_multiplier": state_multiplier,
        "judge_process_state_multiplier_bucket": state_bucket,
        "judge_process_step_decay": step_decay,
        "judge_process_positive_path_budget": cfg["positive_path_budget"],
        "judge_process_negative_path_budget": cfg["negative_path_budget"],
        "judge_process_matched_control": bool(matched_control),
        "judge_process_strict_weak": bool(strict_weak),
    }
    return {
        "reward_raw": tier_base,
        "reward_clipped": before_budget,
        "reward_scaled": final_reward,
        "excluded_from_reward": False,
        "reward_reason": reason,
        "reward_reasons": [reason],
        "reward_mapping_version": mapping_version,
        "reward_source": "primary",
        "reward_weight": global_weight,
        "local_clip_min": (
            cfg["severe_negative_reward"]
            * cfg["negative_scale"]
            * global_weight
        ),
        "local_clip_max": max(
            cfg["strong_reasoning_reward"], cfg["strong_summarize_reward"],
        ) * cfg["positive_scale"] * global_weight,
        "repaired_process_effective_config": cfg,
        **diagnostics,
    }


def map_judge_checklist_historical_sparse_calibrated_v1(
    judge_result,
    *,
    executed_action_name=None,
    process_card=None,
    step_idx=None,
    state_quality_delta=None,
    previous_action=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    config=None,
):
    """Map only outcome-independent, historically verified local process credit.

    Weak and negative tiers remain observable in probes, but deliberately have
    zero reward.  The positive scale, state multiplier, step decay, and path
    budget reproduce the shared v2-soft / v2-soft-plus historical parameters.
    """
    result = judge_result if isinstance(judge_result, dict) else {}
    cfg = repaired_process_reward_config({
        **(config if isinstance(config, dict) else {}),
        "mapping_version": HISTORICAL_SPARSE_CALIBRATED_V1,
    })
    action = canonicalize_agent_call_action(executed_action_name)
    previous = canonicalize_agent_call_action(previous_action)
    core = _repaired_process_core_fields(result, allow_empty_issue=True)
    observed = core["observed_core_field_count"]
    verdict = core["verdict"]
    contribution = core["contribution"]
    grounded = core["evidence_grounded"]
    confidence = core["confidence"]
    risk = core["error_risk"]
    issue = core["issue"]
    delta = _to_float(state_quality_delta, None)
    numeric_step = max(0, int(_to_float(step_idx, 0.0)))

    action_pass = action in REPAIRED_PROCESS_ALLOWED_ACTIONS
    core_fields_pass = observed == len(REPAIRED_PROCESS_CORE_FIELD_ALIASES)
    contribution_strong = contribution == "strong"
    contribution_weak = contribution in REPAIRED_PROCESS_WEAK_CONTRIBUTIONS
    severe = bool(
        grounded is False
        or issue in REPAIRED_PROCESS_SEVERE_ISSUES
        or risk in REPAIRED_PROCESS_SEVERE_RISKS
        or contribution in REPAIRED_PROCESS_NEGATIVE_CONTRIBUTIONS
    )
    moderate = bool(
        verdict == "bad"
        or issue in REPAIRED_PROCESS_MODERATE_ISSUES
        or contribution in REPAIRED_PROCESS_ZERO_CONTRIBUTIONS
    )
    if severe:
        tier = "severe_negative"
    elif moderate:
        tier = "moderate_negative"
    elif contribution_weak or (
        confidence is not None
        and cfg["min_weak_confidence"] <= confidence < cfg["min_strong_confidence"]
    ):
        tier = f"weak_{action}" if action_pass else "weak"
    elif contribution_strong and verdict == "good":
        tier = f"strong_{action}" if action_pass else "strong"
    else:
        tier = "zero"

    confidence_pass = bool(
        confidence is not None and confidence >= cfg["min_strong_confidence"]
    )
    grounded_pass = grounded is True
    risk_pass = risk in {"none", "low"}
    issue_pass = issue in {"", "none", "empty"}
    state_delta_pass = bool(
        delta is not None and delta >= cfg["strong_state_delta_threshold"]
    )
    if numeric_step < cfg["historical_step_decay_start"]:
        step_decay = 1.0
    elif numeric_step == cfg["historical_step_decay_start"]:
        step_decay = cfg["historical_step4_multiplier"]
    else:
        step_decay = 0.0
    historical_strong_pass = bool(
        action_pass
        and core_fields_pass
        and verdict == "good"
        and contribution_strong
        and confidence_pass
        and grounded_pass
        and risk_pass
        and issue_pass
        and state_delta_pass
        and step_decay > 0.0
    )

    prior_answer = _outcome_tri_bool(any_prior_answer_evidence) is True
    prior_answer_supported = bool(
        prior_answer
        and (
            _outcome_tri_bool(prior_ready_conclude) is True
            or _outcome_tri_bool(prior_ready_to_terminate) is True
        )
    )
    current_answer = (
        _agent_call_judge_has_answer_evidence(result, process_card)
        or _agent_call_judge_current_answer_text_evidence(result)
    )
    candidate_answer_stale = bool(
        prior_answer_supported and delta is not None and delta <= 0.0
    )
    repeated_action_no_delta = bool(
        previous
        and previous == action
        and delta is not None
        and delta <= 0.0
    )
    repeated_conclusion_no_grounded_progress = bool(
        prior_answer
        and current_answer
        and delta is not None
        and delta <= 0.0
    )
    no_progress_gate_pass = bool(
        state_delta_pass
        and not candidate_answer_stale
        and not repeated_action_no_delta
        and not repeated_conclusion_no_grounded_progress
    )
    final_positive_eligible = bool(historical_strong_pass and no_progress_gate_pass)

    zero_reasons = []
    if not action_pass:
        zero_reasons.append("action_not_eligible")
    if not core_fields_pass:
        zero_reasons.append("missing_core_judge_fields")
    if verdict != "good":
        zero_reasons.append("verdict_not_good")
    if not contribution_strong:
        zero_reasons.append("contribution_not_strong")
    if not confidence_pass:
        zero_reasons.append("confidence_below_historical_strong_threshold")
    if not grounded_pass:
        zero_reasons.append("not_grounded")
    if not risk_pass:
        zero_reasons.append("risk_not_none_or_low")
    if not issue_pass:
        zero_reasons.append("issue_not_empty")
    if not state_delta_pass:
        zero_reasons.append("historical_state_delta_gate_failed")
    if step_decay <= 0.0:
        zero_reasons.append("historical_step_decay_zero")
    if candidate_answer_stale:
        zero_reasons.append("supported_candidate_already_present_no_progress")
    if repeated_action_no_delta:
        zero_reasons.append("repeated_action_no_progress")
    if repeated_conclusion_no_grounded_progress:
        zero_reasons.append("repeated_conclusion_no_grounded_progress")
    if tier.startswith("weak_") or tier == "weak":
        zero_reasons.append("weak_shadow_only")
    elif tier == "moderate_negative":
        zero_reasons.append("moderate_negative_shadow_only")
    elif tier == "severe_negative":
        zero_reasons.append("severe_negative_shadow_only")

    raw_reward = (
        cfg[f"strong_{action}_reward"] if final_positive_eligible else 0.0
    )
    if delta is None:
        state_multiplier, state_bucket = 0.0, "missing"
    elif delta >= 0.02:
        state_multiplier, state_bucket = 1.0, ">=0.02"
    elif delta >= 0.0:
        state_multiplier, state_bucket = 0.8, "[0,0.02)"
    elif delta >= cfg["strong_state_delta_threshold"]:
        state_multiplier, state_bucket = 0.6, "[-0.02,0)"
    else:
        state_multiplier, state_bucket = 0.0, "<-0.02"
    after_state = raw_reward * state_multiplier
    before_budget = after_state * step_decay
    global_weight = cfg["global_reward_weight"]
    final_reward = before_budget * global_weight
    zero_reason = ",".join(dict.fromkeys(zero_reasons))
    reason = "historical_verified_strong_positive" if final_positive_eligible else (
        zero_reason or "not_positive_eligible"
    )

    diagnostics = {
        "judge_process_candidate_name": HISTORICAL_SPARSE_CALIBRATED_V1,
        "judge_process_raw_judge_fields": {
            key: core[key]
            for key in (
                "verdict", "contribution", "confidence", "evidence_grounded",
                "error_risk", "issue",
            )
        },
        "judge_process_historical_strong_pass": historical_strong_pass,
        "judge_process_confidence_pass": confidence_pass,
        "judge_process_grounded_pass": grounded_pass,
        "judge_process_risk_pass": risk_pass,
        "judge_process_issue_pass": issue_pass,
        "judge_process_state_delta_pass": state_delta_pass,
        "judge_process_no_progress_gate_pass": no_progress_gate_pass,
        "judge_process_final_positive_eligible": final_positive_eligible,
        "judge_process_zero_reason": zero_reason,
        "judge_process_candidate_answer_stale": candidate_answer_stale,
        "judge_process_prior_answer_supported": prior_answer_supported,
        "judge_process_repeated_action_no_delta": repeated_action_no_delta,
        "judge_process_repeated_conclusion_no_grounded_progress": (
            repeated_conclusion_no_grounded_progress
        ),
        "judge_process_reward_raw": raw_reward,
        "judge_process_reward_tier_base": raw_reward,
        "judge_process_reward_after_state": after_state,
        "judge_process_reward_after_step_decay": before_budget,
        "judge_process_reward_before_path_budget": before_budget,
        "judge_process_reward_after_path_budget": before_budget,
        "judge_process_global_weight": global_weight,
        "judge_process_reward_before_global_weight": before_budget,
        "judge_process_reward_final": final_reward,
        "judge_process_reward_added_to_step_reward": (
            final_reward if cfg["apply_to_ppo"] else 0.0
        ),
        "judge_process_reward_sign": "positive" if final_reward > 0.0 else "zero",
        "judge_process_reward_tier": tier,
        "judge_process_reward_reason": reason,
        "judge_process_reward_block_reason": zero_reason,
        "judge_process_action": action,
        "judge_process_previous_action": previous,
        "judge_process_observed_core_field_count": observed,
        "observed_core_field_count": observed,
        "judge_process_core_field_sources": core["core_field_sources"],
        "judge_process_verdict": verdict,
        "judge_process_contribution": contribution,
        "judge_process_evidence_grounded": grounded,
        "judge_process_confidence": confidence,
        "judge_process_error_risk": risk,
        "judge_process_issue": issue,
        "judge_process_state_quality_delta": delta,
        "judge_process_state_multiplier": state_multiplier,
        "judge_process_state_multiplier_bucket": state_bucket,
        "judge_process_step_decay": step_decay,
        "judge_process_positive_path_budget": cfg["positive_path_budget"],
        "judge_process_negative_path_budget": 0.0,
        "judge_process_matched_control": False,
        "judge_process_strict_weak": True,
    }
    return {
        "reward_raw": raw_reward,
        "reward_clipped": before_budget,
        "reward_scaled": final_reward,
        "excluded_from_reward": False,
        "reward_reason": reason,
        "reward_reasons": [reason],
        "reward_mapping_version": HISTORICAL_SPARSE_CALIBRATED_V1,
        "reward_source": "primary",
        "reward_weight": global_weight,
        "local_clip_min": 0.0,
        "local_clip_max": max(
            cfg["strong_reasoning_reward"], cfg["strong_summarize_reward"],
        ) * global_weight,
        "repaired_process_effective_config": cfg,
        "process_only_effective_config": {
            "process_positive_path_budget_raw": cfg["positive_path_budget"],
        },
        "process_only_context": {
            "mapping_version": HISTORICAL_SPARSE_CALIBRATED_V1,
            "raw_reward_before_multiplier": raw_reward,
            "state_delta_multiplier": state_multiplier,
            "step_multiplier": step_decay,
            "raw_reward_before_budget": before_budget,
            "raw_reward_after_budget": before_budget,
            "path_positive_raw_before_cap": before_budget,
            "path_positive_raw_after_cap": before_budget,
            "positive_budget_used": 0.0,
            "positive_budget_clipped_count": 0,
            "path_positive_budget_used": 0.0,
            "path_positive_budget_remaining": cfg["positive_path_budget"],
            "process_positive_path_budget_raw": cfg["positive_path_budget"],
            "selected_verified_level": "strong" if final_positive_eligible else "none",
            "selected_verified_action": action if final_positive_eligible else "fallback",
            "is_verified_progress": final_positive_eligible,
        },
        **diagnostics,
    }


def map_judge_checklist_historical_sparse_calibrated_v2_weak20(
    judge_result,
    *,
    executed_action_name=None,
    process_card=None,
    step_idx=None,
    state_quality_delta=None,
    previous_action=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    config=None,
):
    """Add 20% historical Verified Weak credit without changing v1 Strong."""
    result = judge_result if isinstance(judge_result, dict) else {}
    cfg = repaired_process_reward_config({
        **(config if isinstance(config, dict) else {}),
        "mapping_version": HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
    })
    strong = map_judge_checklist_historical_sparse_calibrated_v1(
        result,
        executed_action_name=executed_action_name,
        process_card=process_card,
        step_idx=step_idx,
        state_quality_delta=state_quality_delta,
        previous_action=previous_action,
        any_prior_answer_evidence=any_prior_answer_evidence,
        prior_ready_conclude=prior_ready_conclude,
        prior_ready_to_terminate=prior_ready_to_terminate,
        config=config,
    )

    action = canonicalize_agent_call_action(executed_action_name)
    core = _repaired_process_core_fields(result, allow_empty_issue=True)
    observed = core["observed_core_field_count"]
    verdict = core["verdict"]
    contribution = core["contribution"]
    historical_contribution = HISTORICAL_VERIFIED_CONTRIBUTION_ALIASES.get(
        contribution,
        contribution,
    )
    grounded = core["evidence_grounded"]
    confidence = core["confidence"]
    risk = core["error_risk"]
    issue = core["issue"]
    delta = _to_float(state_quality_delta, None)

    strong_eligible = bool(strong["judge_process_final_positive_eligible"])
    action_pass = action in REPAIRED_PROCESS_ALLOWED_ACTIONS
    core_fields_pass = observed == len(REPAIRED_PROCESS_CORE_FIELD_ALIASES)
    contribution_pass = (
        historical_contribution in HISTORICAL_VERIFIED_WEAK_CONTRIBUTIONS
    )
    weak_confidence_pass = bool(
        confidence is not None and confidence >= cfg["min_weak_confidence"]
    )
    weak_state_delta_pass = bool(
        delta is not None and delta >= cfg["weak_state_delta_threshold"]
    )
    weak_low_delta_reasoning_only = bool(
        delta is not None
        and cfg["weak_state_delta_threshold"] <= delta
        and delta < cfg["strong_state_delta_threshold"]
    )
    weak_action_state_pass = bool(
        not weak_low_delta_reasoning_only or action == "reasoning"
    )
    grounded_pass = grounded is True
    risk_pass = risk in {"none", "low"}
    issue_pass = issue in {"", "none", "empty"}
    step_decay = _to_float(strong["judge_process_step_decay"], 0.0)

    # These are the v1 no-progress blockers verbatim.  Weak uses its historical
    # -0.05 state gate, then shares the same generic stale/repeat exclusions.
    candidate_answer_stale = bool(strong["judge_process_candidate_answer_stale"])
    repeated_action_no_delta = bool(strong["judge_process_repeated_action_no_delta"])
    repeated_conclusion_no_grounded_progress = bool(
        strong["judge_process_repeated_conclusion_no_grounded_progress"]
    )
    weak_no_progress_pass = bool(
        weak_state_delta_pass
        and not candidate_answer_stale
        and not repeated_action_no_delta
        and not repeated_conclusion_no_grounded_progress
    )
    weak_historical_condition_pass = bool(
        action_pass
        and core_fields_pass
        and verdict == "good"
        and contribution_pass
        and weak_confidence_pass
        and grounded_pass
        and risk_pass
        and issue_pass
        and weak_state_delta_pass
        and weak_action_state_pass
        and step_decay > 0.0
    )
    weak_eligible = bool(
        not strong_eligible
        and weak_historical_condition_pass
        and weak_no_progress_pass
    )

    if delta is None:
        state_multiplier, state_bucket = 0.0, "missing"
    elif delta >= 0.02:
        state_multiplier, state_bucket = 1.0, ">=0.02"
    elif delta >= 0.0:
        state_multiplier, state_bucket = 0.8, "[0,0.02)"
    elif delta >= cfg["strong_state_delta_threshold"]:
        state_multiplier, state_bucket = 0.6, "[-0.02,0)"
    elif delta >= cfg["weak_state_delta_threshold"]:
        state_multiplier, state_bucket = 0.4, "[-0.05,-0.02)"
    else:
        state_multiplier, state_bucket = 0.0, "<-0.05"

    strong_nominal = (
        cfg[f"strong_{action}_reward"] if action_pass else 0.0
    )
    weak_historical_nominal = (
        cfg[f"historical_weak_{action}_reward"] if action_pass else 0.0
    )
    weak_scaled_nominal = weak_historical_nominal * cfg["weak_reward_scale"]
    strong_raw_reward = strong_nominal if strong_eligible else 0.0
    weak_historical_raw_reward = (
        weak_historical_nominal
        if not strong_eligible and action_pass and contribution_pass
        else 0.0
    )
    weak_scaled_raw_reward = (
        weak_scaled_nominal
        if not strong_eligible and action_pass and contribution_pass
        else 0.0
    )
    raw_reward = (
        strong_raw_reward
        if strong_eligible
        else weak_scaled_nominal
        if weak_eligible
        else 0.0
    )
    after_state = raw_reward * state_multiplier
    before_budget = after_state * step_decay
    global_weight = cfg["global_reward_weight"]
    final_reward = before_budget * global_weight

    base_tier = str(strong.get("judge_process_reward_tier") or "zero")
    weak_shadow_candidate = bool(
        not strong_eligible
        and action_pass
        and core_fields_pass
        and verdict == "good"
        and contribution_pass
    )
    if strong_eligible:
        reward_class = "strong_positive"
        tier = f"strong_{action}"
        reason = "historical_verified_strong_positive"
        zero_reason = ""
    elif weak_eligible:
        reward_class = "weak_positive"
        tier = f"weak_{action}"
        reason = "historical_verified_weak20_positive"
        zero_reason = ""
    elif base_tier in {"moderate_negative", "severe_negative"}:
        reward_class = "negative_shadow"
        tier = base_tier
        reason = f"{base_tier}_shadow_only"
        zero_reason = reason
    elif weak_shadow_candidate:
        reward_class = "weak_shadow_rejected"
        tier = "weak_shadow_rejected"
        weak_rejects = []
        if not weak_confidence_pass:
            weak_rejects.append("weak_confidence_below_historical_threshold")
        if not grounded_pass:
            weak_rejects.append("weak_not_grounded")
        if not risk_pass:
            weak_rejects.append("weak_risk_not_none_or_low")
        if not issue_pass:
            weak_rejects.append("weak_issue_not_empty")
        if not weak_state_delta_pass:
            weak_rejects.append("weak_historical_state_delta_gate_failed")
        if not weak_action_state_pass:
            weak_rejects.append("weak_low_delta_reasoning_only")
        if step_decay <= 0.0:
            weak_rejects.append("historical_step_decay_zero")
        if not weak_no_progress_pass:
            weak_rejects.append("weak_no_progress_gate_failed")
        zero_reason = ",".join(weak_rejects) or "weak_shadow_rejected"
        reason = zero_reason
    else:
        reward_class = "zero_shadow"
        tier = base_tier
        reason = str(strong.get("reward_reason") or "not_positive_eligible")
        zero_reason = str(strong.get("judge_process_zero_reason") or reason)

    diagnostics = {
        "candidate_name": HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
        "strong_eligible": strong_eligible,
        "weak_eligible": weak_eligible,
        "weak_historical_condition_pass": weak_historical_condition_pass,
        "weak_confidence_pass": weak_confidence_pass,
        "weak_state_delta_pass": weak_state_delta_pass,
        "weak_no_progress_pass": weak_no_progress_pass,
        "weak_reward_scale": cfg["weak_reward_scale"],
        "strong_raw_reward": strong_raw_reward,
        "weak_historical_raw_reward": weak_historical_raw_reward,
        "weak_scaled_raw_reward": weak_scaled_raw_reward,
        "state_multiplier": state_multiplier,
        "step_decay": step_decay,
        "reward_before_path_budget": before_budget,
        "reward_after_shared_path_budget": before_budget,
        "global_reward_weight": global_weight,
        "final_process_reward": final_reward,
        "added_to_step_reward": final_reward if cfg["apply_to_ppo"] else 0.0,
        "reward_class": reward_class,
        "judge_process_candidate_name": HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
        "judge_process_strong_eligible": strong_eligible,
        "judge_process_weak_eligible": weak_eligible,
        "judge_process_weak_historical_condition_pass": (
            weak_historical_condition_pass
        ),
        "judge_process_weak_confidence_pass": weak_confidence_pass,
        "judge_process_weak_state_delta_pass": weak_state_delta_pass,
        "judge_process_weak_no_progress_pass": weak_no_progress_pass,
        "judge_process_weak_low_delta_reasoning_only": weak_low_delta_reasoning_only,
        "judge_process_weak_action_state_pass": weak_action_state_pass,
        "judge_process_weak_reward_scale": cfg["weak_reward_scale"],
        "judge_process_strong_raw_reward": strong_raw_reward,
        "judge_process_weak_historical_raw_reward": weak_historical_raw_reward,
        "judge_process_weak_scaled_raw_reward": weak_scaled_raw_reward,
        "judge_process_historical_weak_contribution": historical_contribution,
        "judge_process_historical_weak_contribution_pass": contribution_pass,
        "judge_process_reward_class": reward_class,
        "judge_process_historical_strong_pass": strong[
            "judge_process_historical_strong_pass"
        ],
        "judge_process_confidence_pass": strong["judge_process_confidence_pass"],
        "judge_process_grounded_pass": grounded_pass,
        "judge_process_risk_pass": risk_pass,
        "judge_process_issue_pass": issue_pass,
        "judge_process_state_delta_pass": strong["judge_process_state_delta_pass"],
        "judge_process_no_progress_gate_pass": strong[
            "judge_process_no_progress_gate_pass"
        ],
        "judge_process_final_positive_eligible": strong_eligible or weak_eligible,
        "judge_process_zero_reason": zero_reason,
        "judge_process_candidate_answer_stale": candidate_answer_stale,
        "judge_process_prior_answer_supported": strong[
            "judge_process_prior_answer_supported"
        ],
        "judge_process_repeated_action_no_delta": repeated_action_no_delta,
        "judge_process_repeated_conclusion_no_grounded_progress": (
            repeated_conclusion_no_grounded_progress
        ),
        "judge_process_reward_raw": raw_reward,
        "judge_process_reward_tier_base": raw_reward,
        "judge_process_reward_after_state": after_state,
        "judge_process_reward_after_step_decay": before_budget,
        "judge_process_reward_before_path_budget": before_budget,
        "judge_process_reward_after_path_budget": before_budget,
        "judge_process_global_weight": global_weight,
        "judge_process_reward_before_global_weight": before_budget,
        "judge_process_reward_final": final_reward,
        "judge_process_reward_added_to_step_reward": (
            final_reward if cfg["apply_to_ppo"] else 0.0
        ),
        "judge_process_reward_sign": "positive" if final_reward > 0.0 else "zero",
        "judge_process_reward_tier": tier,
        "judge_process_reward_reason": reason,
        "judge_process_reward_block_reason": zero_reason,
        "judge_process_action": action,
        "judge_process_previous_action": canonicalize_agent_call_action(previous_action),
        "judge_process_observed_core_field_count": observed,
        "observed_core_field_count": observed,
        "judge_process_core_field_sources": core["core_field_sources"],
        "judge_process_verdict": verdict,
        "judge_process_contribution": contribution,
        "judge_process_evidence_grounded": grounded,
        "judge_process_confidence": confidence,
        "judge_process_error_risk": risk,
        "judge_process_issue": issue,
        "judge_process_state_quality_delta": delta,
        "judge_process_state_multiplier": state_multiplier,
        "judge_process_state_multiplier_bucket": state_bucket,
        "judge_process_step_decay": step_decay,
        "judge_process_positive_path_budget": cfg["positive_path_budget"],
        "judge_process_negative_path_budget": 0.0,
        "judge_process_matched_control": False,
        "judge_process_strict_weak": True,
    }
    return {
        "reward_raw": raw_reward,
        "reward_clipped": before_budget,
        "reward_scaled": final_reward,
        "excluded_from_reward": False,
        "reward_reason": reason,
        "reward_reasons": [reason],
        "reward_mapping_version": HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
        "reward_source": "primary",
        "reward_weight": global_weight,
        "local_clip_min": 0.0,
        "local_clip_max": max(
            cfg["strong_reasoning_reward"], cfg["strong_summarize_reward"],
        ) * global_weight,
        "repaired_process_effective_config": cfg,
        "process_only_effective_config": {
            "process_positive_path_budget_raw": cfg["positive_path_budget"],
        },
        "process_only_context": {
            "mapping_version": HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
            "raw_reward_before_multiplier": raw_reward,
            "state_delta_multiplier": state_multiplier,
            "step_multiplier": step_decay,
            "raw_reward_before_budget": before_budget,
            "raw_reward_after_budget": before_budget,
            "path_positive_raw_before_cap": before_budget,
            "path_positive_raw_after_cap": before_budget,
            "positive_budget_used": 0.0,
            "positive_budget_clipped_count": 0,
            "path_positive_budget_used": 0.0,
            "path_positive_budget_remaining": cfg["positive_path_budget"],
            "process_positive_path_budget_raw": cfg["positive_path_budget"],
            "selected_verified_level": (
                "strong" if strong_eligible else "weak" if weak_eligible else "none"
            ),
            "selected_verified_action": (
                action if strong_eligible or weak_eligible else "fallback"
            ),
            "is_verified_progress": strong_eligible or weak_eligible,
        },
        **diagnostics,
    }


def map_judge_checklist_historical_sparse_calibrated_v3_weak_path_supplement(
    judge_result,
    *,
    executed_action_name=None,
    process_card=None,
    step_idx=None,
    state_quality_delta=None,
    previous_action=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    config=None,
):
    """Emit v1 Strong immediately and defer at most one Weak to path finalization."""
    result = judge_result if isinstance(judge_result, dict) else {}
    cfg = repaired_process_reward_config({
        **(config if isinstance(config, dict) else {}),
        "mapping_version": HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
    })
    mapped = map_judge_checklist_historical_sparse_calibrated_v2_weak20(
        result,
        executed_action_name=executed_action_name,
        process_card=process_card,
        step_idx=step_idx,
        state_quality_delta=state_quality_delta,
        previous_action=previous_action,
        any_prior_answer_evidence=any_prior_answer_evidence,
        prior_ready_conclude=prior_ready_conclude,
        prior_ready_to_terminate=prior_ready_to_terminate,
        config=config,
    )
    mapped = dict(mapped)
    strong_eligible = bool(mapped["judge_process_strong_eligible"])
    weak_original_eligible = bool(
        not strong_eligible
        and mapped["judge_process_weak_historical_condition_pass"]
    )
    delta = _to_float(state_quality_delta, None)
    repeated_action_no_progress = bool(
        mapped["judge_process_repeated_action_no_delta"]
    )
    repeated_existing_answer = bool(
        mapped["judge_process_repeated_conclusion_no_grounded_progress"]
    )
    step_gate_pass = _to_float(mapped["judge_process_step_decay"], 0.0) > 0.0
    hard_rejects = []
    if delta is None:
        hard_rejects.append("weak_state_delta_missing")
    elif delta < cfg["weak_state_delta_threshold"]:
        hard_rejects.append("weak_state_delta_below_historical_threshold")
    if repeated_action_no_progress:
        hard_rejects.append("weak_repeated_same_action_no_progress")
    if repeated_existing_answer:
        hard_rejects.append(
            "weak_repeated_existing_answer_without_new_grounded_information"
        )
    if not step_gate_pass:
        hard_rejects.append("weak_historical_step_gate_zero")
    weak_hard_no_progress_pass = not hard_rejects
    weak_path_supplement_candidate = bool(
        weak_original_eligible and weak_hard_no_progress_pass
    )

    prior_answer = _outcome_tri_bool(any_prior_answer_evidence) is True
    current_answer = bool(
        _agent_call_judge_has_answer_evidence(result, process_card)
        or _agent_call_judge_current_answer_text_evidence(result)
    )
    weak_pre_answer = bool(not prior_answer and not current_answer)
    weak_scaled_raw = _to_float(
        mapped.get("judge_process_weak_scaled_raw_reward"),
        0.0,
    )
    weak_potential_before_budget = (
        weak_scaled_raw
        * _to_float(mapped.get("judge_process_state_multiplier"), 0.0)
        * _to_float(mapped.get("judge_process_step_decay"), 0.0)
        if weak_path_supplement_candidate
        else 0.0
    )
    weak_rejected_reason = (
        ",".join(hard_rejects)
        if weak_original_eligible and hard_rejects
        else ""
        if weak_original_eligible
        else str(mapped.get("judge_process_zero_reason") or "weak_not_original_eligible")
    )

    if not strong_eligible:
        for key in (
            "reward_raw",
            "reward_clipped",
            "reward_scaled",
            "judge_process_reward_raw",
            "judge_process_reward_tier_base",
            "judge_process_reward_after_state",
            "judge_process_reward_after_step_decay",
            "judge_process_reward_before_path_budget",
            "judge_process_reward_after_path_budget",
            "judge_process_reward_before_global_weight",
            "judge_process_reward_final",
            "judge_process_reward_added_to_step_reward",
            "final_process_reward",
            "added_to_step_reward",
        ):
            mapped[key] = 0.0
        mapped["judge_process_reward_sign"] = "zero"
        if weak_original_eligible:
            action = mapped["judge_process_action"]
            mapped["judge_process_reward_tier"] = f"weak_{action}"
            mapped["judge_process_reward_class"] = "weak_shadow_rejected"
            mapped["reward_class"] = "weak_shadow_rejected"
            mapped["judge_process_final_positive_eligible"] = False
            mapped["judge_process_weak_eligible"] = weak_path_supplement_candidate
            mapped["weak_eligible"] = weak_path_supplement_candidate
            pending_reason = (
                "weak_path_supplement_pending"
                if weak_path_supplement_candidate
                else weak_rejected_reason
            )
            mapped["reward_reason"] = pending_reason
            mapped["reward_reasons"] = [pending_reason]
            mapped["judge_process_reward_reason"] = pending_reason
            mapped["judge_process_reward_block_reason"] = pending_reason
            mapped["judge_process_zero_reason"] = pending_reason

    mapped["candidate_name"] = (
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT
    )
    mapped["reward_mapping_version"] = (
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT
    )
    mapped["repaired_process_effective_config"] = cfg
    context = dict(mapped.get("process_only_context") or {})
    context["mapping_version"] = (
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT
    )
    if not strong_eligible:
        context.update({
            "raw_reward_before_multiplier": 0.0,
            "raw_reward_before_budget": 0.0,
            "raw_reward_after_budget": 0.0,
            "path_positive_raw_before_cap": 0.0,
            "path_positive_raw_after_cap": 0.0,
            "selected_verified_level": "none",
            "selected_verified_action": "fallback",
            "is_verified_progress": False,
        })
    mapped["process_only_context"] = context

    supplement_zero_reason = (
        "weak_path_supplement_pending"
        if weak_path_supplement_candidate
        else weak_rejected_reason
        if weak_original_eligible
        else ""
    )
    diagnostics = {
        "judge_process_candidate_name": (
            HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT
        ),
        "judge_process_weak_original_eligible": weak_original_eligible,
        "judge_process_weak_hard_no_progress_pass": weak_hard_no_progress_pass,
        "judge_process_weak_rejected_reason": weak_rejected_reason,
        "judge_process_path_has_strong_positive": None,
        "judge_process_weak_path_supplement_candidate": (
            weak_path_supplement_candidate
        ),
        "judge_process_weak_path_supplement_rank": None,
        "judge_process_weak_path_supplement_selected": False,
        "judge_process_weak_path_supplement_zero_reason": supplement_zero_reason,
        "judge_process_weak_pre_answer": weak_pre_answer,
        "judge_process_weak_potential_raw_reward": weak_scaled_raw,
        "judge_process_weak_potential_before_path_budget": (
            weak_potential_before_budget
        ),
        "judge_process_strong_reward_mass": 0.0,
        "judge_process_weak_reward_mass": 0.0,
        "judge_process_final_process_reward": _to_float(
            mapped.get("judge_process_reward_final"), 0.0
        ),
    }
    mapped.update(diagnostics)
    return mapped


def _apply_v3_weak_path_supplement(steps):
    """Resolve deterministic path-level Weak selection before the shared cap."""
    strong_steps = [
        step
        for step in steps
        if bool(step.get("judge_process_strong_eligible"))
        and _to_float(step.get("judge_process_reward_before_path_budget"), 0.0) > 0.0
    ]
    path_has_strong = bool(strong_steps)
    candidates = [
        (index, step)
        for index, step in enumerate(steps)
        if bool(step.get("judge_process_weak_path_supplement_candidate"))
    ]
    ranked = sorted(
        candidates,
        key=lambda item: (
            0 if bool(item[1].get("judge_process_weak_pre_answer")) else 1,
            -_to_float(item[1].get("judge_process_confidence"), -1.0),
            -_to_float(item[1].get("judge_process_state_quality_delta"), -math.inf),
            int(_to_float(item[1].get("step_idx"), item[0])),
            item[0],
        ),
    )
    selected_step = None if path_has_strong or not ranked else ranked[0][1]
    ranks = {id(step): rank for rank, (_, step) in enumerate(ranked, start=1)}

    for step in steps:
        step["judge_process_path_has_strong_positive"] = path_has_strong
        is_candidate = bool(step.get("judge_process_weak_path_supplement_candidate"))
        if is_candidate:
            step["judge_process_weak_path_supplement_rank"] = ranks.get(id(step))
        selected = step is selected_step
        step["judge_process_weak_path_supplement_selected"] = selected
        if selected:
            raw = _to_float(step.get("judge_process_weak_potential_raw_reward"), 0.0)
            before = _to_float(
                step.get("judge_process_weak_potential_before_path_budget"),
                0.0,
            )
            state_multiplier = _to_float(
                step.get("judge_process_state_multiplier"), 0.0
            )
            after_state = raw * state_multiplier
            step.update({
                "agent_call_judge_reward_raw": raw,
                "agent_call_judge_reward_clipped": before,
                "judge_process_reward_raw": raw,
                "judge_process_reward_tier_base": raw,
                "judge_process_reward_after_state": after_state,
                "judge_process_reward_after_step_decay": before,
                "judge_process_reward_before_path_budget": before,
                "judge_process_reward_after_path_budget": before,
                "judge_process_reward_before_global_weight": before,
                "judge_process_reward_class": "weak_positive",
                "judge_process_reward_sign": "positive",
                "judge_process_final_positive_eligible": True,
                "judge_process_reward_reason": "weak_path_supplement_selected",
                "judge_process_reward_block_reason": "",
                "judge_process_zero_reason": "",
                "judge_process_weak_path_supplement_zero_reason": "",
            })
        elif is_candidate:
            zero_reason = (
                "weak_suppressed_by_strong_path"
                if path_has_strong
                else "weak_not_selected_by_path_supplement"
            )
            step.update({
                "judge_process_reward_class": "weak_shadow_rejected",
                "judge_process_reward_sign": "zero",
                "judge_process_final_positive_eligible": False,
                "judge_process_reward_reason": zero_reason,
                "judge_process_reward_block_reason": zero_reason,
                "judge_process_zero_reason": zero_reason,
                "judge_process_weak_path_supplement_zero_reason": zero_reason,
                "judge_process_reward_before_path_budget": 0.0,
            })
    return steps


def apply_repaired_process_path_budget(steps, config=None, *, apply_to_rewards=False):
    """Apply separate proportional positive/negative caps to one canonical path."""
    cfg = repaired_process_reward_config(config)
    steps = [step for step in (steps or []) if isinstance(step, dict)]
    if cfg["mapping_version"] == (
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT
    ):
        _apply_v3_weak_path_supplement(steps)
    before = [
        _to_float(step.get("judge_process_reward_before_path_budget"), 0.0)
        for step in steps
    ]
    positive_sum = sum(value for value in before if value > 0.0)
    negative_abs_sum = sum(-value for value in before if value < 0.0)
    positive_scale = min(1.0, cfg["positive_path_budget"] / positive_sum) if positive_sum else 1.0
    negative_scale = min(1.0, cfg["negative_path_budget"] / negative_abs_sum) if negative_abs_sum else 1.0
    for step, raw in zip(steps, before):
        after = raw * (positive_scale if raw > 0.0 else negative_scale if raw < 0.0 else 1.0)
        if step.get("judge_process_matched_control"):
            after = 0.0
        before_global_weight = after
        global_weight = cfg["global_reward_weight"]
        final = before_global_weight * global_weight
        if not math.isclose(
            final,
            before_global_weight * global_weight,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError("Judge process reward global-weight invariant failed")
        previous_final = _to_float(step.get("judge_process_reward_final"), 0.0)
        step["judge_process_reward_after_path_budget"] = after
        if "reward_after_shared_path_budget" in step:
            step["reward_after_shared_path_budget"] = after
        step["judge_process_global_weight"] = global_weight
        step["judge_process_reward_before_global_weight"] = before_global_weight
        step["judge_process_reward_final"] = final
        if "final_process_reward" in step:
            step["final_process_reward"] = final
        step["judge_process_reward_added_to_step_reward"] = (
            final if apply_to_rewards else 0.0
        )
        if "added_to_step_reward" in step:
            step["added_to_step_reward"] = final if apply_to_rewards else 0.0
        step["judge_process_reward_sign"] = (
            "positive" if final > 0.0 else "negative" if final < 0.0 else "zero"
        )
        step["judge_process_positive_path_scale"] = positive_scale
        step["judge_process_negative_path_scale"] = negative_scale
        step["judge_process_positive_path_budget_hit"] = positive_scale < 1.0
        step["judge_process_negative_path_budget_hit"] = negative_scale < 1.0
        step["agent_call_judge_reward_scaled"] = final
        step["agent_call_judge_reward_weight"] = global_weight
        step["agent_call_judge_reward"] = final
        if apply_to_rewards:
            reward_without = _to_float(
                step.get("reward_without_process"),
                _to_float(step.get("reward"), 0.0) - previous_final,
            )
            step["reward_without_process"] = reward_without
            step["reward_with_process"] = reward_without + final
            step["reward"] = step["reward_with_process"]
            step["total_step_reward_after_judge_actual"] = step["reward"]
            step["total_step_reward_after_judge"] = step["reward"]
    if cfg["mapping_version"] == (
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT
    ):
        strong_mass = sum(
            _to_float(step.get("judge_process_reward_final"), 0.0)
            for step in steps
            if step.get("judge_process_reward_class") == "strong_positive"
        )
        weak_mass = sum(
            _to_float(step.get("judge_process_reward_final"), 0.0)
            for step in steps
            if step.get("judge_process_reward_class") == "weak_positive"
        )
        for step in steps:
            final = _to_float(step.get("judge_process_reward_final"), 0.0)
            step["judge_process_strong_reward_mass"] = strong_mass
            step["judge_process_weak_reward_mass"] = weak_mass
            step["judge_process_final_process_reward"] = final
            if "final_process_reward" in step:
                step["final_process_reward"] = final
    return steps


def _first_result_value(result, names, default=None):
    for name in names:
        if name not in result:
            continue
        value = result.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        return value
    return default


def _outcome_tri_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return None


def _tri_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return None


def _clip(value, min_value, max_value):
    return max(_to_float(min_value), min(_to_float(value), _to_float(max_value)))


def _first_present_mapping_value(mapping, names, default=None):
    if not isinstance(mapping, dict):
        return default
    for name in names:
        value = mapping.get(name)
        if value is not None:
            return value
    return default


def _first_present_mapping_value_with_source(mapping, names):
    if not isinstance(mapping, dict):
        return None, None
    for name in names:
        if name not in mapping:
            continue
        value = mapping.get(name)
        if value is not None:
            return value, name
    return None, None


def agent_call_judge_resolve_path_process_task_key(record, fallback=None):
    record = record if isinstance(record, dict) else {}
    for field in PATH_PROCESS_ADV_TASK_KEY_FIELDS:
        value = record.get(field)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return {
                "task_key": text,
                "task_key_source": field,
                "unknown_task_key": False,
            }
    fallback_text = str(fallback).strip() if fallback is not None else ""
    if not fallback_text:
        fallback_text = str(id(record))
    return {
        "task_key": f"unknown_task:{fallback_text}",
        "task_key_source": "unknown_task",
        "unknown_task_key": True,
    }


def _nullable_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on", "correct", "ready"}:
            return True
        if lowered in {"0", "false", "no", "n", "off", "incorrect", "not_ready"}:
            return False
    return None


def agent_call_judge_path_process_adv_config(config=None):
    config = config if isinstance(config, dict) else {}
    initial_reasoning_multiplier = max(
        _to_float(
            config.get(
                "agent_call_judge_path_process_adv_initial_reasoning_multiplier",
                0.0,
            ),
            0.0,
        ),
        0.0,
    )
    return {
        "enabled": _to_bool(
            config.get("agent_call_judge_path_process_adv_enabled", False),
            False,
        ),
        "mode": str(
            config.get(
                "agent_call_judge_path_process_adv_mode",
                PATH_PROCESS_ADV_MODE_SIBLING_ZSCORE,
            )
        ),
        "weight": _to_float(config.get("agent_call_judge_path_process_adv_weight", 0.05), 0.05),
        "score_norm": max(
            _to_float(config.get("agent_call_judge_path_process_adv_score_norm", 0.01), 0.01),
            1e-12,
        ),
        "clip": max(
            _to_float(config.get("agent_call_judge_path_process_adv_clip", 1.0), 1.0),
            0.0,
        ),
        "apply_negative": _to_bool(
            config.get("agent_call_judge_path_process_adv_apply_negative", True),
            True,
        ),
        "min_sibling_paths": max(
            int(_to_float(config.get("agent_call_judge_path_process_adv_min_sibling_paths", 2), 2)),
            1,
        ),
        "eps": max(
            _to_float(config.get("agent_call_judge_path_process_adv_eps", 1e-6), 1e-6),
            0.0,
        ),
        "distribute_over_steps": _to_bool(
            config.get("agent_call_judge_path_process_adv_distribute_over_steps", True),
            True,
        ),
        "outcome_gate_enabled": _to_bool(
            config.get("agent_call_judge_path_process_adv_outcome_gate_enabled", False),
            False,
        ),
        "require_positive_final_reward": _to_bool(
            config.get(
                "agent_call_judge_path_process_adv_require_positive_final_reward",
                False,
            ),
            False,
        ),
        "reasoning_strong_multiplier": max(
            _to_float(
                config.get(
                    "agent_call_judge_path_process_adv_reasoning_strong_multiplier",
                    1.0,
                ),
                1.0,
            ),
            0.0,
        ),
        "summarize_strong_multiplier": max(
            _to_float(
                config.get(
                    "agent_call_judge_path_process_adv_summarize_strong_multiplier",
                    1.0,
                ),
                1.0,
            ),
            0.0,
        ),
        "answer_high_multiplier": max(
            _to_float(
                config.get("agent_call_judge_path_process_adv_answer_high_multiplier", 1.0),
                1.0,
            ),
            0.0,
        ),
        "conclude_fallback_multiplier": max(
            _to_float(
                config.get(
                    "agent_call_judge_path_process_adv_conclude_fallback_multiplier",
                    1.0,
                ),
                1.0,
            ),
            0.0,
        ),
        "weak_reasoning_multiplier": max(
            _to_float(
                config.get(
                    "agent_call_judge_path_process_adv_weak_reasoning_multiplier",
                    1.0,
                ),
                1.0,
            ),
            0.0,
        ),
        "weak_summarize_multiplier": max(
            _to_float(
                config.get(
                    "agent_call_judge_path_process_adv_weak_summarize_multiplier",
                    1.0,
                ),
                1.0,
            ),
            0.0,
        ),
        "initial_reasoning_multiplier": initial_reasoning_multiplier,
        "initial_summarize_multiplier": max(
            _to_float(
                config.get(
                    "agent_call_judge_path_process_adv_initial_summarize_multiplier",
                    1.0,
                ),
                1.0,
            ),
            0.0,
        ),
        "positive_path_budget_raw": max(
            _to_float(
                config.get("agent_call_judge_process_positive_path_budget_raw", 0.012),
                0.012,
            ),
            0.0,
        ),
    }


def _agent_call_judge_reason_tokens(value):
    return {
        token.strip()
        for token in str(value or "").split(",")
        if token and token.strip()
    }


def _agent_call_judge_path_process_component(reason, raw_value, multiplier):
    weighted = raw_value * multiplier
    return {
        "reason": reason,
        "raw_reward_after_budget": raw_value,
        "multiplier": multiplier,
        "score": weighted,
        "path_process_score_component_reason": reason,
        "path_process_score_component_raw": raw_value,
        "path_process_score_component_multiplier": multiplier,
        "path_process_score_component_weighted": weighted,
    }


def _agent_call_judge_path_process_component_counts(components):
    reasons = [component.get("reason") for component in components or []]
    return {
        "high_precision": sum(
            reason in PATH_PROCESS_SCORE_HIGH_PRECISION_REASONS for reason in reasons
        ),
        "weak": sum(reason in PATH_PROCESS_SCORE_WEAK_REASONS for reason in reasons),
        "initial": sum(reason in PATH_PROCESS_SCORE_INITIAL_REASONS for reason in reasons),
    }


def agent_call_judge_path_process_score_for_step(step, config=None):
    config = agent_call_judge_path_process_adv_config(config)
    reason_value = _first_present_mapping_value(
        step,
        (
            "agent_call_judge_reward_reason",
            "recomputed_reward_reason",
            "reward_reason",
        ),
        "",
    )
    reasons = _agent_call_judge_reason_tokens(reason_value)
    raw_value = _to_float(
        _first_present_mapping_value(
            step,
            (
                "agent_call_judge_raw_reward_after_budget",
                "recomputed_raw_reward_after_budget",
                "raw_reward_after_budget",
                "agent_call_judge_path_positive_raw_after_cap",
                "recomputed_path_positive_raw_after_cap",
                "agent_call_judge_reward_raw",
                "recomputed_reward_raw",
                "reward_raw",
            ),
            0.0,
        ),
        0.0,
    )
    if raw_value <= 0:
        return 0.0, []

    components = []
    best_multiplier = 0.0
    for reason, multiplier_key in PATH_PROCESS_SCORE_MULTIPLIER_KEYS.items():
        multiplier = config[multiplier_key]
        if reason in reasons:
            best_multiplier = max(best_multiplier, multiplier)
            components.append(
                _agent_call_judge_path_process_component(reason, raw_value, multiplier)
            )
    if PATH_PROCESS_SCORE_INITIAL_REASONING_REASON in reasons:
        multiplier = config["initial_reasoning_multiplier"]
        if multiplier > 0:
            best_multiplier = max(best_multiplier, multiplier)
            components.append(
                _agent_call_judge_path_process_component(
                    PATH_PROCESS_SCORE_INITIAL_REASONING_REASON,
                    raw_value,
                    multiplier,
                )
            )

    if best_multiplier <= 0:
        return 0.0, []
    return raw_value * best_multiplier, components


def compute_agent_call_judge_path_process_advantages(path_infos, config=None):
    config = agent_call_judge_path_process_adv_config(config)
    grouped = {}
    for info in path_infos or []:
        if not isinstance(info, dict):
            continue
        grouped.setdefault(info.get("task_key"), []).append(info)

    results = {}
    for task_key, siblings in grouped.items():
        scores = [_to_float(info.get("score"), 0.0) for info in siblings]
        mean = sum(scores) / len(scores) if scores else 0.0
        variance = (
            sum((score - mean) ** 2 for score in scores) / len(scores)
            if scores
            else 0.0
        )
        std = variance ** 0.5
        sorted_scores = sorted(scores, reverse=True)
        sibling_disabled = len(siblings) < config["min_sibling_paths"]
        unsupported_mode = config["mode"] not in {
            PATH_PROCESS_ADV_MODE_SIBLING_ZSCORE,
            PATH_PROCESS_ADV_MODE_POSITIVE_SCORE_SCALED,
        }
        disabled = (
            not config["enabled"]
            or unsupported_mode
            or sibling_disabled
        )
        for info in siblings:
            path_key = info.get("path_key")
            score = _to_float(info.get("score"), 0.0)
            score_delta = score - mean
            scaled_delta = 0.0
            zscore_disabled = (
                disabled
                or config["mode"] != PATH_PROCESS_ADV_MODE_SIBLING_ZSCORE
                or std < config["eps"]
            )
            scaled_disabled = (
                disabled
                or config["mode"] != PATH_PROCESS_ADV_MODE_POSITIVE_SCORE_SCALED
            )
            if config["mode"] == PATH_PROCESS_ADV_MODE_POSITIVE_SCORE_SCALED:
                if scaled_disabled:
                    raw_adv = 0.0
                elif config["apply_negative"]:
                    raw_adv = score_delta / config["score_norm"]
                else:
                    raw_adv = max(score_delta, 0.0) / config["score_norm"]
                scaled_delta = _clip(raw_adv, -config["clip"], config["clip"])
                if not config["apply_negative"]:
                    scaled_delta = max(scaled_delta, 0.0)
            else:
                raw_adv = 0.0 if zscore_disabled else score_delta / (std + config["eps"])
            if not config["apply_negative"]:
                raw_adv = max(raw_adv, 0.0)
            clipped = _clip(raw_adv, -config["clip"], config["clip"])
            if not config["apply_negative"]:
                clipped = max(clipped, 0.0)
            bonus = config["weight"] * clipped if config["enabled"] else 0.0
            final_reward_used = _first_present_mapping_value(
                info,
                ("path_final_01_reward", "final_01_reward", "final_reward"),
                None,
            )
            gate_allowed = True
            gate_block_reason = None
            if (
                config["enabled"]
                and config["outcome_gate_enabled"]
                and config["require_positive_final_reward"]
            ):
                final_reward_number = (
                    _to_float(final_reward_used, None)
                    if final_reward_used is not None
                    else None
                )
                if final_reward_number is None:
                    gate_allowed = False
                    gate_block_reason = "outcome_gate_missing_final_reward"
                elif final_reward_number != 1.0:
                    gate_allowed = False
                    gate_block_reason = "outcome_gate_nonpositive_final_reward"
                if not gate_allowed:
                    clipped = 0.0
                    bonus = 0.0
            num_steps = max(int(_to_float(info.get("num_policy_steps"), 1)), 1)
            step_bonus = bonus / num_steps if config["distribute_over_steps"] else bonus
            rank = sorted_scores.index(score) + 1 if score in sorted_scores else None
            component_counts = _agent_call_judge_path_process_component_counts(
                info.get("components") or []
            )
            results[path_key] = {
                "task_key": task_key,
                "path_key": path_key,
                "path_process_adv_task_key": task_key,
                "path_process_adv_task_key_source": info.get(
                    "task_key_source",
                    "unknown",
                ),
                "path_process_adv_sibling_count": len(siblings),
                "path_process_adv_unknown_task_key": bool(
                    info.get("unknown_task_key", False)
                ),
                "path_process_score": score,
                "path_process_score_components": info.get("components") or [],
                "path_process_adv_enabled": config["enabled"],
                "path_process_adv_mode": config["mode"],
                "path_process_adv_score_norm": config["score_norm"],
                "path_process_adv_score_delta": score_delta,
                "path_process_adv_scaled_delta": scaled_delta,
                "path_process_adv_raw": raw_adv,
                "path_process_adv_clipped": clipped,
                "path_process_adv_weight": config["weight"],
                "path_process_adv_apply_negative": config["apply_negative"],
                "path_process_adv_bonus": bonus,
                "path_process_adv_step_bonus": step_bonus,
                "path_process_adv_outcome_gate_enabled": config["outcome_gate_enabled"],
                "path_process_adv_outcome_gate_allowed": gate_allowed,
                "path_process_adv_outcome_gate_block_reason": gate_block_reason,
                "path_process_adv_final_reward_used": final_reward_used,
                "path_process_adv_sibling_mean": mean,
                "path_process_adv_sibling_std": std,
                "path_process_adv_rank_in_task": rank,
                "path_process_adv_initial_reasoning_multiplier": config[
                    "initial_reasoning_multiplier"
                ],
                "path_process_adv_initial_summarize_multiplier": config[
                    "initial_summarize_multiplier"
                ],
                "path_process_adv_high_precision_component_count": component_counts[
                    "high_precision"
                ],
                "path_process_adv_weak_component_count": component_counts["weak"],
                "path_process_adv_initial_component_count": component_counts["initial"],
            }
    return results


def agent_call_judge_early_stop_prior_config(config=None):
    config = config if isinstance(config, dict) else {}
    apply_step_idx = int(
        _to_float(config.get("agent_call_judge_early_stop_prior_apply_step_idx", 0), 0)
    )
    only_len1_path = _to_bool(
        config.get("agent_call_judge_early_stop_prior_only_len1_path", True),
        True,
    )
    return {
        "enabled": _to_bool(
            config.get("agent_call_judge_early_stop_prior_enabled", False),
            False,
        ),
        "penalty": _to_float(
            config.get("agent_call_judge_early_stop_prior_penalty", -0.03),
            -0.03,
        ),
        "apply_step_idx": apply_step_idx,
        "max_step_idx": int(
            _to_float(
                config.get(
                    "agent_call_judge_early_stop_prior_max_step_idx",
                    apply_step_idx,
                ),
                apply_step_idx,
            )
        ),
        "only_len1_path": only_len1_path,
        "max_path_len": int(
            _to_float(
                config.get(
                    "agent_call_judge_early_stop_prior_max_path_len",
                    1 if only_len1_path else 2,
                ),
                1 if only_len1_path else 2,
            )
        ),
        "require_no_answer_evidence": _to_bool(
            config.get("agent_call_judge_early_stop_prior_require_no_answer_evidence", True),
            True,
        ),
        "require_no_process_evidence": _to_bool(
            config.get("agent_call_judge_early_stop_prior_require_no_process_evidence", True),
            True,
        ),
        "apply_to_advantage": _to_bool(
            config.get("agent_call_judge_early_stop_prior_apply_to_advantage", True),
            True,
        ),
        "apply_after_advantage_norm": _to_bool(
            config.get(
                "agent_call_judge_early_stop_prior_apply_after_advantage_norm",
                True,
            ),
            True,
        ),
        "apply_to_action": _label(
            config.get("agent_call_judge_early_stop_prior_apply_to_action", "terminate"),
            "terminate",
        ),
        "hard_mask": _to_bool(
            config.get("agent_call_judge_early_stop_prior_hard_mask", False),
            False,
        ),
        "candidate_name": str(
            config.get(
                "agent_call_judge_early_stop_prior_candidate_name",
                config.get("agent_call_judge_online_candidate_name", ""),
            )
            or ""
        ),
    }


def resolve_answer_evidence_for_stop_prior(record_or_step):
    record = record_or_step if isinstance(record_or_step, dict) else {}
    any_value, any_source = _first_present_mapping_value_with_source(
        record,
        (
            "has_any_answer_evidence",
            "agent_call_judge_has_any_answer_evidence",
            "state_any_answer_evidence",
            "agent_call_judge_state_any_answer_evidence",
        ),
    )
    if any_source is not None:
        resolved = _nullable_bool(any_value)
        if resolved is not None:
            return {
                "has_any_answer_evidence_resolved": resolved,
                "answer_evidence_source": any_source,
                "missing_answer_evidence_fields": [],
                "answer_evidence_resolution_block_reason": None,
            }

    subfields = (
        (
            "has_prior_answer_evidence",
            (
                "has_prior_answer_evidence",
                "state_any_prior_answer_evidence",
                "agent_call_judge_state_any_prior_answer_evidence",
            ),
        ),
        (
            "has_current_answer_evidence",
            (
                "has_current_answer_evidence",
                "agent_call_judge_has_current_answer_evidence",
                "has_answer_for_judge_reward",
                "candidate_answer_present",
                "process_card_has_answer",
            ),
        ),
        (
            "has_final_answer_evidence",
            ("has_final_answer_evidence", "final_answer_present"),
        ),
    )
    resolved_children = []
    missing = []
    sources = []
    for canonical, aliases in subfields:
        value, source = _first_present_mapping_value_with_source(record, aliases)
        bool_value = _nullable_bool(value)
        if source is None or bool_value is None:
            missing.append(canonical)
            continue
        resolved_children.append(bool_value)
        sources.append(source)

    if any(value is True for value in resolved_children):
        resolved = True
    elif resolved_children:
        resolved = False
    else:
        resolved = None

    return {
        "has_any_answer_evidence_resolved": resolved,
        "answer_evidence_source": "+".join(sources) if sources else "none",
        "missing_answer_evidence_fields": missing,
        "answer_evidence_resolution_block_reason": (
            "missing_all_answer_evidence_fields" if resolved is None else None
        ),
    }


def agent_call_judge_success_onset_config(config=None):
    config = config if isinstance(config, dict) else {}
    planning_like = config.get("agent_call_judge_process_planning_like_actions")
    if not isinstance(planning_like, (list, tuple, set)):
        planning_like = SUCCESS_ONSET_DEFAULT_PLANNING_LIKE_ACTIONS
    return {
        "enabled": _to_bool(
            config.get("agent_call_judge_success_onset_bonus_enabled", False),
            False,
        ),
        "candidate_name": str(
            config.get("agent_call_judge_success_onset_candidate_name", "") or ""
        ),
        "require_final_correct": _to_bool(
            config.get("agent_call_judge_success_onset_require_final_correct", True),
            True,
        ),
        "base_bonus": _to_float(
            config.get("agent_call_judge_success_onset_bonus", 0.015),
            0.015,
        ),
        "apply_after_advantage_norm": _to_bool(
            config.get(
                "agent_call_judge_success_onset_apply_after_advantage_norm",
                True,
            ),
            True,
        ),
        "once_per_path": _to_bool(
            config.get("agent_call_judge_success_onset_once_per_path", True),
            True,
        ),
        "max_step_idx": int(
            _to_float(config.get("agent_call_judge_success_onset_max_step_idx", 4), 4)
        ),
        "apply_negative": _to_bool(
            config.get("agent_call_judge_success_onset_apply_negative", False),
            False,
        ),
        "reasoning_multiplier": max(
            _to_float(
                config.get("agent_call_judge_success_onset_reasoning_multiplier", 1.0),
                1.0,
            ),
            0.0,
        ),
        "summarize_multiplier": max(
            _to_float(
                config.get("agent_call_judge_success_onset_summarize_multiplier", 1.0),
                1.0,
            ),
            0.0,
        ),
        "python_multiplier": max(
            _to_float(
                config.get("agent_call_judge_success_onset_python_multiplier", 1.0),
                1.0,
            ),
            0.0,
        ),
        "conclude_multiplier": max(
            _to_float(
                config.get("agent_call_judge_success_onset_conclude_multiplier", 0.5),
                0.5,
            ),
            0.0,
        ),
        "step0_conclude_rebalance_enabled": _to_bool(
            config.get("agent_call_judge_success_onset_step0_conclude_rebalance_enabled", False)
        ),
        "step0_conclude_multiplier": max(0.0, _to_float(
            config.get("agent_call_judge_success_onset_step0_conclude_multiplier", 0.5), 0.5
        )),
        "exclude_terminal": _to_bool(
            config.get("agent_call_judge_success_onset_exclude_terminal", True),
            True,
        ),
        "exclude_planning_like": _to_bool(
            config.get("agent_call_judge_success_onset_exclude_planning_like", True),
            True,
        ),
        "planning_like_actions": {_label(action) for action in planning_like},
    }


def _agent_call_judge_success_onset_multiplier(action, cfg):
    if action == "reasoning":
        return cfg["reasoning_multiplier"]
    if action == "summarize":
        return cfg["summarize_multiplier"]
    if action == "python":
        return cfg["python_multiplier"]
    if action == "conclude":
        return cfg["conclude_multiplier"]
    return 0.0


def _resolve_path_final_01_reward(path_steps, explicit=None):
    if explicit is not None:
        return _to_float(explicit, None)
    for step in reversed(path_steps or []):
        value = _first_present_mapping_value(
            step,
            ("path_final_01_reward", "final_01_reward", "final_reward"),
            None,
        )
        if value is not None:
            return _to_float(value, None)
        correctness = _nullable_bool(
            _first_present_mapping_value(
                step,
                ("correct", "final_correct", "path_correct", "is_correct"),
                None,
            )
        )
        if correctness is not None:
            return 1.0 if correctness else -1.0
    return None


def agent_call_judge_success_onset_diagnostics(
    step,
    config=None,
    *,
    path_final_01_reward=None,
    is_first_answer_onset=None,
    seen_prior_answer_evidence_in_path=None,
    already_applied_in_path=False,
    update_stage=True,
):
    cfg = agent_call_judge_success_onset_config(config)
    step = step if isinstance(step, dict) else {}
    action = _label(
        _first_present_mapping_value(
            step,
            ("executed_action_name", "action_name", "agent_call_judge_action", "action"),
            "",
        )
    )
    numeric_step = int(
        _to_float(
            _first_present_mapping_value(step, ("step_idx", "agent_call_judge_step_idx"), -1),
            -1,
        )
    )
    answer_evidence = resolve_answer_evidence_for_stop_prior(step)
    has_answer = answer_evidence["has_any_answer_evidence_resolved"]
    if is_first_answer_onset is None:
        is_first_answer_onset = bool(has_answer is True)
    else:
        is_first_answer_onset = bool(is_first_answer_onset)
    seen_prior = bool(seen_prior_answer_evidence_in_path)
    path_final = _to_float(path_final_01_reward, None)
    path_final_correct = path_final == 1.0 if path_final is not None else False
    terminal_excluded = bool(action in SUCCESS_ONSET_TERMINAL_EXCLUDED_ACTIONS)
    planning_like_excluded = bool(action in cfg["planning_like_actions"])
    action_multiplier = _agent_call_judge_success_onset_multiplier(action, cfg)
    step0_conclude_rebalanced = bool(
        cfg["step0_conclude_rebalance_enabled"]
        and action == "conclude"
        and numeric_step == 0
        and is_first_answer_onset
    )
    if step0_conclude_rebalanced:
        action_multiplier = cfg["step0_conclude_multiplier"]
    action_allowed = bool(action in SUCCESS_ONSET_ALLOWED_ACTIONS and action_multiplier > 0)
    structural_candidate = bool(has_answer is True and is_first_answer_onset)

    block_reason = None
    if not cfg["enabled"]:
        block_reason = "disabled"
    elif has_answer is None:
        block_reason = "missing_answer_evidence_fields"
    elif has_answer is not True:
        block_reason = "no_answer_evidence"
    elif not is_first_answer_onset:
        block_reason = "not_first_answer_onset"
    elif cfg["require_final_correct"] and path_final is None:
        block_reason = "missing_final_reward"
    elif cfg["require_final_correct"] and path_final != 1.0:
        block_reason = "nonpositive_final_reward"
    elif numeric_step > cfg["max_step_idx"]:
        block_reason = "step_idx_too_late"
    elif cfg["exclude_terminal"] and terminal_excluded:
        block_reason = "terminal_action"
    elif cfg["exclude_planning_like"] and planning_like_excluded:
        block_reason = "planning_like_action"
    elif not action_allowed:
        block_reason = "action_not_allowed"
    elif cfg["once_per_path"] and already_applied_in_path:
        block_reason = "already_applied_in_path"
    elif not update_stage:
        block_reason = "not_update_stage"

    eligible = bool(block_reason is None)
    applied_bonus = cfg["base_bonus"] * action_multiplier if eligible else 0.0
    if not cfg["enabled"] or not eligible:
        applied_bonus = 0.0
    if applied_bonus < 0.0 and not cfg["apply_negative"]:
        applied_bonus = 0.0
    applied = bool(applied_bonus != 0.0)

    return {
        "success_onset_bonus_enabled": cfg["enabled"],
        "success_onset_candidate_name": cfg["candidate_name"],
        "success_onset_require_final_correct": cfg["require_final_correct"],
        "success_onset_base_bonus": cfg["base_bonus"],
        "success_onset_action_multiplier": action_multiplier,
        "success_onset_step0_conclude_rebalance_enabled": cfg["step0_conclude_rebalance_enabled"],
        "success_onset_step0_conclude_rebalanced": step0_conclude_rebalanced,
        "success_onset_step0_conclude_multiplier": cfg["step0_conclude_multiplier"],
        "success_onset_applied_bonus": applied_bonus,
        "success_onset_structural_candidate": structural_candidate,
        "success_onset_eligible": eligible,
        "success_onset_applied": applied,
        "success_onset_block_reason": block_reason or "",
        "success_onset_is_first_answer_onset": is_first_answer_onset,
        "success_onset_seen_prior_answer_evidence_in_path": seen_prior,
        "success_onset_once_per_path": cfg["once_per_path"],
        "success_onset_max_step_idx": cfg["max_step_idx"],
        "success_onset_action_allowed": action_allowed,
        "success_onset_excluded_terminal": terminal_excluded,
        "success_onset_excluded_planning_like": planning_like_excluded,
        "success_onset_path_final_reward": path_final,
        "success_onset_path_final_correct": path_final_correct,
        **answer_evidence,
    }


def annotate_agent_call_judge_success_onset_for_path(
    path_steps,
    config=None,
    *,
    path_final_01_reward=None,
    update_stage=True,
):
    steps = [step for step in (path_steps or []) if isinstance(step, dict)]
    steps.sort(key=lambda step: _to_float(step.get("step_idx"), 0.0))
    path_final = _resolve_path_final_01_reward(steps, path_final_01_reward)
    seen_answer = False
    applied_in_path = False
    first_answer_onset_step_idx = None
    for step in steps:
        answer_evidence = resolve_answer_evidence_for_stop_prior(step)
        has_answer = answer_evidence["has_any_answer_evidence_resolved"]
        is_first = bool(has_answer is True and not seen_answer)
        seen_prior = seen_answer
        if has_answer is True:
            seen_answer = True
        diag = agent_call_judge_success_onset_diagnostics(
            step,
            config,
            path_final_01_reward=path_final,
            is_first_answer_onset=is_first,
            seen_prior_answer_evidence_in_path=seen_prior,
            already_applied_in_path=applied_in_path,
            update_stage=update_stage,
        )
        step.update(diag)
        if is_first:
            first_answer_onset_step_idx = step.get("step_idx")
        if diag.get("success_onset_applied"):
            applied_in_path = True
    for step in steps:
        step["success_onset_first_answer_onset_step_idx"] = first_answer_onset_step_idx
    return steps


def agent_call_judge_success_support_config(config=None):
    """Resolve the conservative, task-capped success-support configuration."""
    config = config if isinstance(config, dict) else {}
    allowed_actions = config.get(
        "agent_call_judge_success_support_allowed_actions",
        SUCCESS_SUPPORT_DEFAULT_ALLOWED_ACTIONS,
    )
    allowed_reasons = config.get(
        "agent_call_judge_success_support_allowed_reasons",
        SUCCESS_SUPPORT_DEFAULT_ALLOWED_REASONS,
    )
    return {
        "enabled": _to_bool(config.get("agent_call_judge_success_support_enabled", False)),
        "candidate_name": str(config.get("agent_call_judge_success_support_candidate_name", "")),
        "require_final_correct": _to_bool(
            config.get("agent_call_judge_success_support_require_final_correct", True), True
        ),
        "direct_conclude_bonus": _to_float(
            config.get("agent_call_judge_success_support_direct_conclude_bonus", 0.0), 0.0
        ),
        "backtrack_enabled": _to_bool(
            config.get("agent_call_judge_success_support_backtrack_enabled", True), True
        ),
        "max_backtrack_steps": max(0, int(_to_float(
            config.get("agent_call_judge_success_support_max_backtrack_steps", 2), 2
        ))),
        "allowed_actions": {_label(value) for value in allowed_actions},
        "allowed_reasons": {str(value).strip() for value in allowed_reasons},
        "strict_checklist_enabled": _to_bool(
            config.get("agent_call_judge_success_support_strict_checklist_enabled", False)
        ),
        "strict_checklist_confidence_threshold": max(0.0, min(1.0, _to_float(
            config.get("agent_call_judge_success_support_strict_checklist_confidence_threshold", 0.95),
            0.95,
        ))),
        "core_onset_fallback_enabled": _to_bool(
            config.get("agent_call_judge_success_support_core_onset_fallback_enabled", False)
        ),
        "mixed_conclude_fallback_enabled": _to_bool(
            config.get("agent_call_judge_success_support_mixed_conclude_fallback_enabled", False)
        ),
        "step0_conclude_multiplier": max(0.0, _to_float(
            config.get("agent_call_judge_success_support_step0_conclude_multiplier", 0.10), 0.10
        )),
        "non_step0_conclude_multiplier": max(0.0, _to_float(
            config.get("agent_call_judge_success_support_non_step0_conclude_multiplier", 0.25), 0.25
        )),
        "require_mixed_outcomes": _to_bool(
            config.get("agent_call_judge_success_support_require_mixed_outcomes", False)
        ),
        "task_balanced": _to_bool(
            config.get("agent_call_judge_success_support_task_balanced", True), True
        ),
        "mixed_task_budget": max(0.0, _to_float(
            config.get("agent_call_judge_success_support_mixed_task_budget", 0.0), 0.0
        )),
        "all_correct_task_budget": max(0.0, _to_float(
            config.get("agent_call_judge_success_support_all_correct_task_budget", 0.0), 0.0
        )),
        "global_task_budget": max(0.0, _to_float(
            config.get("agent_call_judge_success_support_global_task_budget", 0.0), 0.0
        )),
        "apply_negative": _to_bool(
            config.get("agent_call_judge_success_support_apply_negative", False)
        ),
        "once_per_path": _to_bool(
            config.get("agent_call_judge_success_support_once_per_path", True), True
        ),
    }


def _success_support_reward_reason(step):
    value = _first_present_mapping_value(
        step,
        ("agent_call_judge_reward_reason", "reward_reason", "recomputed_reward_reason"),
        "",
    )
    return str(value or "")


def _success_support_matching_reason(step, allowed_reasons):
    reason = _success_support_reward_reason(step)
    tokens = {token.strip() for token in reason.split(",") if token.strip()}
    for allowed in allowed_reasons:
        if allowed in tokens or reason == allowed:
            return allowed
    return None


def _success_support_strict_checklist(step, cfg):
    """Return whether a core step passes the legacy/current strict checklist.

    The active v1.2 judge schema calls concrete progress ``good``; it is the
    legacy spelling of the newer ``progress`` contribution value, not a weaker
    eligibility class.
    """
    if not cfg["strict_checklist_enabled"]:
        return False
    step = step if isinstance(step, dict) else {}
    verdict = _label(_first_present_mapping_value(
        step,
        ("judge_verdict", "agent_call_judge_verdict", "verdict"),
        "",
    ))
    contribution = _label(_first_present_mapping_value(
        step,
        (
            "judge_new_contribution",
            "judge_outcome_contribution",
            "agent_call_judge_judge_outcome_contribution",
            "agent_call_judge_new_contribution",
            "new_contribution",
            "outcome_contribution",
            "contribution",
        ),
        "",
    ))
    if contribution == "good":
        contribution = "progress"
    grounded = _nullable_bool(_first_present_mapping_value(
        step,
        (
            "judge_evidence_grounded",
            "judge_grounded",
            "agent_call_judge_judge_evidence_grounded",
            "agent_call_judge_evidence_grounded",
            "evidence_grounded",
            "grounded",
        ),
        None,
    ))
    issue = _label(_first_present_mapping_value(
        step,
        ("judge_issue_type", "judge_issue", "agent_call_judge_judge_issue_type", "agent_call_judge_issue_type", "issue_type", "issue"),
        "",
    ))
    error_risk = _label(_first_present_mapping_value(
        step,
        ("judge_error_risk", "agent_call_judge_judge_error_risk", "agent_call_judge_error_risk", "error_risk"),
        "",
    ))
    confidence = _to_float(_first_present_mapping_value(
        step,
        ("judge_confidence", "agent_call_judge_judge_confidence", "agent_call_judge_confidence", "confidence"),
        None,
    ), None)
    return bool(
        verdict == "good"
        and contribution in {"strong", "progress"}
        and grounded is True
        and issue == "none"
        and error_risk == "none"
        and confidence is not None
        and confidence >= cfg["strict_checklist_confidence_threshold"]
    )


def _success_support_eligibility(step, cfg):
    reason = _success_support_matching_reason(step, cfg["allowed_reasons"])
    if reason is not None:
        return "high_precision_reason", reason
    if _success_support_strict_checklist(step, cfg):
        return "strict_checklist_gate", None
    return None, None


def _success_support_has_weak_or_initial_reason(step):
    tokens = {
        token.strip()
        for token in _success_support_reward_reason(step).split(",")
        if token.strip()
    }
    return bool(tokens & (PATH_PROCESS_SCORE_WEAK_REASONS | PATH_PROCESS_SCORE_INITIAL_REASONS))


def _success_support_core_onset_fallback(step, cfg):
    if not cfg["core_onset_fallback_enabled"] or not isinstance(step, dict):
        return False
    if _success_support_has_weak_or_initial_reason(step):
        return False
    verdict = _label(_first_present_mapping_value(
        step, ("judge_verdict", "agent_call_judge_verdict", "verdict"), ""
    ))
    grounded = _nullable_bool(_first_present_mapping_value(
        step,
        ("judge_evidence_grounded", "judge_grounded", "agent_call_judge_evidence_grounded", "evidence_grounded", "grounded"),
        None,
    ))
    issue = _label(_first_present_mapping_value(
        step,
        ("judge_issue_type", "judge_issue", "agent_call_judge_issue_type", "issue_type", "issue"),
        "",
    ))
    risk = _label(_first_present_mapping_value(
        step,
        ("judge_error_risk", "agent_call_judge_error_risk", "error_risk"),
        "",
    ))
    return bool(
        verdict != "bad"
        and grounded is not False
        and issue in {"", "missing", "none", "unknown"}
        and risk in {"", "missing", "none", "unknown"}
    )


def annotate_agent_call_judge_success_support_for_paths(path_records, config=None, *, update_stage=True):
    """Annotate and allocate success support across complete sibling-path tasks.

    ``path_records`` must contain task_key, path_key, steps and path_final_01_reward.
    Allocation is deliberately done at task scope so a configured budget is never
    accidentally interpreted as a per-path budget.
    """
    cfg = agent_call_judge_success_support_config(config)
    records = [record for record in (path_records or []) if isinstance(record, dict)]
    by_task = {}
    for record in records:
        by_task.setdefault(record.get("task_key"), []).append(record)

    for task_key, siblings in by_task.items():
        finals = [_to_float(item.get("path_final_01_reward"), None) for item in siblings]
        known = task_key not in (None, "") and not any(
            bool(item.get("unknown_task_key")) for item in siblings
        ) and all(value is not None for value in finals)
        correct_count = sum(value == 1.0 for value in finals if value is not None)
        wrong_count = sum(value != 1.0 for value in finals if value is not None)
        if not known:
            outcome = "unknown"
        elif correct_count == 0:
            outcome = "all_wrong"
        elif wrong_count == 0:
            outcome = "all_correct"
        else:
            outcome = "mixed"

        if cfg["global_task_budget"] > 0.0:
            task_budget = cfg["global_task_budget"] if outcome in {"mixed", "all_correct"} else 0.0
        elif outcome == "mixed":
            task_budget = cfg["mixed_task_budget"]
        elif outcome == "all_correct":
            task_budget = cfg["all_correct_task_budget"]
        else:
            task_budget = 0.0

        selected = []
        for record in siblings:
            steps = sorted(
                [step for step in record.get("steps", []) if isinstance(step, dict)],
                key=lambda step: _to_float(step.get("step_idx"), 0.0),
            )
            path_key = record.get("path_key")
            path_final = _to_float(record.get("path_final_01_reward"), None)
            onset_pos = None
            seen_answer = False
            for pos, step in enumerate(steps):
                has_answer = resolve_answer_evidence_for_stop_prior(step)[
                    "has_any_answer_evidence_resolved"
                ]
                if has_answer is True and not seen_answer:
                    onset_pos = pos
                    break
                if has_answer is True:
                    seen_answer = True

            onset = steps[onset_pos] if onset_pos is not None else None
            onset_action = _label(_first_present_mapping_value(
                onset or {}, ("executed_action_name", "action_name", "action"), ""
            ))
            direct_suppressed = onset_action == "conclude"
            attempted = bool(onset is not None and cfg["backtrack_enabled"])
            chosen = None
            chosen_distance = None
            eligibility_source = None
            credit_source = None
            credit_multiplier = 1.0
            if onset is not None:
                positions = [onset_pos]
                if cfg["backtrack_enabled"]:
                    positions.extend(range(onset_pos - 1, max(-1, onset_pos - cfg["max_backtrack_steps"] - 1), -1))
                for pos in positions:
                    candidate = steps[pos]
                    action = _label(_first_present_mapping_value(
                        candidate, ("executed_action_name", "action_name", "action"), ""
                    ))
                    eligibility_source, _reason = _success_support_eligibility(candidate, cfg)
                    if action in cfg["allowed_actions"] and eligibility_source is not None:
                        chosen = candidate
                        chosen_distance = onset_pos - pos
                        credit_source = "strict_support"
                        break
                if (
                    chosen is None
                    and onset_action in cfg["allowed_actions"]
                    and _success_support_core_onset_fallback(onset, cfg)
                ):
                    chosen = onset
                    chosen_distance = 0
                    eligibility_source = "core_onset_fallback"
                    credit_source = "core_onset_fallback"
                if (
                    chosen is None
                    and onset_action == "conclude"
                    and outcome == "mixed"
                    and cfg["mixed_conclude_fallback_enabled"]
                    and not _success_support_has_weak_or_initial_reason(onset)
                ):
                    chosen = onset
                    chosen_distance = 0
                    eligibility_source = "mixed_conclude_fallback"
                    credit_source = "mixed_conclude_fallback"
                    onset_step_idx = int(_to_float(onset.get("step_idx"), -1))
                    credit_multiplier = (
                        cfg["step0_conclude_multiplier"]
                        if onset_step_idx == 0
                        else cfg["non_step0_conclude_multiplier"]
                    )

            direct_suppressed = bool(
                onset_action == "conclude" and credit_source != "mixed_conclude_fallback"
            )

            block = None
            if not cfg["enabled"]:
                block = "disabled"
            elif task_key in (None, "") or bool(record.get("unknown_task_key")):
                block = "missing_task_key"
            elif path_key in (None, ""):
                block = "missing_path_key"
            elif path_final is None:
                block = "missing_final_reward"
            elif cfg["require_final_correct"] and path_final != 1.0:
                block = "nonpositive_final_reward"
            elif outcome == "unknown":
                block = "unknown_task_outcome"
            elif outcome == "all_wrong":
                block = "all_wrong_task"
            elif cfg["require_mixed_outcomes"] and outcome == "all_correct":
                block = "all_correct_disabled"
            elif onset is None:
                block = "no_answer_onset"
            elif chosen is None:
                earlier_match = any(
                    _label(_first_present_mapping_value(
                        candidate,
                        ("executed_action_name", "action_name", "action"),
                        "",
                    )) in cfg["allowed_actions"]
                    and _success_support_eligibility(candidate, cfg)[0] is not None
                    for candidate in steps[: max(0, onset_pos - cfg["max_backtrack_steps"])]
                )
                if earlier_match:
                    block = "support_outside_backtrack_window"
                elif onset_action == "conclude":
                    block = "direct_conclude_suppressed"
                elif onset_action in {"terminate", "terminator", "forced_terminate", "submit", "final"}:
                    block = "terminal_onset"
                elif onset_action in SUCCESS_SUPPORT_PLANNING_LIKE_ACTIONS:
                    block = "planning_like_onset"
                elif onset_action in SUCCESS_SUPPORT_REPAIR_LIKE_ACTIONS:
                    block = "repair_like_onset"
                elif onset_action not in cfg["allowed_actions"]:
                    block = "unsupported_action"
                elif _success_support_matching_reason(onset, cfg["allowed_reasons"]) is None:
                    block = "unsupported_reward_reason"
                else:
                    block = "no_high_precision_support"
            elif not update_stage:
                block = "not_update_stage"
            elif task_budget <= 0.0:
                block = "task_budget_zero" if outcome != "all_correct" else "all_correct_disabled"

            structural = chosen is not None
            base = {
                "success_support_enabled": cfg["enabled"],
                "success_support_candidate_name": cfg["candidate_name"],
                "success_support_task_outcome_type": outcome,
                "success_support_sibling_path_count": len(siblings),
                "success_support_correct_sibling_count": correct_count,
                "success_support_wrong_sibling_count": wrong_count,
                "success_support_first_answer_onset_step_idx": onset.get("step_idx") if onset else None,
                "success_support_first_answer_onset_action": onset_action or None,
                "success_support_direct_conclude_suppressed": direct_suppressed,
                "success_support_backtrack_attempted": attempted,
                "success_support_backtrack_distance": chosen_distance,
                "success_support_selected_step_idx": chosen.get("step_idx") if chosen else None,
                "success_support_selected_action": _label(chosen.get("executed_action_name")) if chosen else None,
                "success_support_selected_reason": _success_support_matching_reason(chosen, cfg["allowed_reasons"]) if chosen else None,
                "success_support_eligibility_source": eligibility_source,
                "success_credit_source": credit_source,
                "success_credit_multiplier": credit_multiplier if chosen else 0.0,
                "success_support_structural_candidate": structural,
                "success_support_eligible": block is None,
                "success_support_applied": False,
                "success_support_block_reason": block or "",
                "success_support_task_budget": task_budget,
                "success_support_task_budget_used": 0.0,
                "success_support_task_budget_remaining": task_budget,
                "success_support_eligible_path_count": 0,
                "success_support_path_bonus": 0.0,
                "success_support_apply_negative": cfg["apply_negative"],
            }
            for step in steps:
                step.update(base)
            if block is None:
                selected.append((record, chosen, credit_multiplier))

        eligible_count = len(selected)
        base_path_bonus = task_budget / eligible_count if eligible_count else 0.0
        used = sum(base_path_bonus * multiplier for _record, _chosen, multiplier in selected)
        for record in siblings:
            for step in record.get("steps", []):
                step["success_support_eligible_path_count"] = eligible_count
                step["success_support_task_budget_used"] = used
                step["success_support_task_budget_remaining"] = max(0.0, task_budget - used)
        for record, chosen, multiplier in selected:
            path_bonus = base_path_bonus * multiplier
            for step in record.get("steps", []):
                step["success_support_path_bonus"] = path_bonus
                step["success_support_base_path_bonus"] = base_path_bonus
            chosen["success_support_applied"] = bool(path_bonus != 0.0)
            chosen["success_support_block_reason"] = "" if path_bonus != 0.0 else "task_budget_zero"
    return records


def agent_call_judge_mixed_core_residual_config(config=None):
    config = config if isinstance(config, dict) else {}
    return {
        "enabled": _to_bool(
            config.get("agent_call_judge_mixed_core_residual_enabled", False)
        ),
        "candidate_name": str(
            config.get("agent_call_judge_mixed_core_residual_candidate_name", "") or ""
        ),
        "task_budget": max(0.0, _to_float(
            config.get("agent_call_judge_mixed_core_residual_task_budget", 0.010), 0.010
        )),
        "all_correct_task_budget": max(0.0, _to_float(
            config.get("agent_call_judge_mixed_core_residual_all_correct_task_budget", 0.0), 0.0
        )),
        "step_cap": max(0.0, _to_float(
            config.get("agent_call_judge_mixed_core_residual_step_cap", 0.005), 0.005
        )),
        "relocate_from_conclude": _to_bool(
            config.get("agent_call_judge_mixed_core_residual_relocate_from_conclude", False)
        ),
        "max_backtrack_steps": max(0, int(_to_float(
            config.get("agent_call_judge_mixed_core_residual_max_backtrack_steps", 0), 0
        ))),
        "minimum_advantage": _to_float(
            config.get("agent_call_judge_mixed_core_residual_minimum_advantage", 0.0), 0.0
        ),
        "exclude_weak_initial_reasons": _to_bool(
            config.get("agent_call_judge_mixed_core_residual_exclude_weak_initial_reasons", False)
        ),
        "allowed_actions": {"reasoning", "summarize", "python", "run_python"},
    }


def _mixed_core_residual_has_explicit_negative(step):
    verdict = _label(_first_present_mapping_value(
        step, ("judge_verdict", "agent_call_judge_verdict", "verdict"), ""
    ))
    grounded = _nullable_bool(_first_present_mapping_value(
        step,
        ("judge_evidence_grounded", "judge_grounded", "agent_call_judge_evidence_grounded", "evidence_grounded", "grounded"),
        None,
    ))
    issue = _label(_first_present_mapping_value(
        step,
        ("judge_issue_type", "judge_issue", "agent_call_judge_issue_type", "issue_type", "issue"),
        "",
    ))
    risk = _label(_first_present_mapping_value(
        step,
        ("judge_error_risk", "agent_call_judge_error_risk", "error_risk"),
        "",
    ))
    explicit_error_issues = {
        "unsafe_termination", "premature_termination", "ungrounded",
        "unsupported_claim", "role_mismatch", "no_contribution",
        "no_progress", "unnecessary_call", "format_error",
        "format_or_constraint_error", "premature_finalization",
        "unsafe_finalization", "harmful", "error",
    }
    explicit_high_risks = {"major", "high", "harmful", "unsafe"}
    return bool(
        verdict == "bad"
        or grounded is False
        or issue in explicit_error_issues
        or risk in explicit_high_risks
    )


def annotate_agent_call_judge_mixed_core_residual_for_paths(
    path_records,
    config=None,
    *,
    advantage_field="advantage_before_residual",
    update_stage=True,
):
    """Apply a final, positive-advantage-gated residual at mixed-task scope."""
    cfg = agent_call_judge_mixed_core_residual_config(config)
    records = [record for record in (path_records or []) if isinstance(record, dict)]
    by_task = {}
    for record in records:
        by_task.setdefault(record.get("task_key"), []).append(record)

    for task_key, siblings in by_task.items():
        finals = [_to_float(item.get("path_final_01_reward"), None) for item in siblings]
        known = task_key not in (None, "") and all(value is not None for value in finals)
        correct_count = sum(value == 1.0 for value in finals if value is not None)
        wrong_count = sum(value != 1.0 for value in finals if value is not None)
        outcome = (
            "unknown" if not known else
            "all_wrong" if correct_count == 0 else
            "all_correct" if wrong_count == 0 else
            "mixed"
        )
        eligible = []
        for record in siblings:
            steps = sorted(
                [step for step in record.get("steps", []) if isinstance(step, dict)],
                key=lambda step: _to_float(step.get("step_idx"), 0.0),
            )
            path_final = _to_float(record.get("path_final_01_reward"), None)
            onset_pos = next(
                (index for index, step in enumerate(steps) if step.get("success_onset_is_first_answer_onset") is True),
                None,
            )
            onset = steps[onset_pos] if onset_pos is not None else None
            onset_action = _label(_first_present_mapping_value(
                onset or {}, ("executed_action_name", "action_name", "action"), ""
            ))
            selected = onset if onset_action in cfg["allowed_actions"] else None
            backtrack_distance = 0 if selected is not None else None
            if (
                selected is None
                and onset is not None
                and onset_action == "conclude"
                and cfg["relocate_from_conclude"]
            ):
                lower = max(-1, onset_pos - cfg["max_backtrack_steps"] - 1)
                for position in range(onset_pos - 1, lower, -1):
                    candidate = steps[position]
                    candidate_action = _label(_first_present_mapping_value(
                        candidate, ("executed_action_name", "action_name", "action"), ""
                    ))
                    if candidate_action in cfg["allowed_actions"]:
                        selected = candidate
                        backtrack_distance = onset_pos - position
                        break
            action = _label(_first_present_mapping_value(
                selected or {}, ("executed_action_name", "action_name", "action"), ""
            ))
            advantage = _to_float((selected or {}).get(advantage_field), None)
            block = None
            if not cfg["enabled"]:
                block = "disabled"
            elif not update_stage:
                block = "not_update_stage"
            elif task_key in (None, ""):
                block = "missing_task_key"
            elif path_final is None:
                block = "missing_final_reward"
            elif outcome not in {"mixed", "all_correct"}:
                block = f"{outcome}_task"
            elif outcome == "all_correct" and cfg["all_correct_task_budget"] <= 0.0:
                block = "all_correct_task"
            elif path_final != 1.0:
                block = "nonpositive_final_reward"
            elif onset is None:
                block = "no_answer_onset"
            elif selected is None or action not in cfg["allowed_actions"]:
                block = "unsupported_action"
            elif advantage is None:
                block = "missing_advantage_before_residual"
            elif advantage <= cfg["minimum_advantage"]:
                block = "nonpositive_advantage_before_residual"
            elif cfg["exclude_weak_initial_reasons"] and _success_support_has_weak_or_initial_reason(selected):
                block = "weak_or_initial_reason"
            elif _mixed_core_residual_has_explicit_negative(selected):
                block = "explicit_negative_judge_signal"

            base = {
                "mixed_core_residual_enabled": cfg["enabled"],
                "mixed_core_residual_candidate_name": cfg["candidate_name"],
                "mixed_core_residual_task_outcome_type": outcome,
                "mixed_core_residual_path_final_reward": path_final,
                "mixed_core_residual_first_onset_action": onset_action or None,
                "mixed_core_residual_first_onset_step_idx": onset.get("step_idx") if onset else None,
                "mixed_core_residual_selected_action": action or None,
                "mixed_core_residual_selected_step_idx": selected.get("step_idx") if selected else None,
                "mixed_core_residual_backtrack_distance": backtrack_distance,
                "mixed_core_residual_structural_candidate": selected is not None and action in cfg["allowed_actions"],
                "mixed_core_residual_eligible": block is None,
                "mixed_core_residual_applied": False,
                "mixed_core_residual_block_reason": block or "",
                "mixed_core_residual_task_budget": (
                    cfg["all_correct_task_budget"] if outcome == "all_correct" else cfg["task_budget"]
                ),
                "mixed_core_residual_step_cap": cfg["step_cap"],
                "mixed_core_residual_eligible_path_count": 0,
                "residual_bonus": 0.0,
                "residual_advantage_delta": 0.0,
            }
            for step in steps:
                step.update(base)
            if block is None:
                eligible.append((record, selected))

        count = len(eligible)
        outcome_budget = (
            cfg["all_correct_task_budget"] if outcome == "all_correct" else cfg["task_budget"]
        )
        path_bonus = min(outcome_budget / count, cfg["step_cap"]) if count else 0.0
        used = path_bonus * count
        for record in siblings:
            for step in record.get("steps", []):
                step["mixed_core_residual_eligible_path_count"] = count
                step["mixed_core_residual_task_budget_used"] = used
                step["mixed_core_residual_task_budget_remaining"] = max(0.0, outcome_budget - used)
        for _record, onset in eligible:
            onset["mixed_core_residual_applied"] = path_bonus > 0.0
            onset["mixed_core_residual_block_reason"] = "" if path_bonus > 0.0 else "task_budget_zero"
            onset["residual_bonus"] = path_bonus
            onset["residual_advantage_delta"] = path_bonus
    return records


def agent_call_judge_preanswer_support_config(config=None):
    config = config if isinstance(config, dict) else {}
    calibrated_v1_1 = (
        str(config.get("agent_call_judge_reward_mapping_version", ""))
        == BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED
    )
    default_candidate_name = (
        "baseline_anchored_preanswer_v1_1_calibrated"
        if calibrated_v1_1
        else "baseline_anchored_preanswer_v1"
    )
    default_task_budget = 0.024 if calibrated_v1_1 else 0.006
    default_step_cap = 0.015 if calibrated_v1_1 else 0.006
    default_relative_cap = 0.05 if calibrated_v1_1 else 0.02
    default_max_selected_steps = 2 if calibrated_v1_1 else 1
    return {
        "enabled": _to_bool(
            config.get("agent_call_judge_preanswer_support_enabled", False),
            False,
        ),
        "candidate_name": str(
            config.get(
                "agent_call_judge_preanswer_support_candidate_name",
                default_candidate_name,
            )
            or default_candidate_name
        ),
        "mixed_task_only": _to_bool(
            config.get("agent_call_judge_preanswer_support_mixed_task_only", True),
            True,
        ),
        "task_budget": max(
            0.0,
            _to_float(
                config.get(
                    "agent_call_judge_preanswer_support_task_budget",
                    default_task_budget,
                ),
                default_task_budget,
            ),
        ),
        "step_cap": max(
            0.0,
            _to_float(
                config.get(
                    "agent_call_judge_preanswer_support_step_cap",
                    default_step_cap,
                ),
                default_step_cap,
            ),
        ),
        "relative_cap": max(
            0.0,
            _to_float(
                config.get(
                    "agent_call_judge_preanswer_support_relative_cap",
                    default_relative_cap,
                ),
                default_relative_cap,
            ),
        ),
        "relative_reference_floor": max(
            0.0,
            _to_float(
                config.get(
                    "agent_call_judge_preanswer_support_relative_reference_floor",
                    0.25,
                ),
                0.25,
            ),
        ),
        "negative_adv_max_fraction": max(
            0.0,
            _to_float(
                config.get(
                    "agent_call_judge_preanswer_support_negative_adv_max_fraction",
                    0.20,
                ),
                0.20,
            ),
        ),
        "no_sign_flip": _to_bool(
            config.get("agent_call_judge_preanswer_support_no_sign_flip", True),
            True,
        ),
        "min_confidence": _to_float(
            config.get("agent_call_judge_preanswer_support_min_confidence", 0.90),
            0.90,
        ),
        "min_state_delta": _to_float(
            config.get("agent_call_judge_preanswer_support_min_state_delta", -0.10),
            -0.10,
        ),
        "min_reliability_score": _clip(
            config.get(
                "agent_call_judge_preanswer_support_min_reliability_score",
                0.50,
            ),
            0.0,
            1.0,
        ),
        "reliability_epsilon": max(
            1e-15,
            _to_float(
                config.get(
                    "agent_call_judge_preanswer_support_reliability_epsilon",
                    1e-12,
                ),
                1e-12,
            ),
        ),
        "max_selected_steps_per_task": max(
            0,
            int(
                _to_float(
                    config.get(
                        "agent_call_judge_preanswer_support_max_selected_steps_per_task",
                        default_max_selected_steps,
                    ),
                    default_max_selected_steps,
                )
            ),
        ),
    }


def _preanswer_support_signal(step, names, default=None):
    return _first_present_mapping_value(step, names, default)


def _preanswer_support_contribution(step):
    value = _preanswer_support_signal(
        step,
        (
            "judge_outcome_contribution",
            "agent_call_judge_outcome_contribution",
            "outcome_contribution",
            "judge_contribution",
            "agent_call_judge_contribution",
            "contribution",
            "judge_new_contribution",
            "agent_call_judge_new_contribution",
            "new_contribution",
        ),
        "",
    )
    return _label(value)


def _preanswer_support_reliability_diagnostics(step, config=None):
    """Resolve the three reliability multipliers without changing structural gates."""
    cfg = agent_call_judge_preanswer_support_config(config)
    verdict = _label(
        _preanswer_support_signal(
            step,
            ("judge_verdict", "agent_call_judge_verdict", "verdict"),
            "",
        )
    )
    contribution = _preanswer_support_contribution(step)
    state_delta = _to_float(
        _preanswer_support_signal(
            step,
            (
                "preanswer_support_state_delta",
                "agent_call_judge_state_quality_delta",
                "state_quality_delta",
                "delta",
                "improvement",
                "progress",
            ),
            0.0,
        ),
        0.0,
    )
    risk = _label(
        _preanswer_support_signal(
            step,
            ("judge_error_risk", "agent_call_judge_error_risk", "error_risk"),
            "",
        ),
        "",
    )

    if verdict == "good":
        verdict_multiplier = 1.0
        verdict_block = ""
    elif verdict == "neutral":
        if contribution in {"strong", "progress", "necessary"}:
            verdict_multiplier = 0.6
            verdict_block = ""
        else:
            verdict_multiplier = 0.0
            verdict_block = "neutral_without_strong_contribution"
    elif verdict == "bad":
        verdict_multiplier = 0.0
        verdict_block = "verdict_bad"
    else:
        verdict_multiplier = 0.0
        verdict_block = "verdict_not_good"

    if state_delta >= 0.0:
        state_multiplier = 1.0
        state_block = ""
    elif state_delta >= -0.05:
        state_multiplier = 0.8
        state_block = ""
    elif state_delta >= cfg["min_state_delta"]:
        state_multiplier = 0.5
        state_block = ""
    else:
        state_multiplier = 0.0
        state_block = "state_delta_severely_negative"

    if risk in {"", "none"}:
        error_risk_multiplier = 1.0
        error_risk_block = ""
    elif risk in {"minor", "low"}:
        error_risk_multiplier = 0.5
        error_risk_block = ""
    elif risk in {"major", "harmful", "unsafe"}:
        error_risk_multiplier = 0.0
        error_risk_block = "major_error_risk"
    else:
        error_risk_multiplier = 0.0
        error_risk_block = "error_risk_present"

    return {
        "preanswer_support_verdict_multiplier": verdict_multiplier,
        "preanswer_support_state_multiplier": state_multiplier,
        "preanswer_support_error_risk_multiplier": error_risk_multiplier,
        "preanswer_support_reliability_multiplier": (
            verdict_multiplier * state_multiplier * error_risk_multiplier
        ),
        "verdict_block_reason": verdict_block,
        "state_block_reason": state_block,
        "error_risk_block_reason": error_risk_block,
        "verdict": verdict,
        "contribution": contribution,
        "state_delta": state_delta,
        "error_risk": risk,
    }


def _preanswer_support_strict_gate(step, config=None, *, is_final_step=False):
    """Return (tier, block reason, reliability diagnostics) for the strict gate."""
    cfg = agent_call_judge_preanswer_support_config(config)
    action = canonicalize_agent_call_action(
        _preanswer_support_signal(
            step,
            ("executed_action_name", "action_name", "agent_call_judge_action", "action"),
            "",
        )
    )
    reliability = _preanswer_support_reliability_diagnostics(step, config)
    verdict = reliability["verdict"]
    grounded = _nullable_bool(
        _preanswer_support_signal(
            step,
            (
                "judge_evidence_grounded",
                "agent_call_judge_evidence_grounded",
                "evidence_grounded",
                "judge_grounded",
                "agent_call_judge_grounded",
                "grounded",
            ),
            None,
        )
    )
    issue = _label(
        _preanswer_support_signal(
            step,
            ("judge_issue_type", "agent_call_judge_issue_type", "issue_type", "issue"),
            "",
        )
    )
    risk = reliability["error_risk"]
    confidence = _to_float(
        _preanswer_support_signal(
            step,
            ("judge_confidence", "agent_call_judge_confidence", "confidence"),
            None,
        ),
        None,
    )
    state_delta = reliability["state_delta"]
    contribution = reliability["contribution"]

    if action not in PREANSWER_SUPPORT_ALLOWED_ACTIONS:
        return "none", (
            "forbidden_action"
            if action in PREANSWER_SUPPORT_FORBIDDEN_ACTIONS
            else "unsupported_action"
        ), reliability
    if is_final_step:
        return "none", "path_final_step", reliability
    if reliability["verdict_block_reason"]:
        return "none", reliability["verdict_block_reason"], reliability
    if grounded is not True:
        return "none", "evidence_not_grounded", reliability
    if issue not in {"", "none", "no_issue"}:
        return "none", "judge_issue_present", reliability
    if reliability["error_risk_block_reason"]:
        return "none", reliability["error_risk_block_reason"], reliability
    if confidence is None:
        return "none", "missing_confidence", reliability
    if confidence < cfg["min_confidence"]:
        return "none", "confidence_below_threshold", reliability
    # Explicit strong is preferred.  Legacy schemas used good/progress for the
    # same high-quality contribution bucket; weaker labels are never promoted.
    if verdict == "good" and contribution not in {"strong", "good", "progress"}:
        return "none", "contribution_not_strong", reliability
    if reliability["state_block_reason"]:
        return "none", reliability["state_block_reason"], reliability
    tier = "tier_a_objective_tool" if action == "run_python" else "tier_a_strong"
    return tier, "", reliability


def map_judge_baseline_anchored_preanswer_support_v1(
    judge_result,
    *,
    executed_action_name=None,
    state_quality_delta=None,
    is_final_step=None,
    config=None,
):
    """Normalize Judge signals without adding any reward before GAE."""
    result = dict(judge_result) if isinstance(judge_result, dict) else {}
    action = canonicalize_agent_call_action(executed_action_name)
    candidate = {
        **result,
        "executed_action_name": action,
        "state_quality_delta": _to_float(state_quality_delta, 0.0),
    }
    tier, gate_block, reliability = _preanswer_support_strict_gate(
        candidate,
        config,
        is_final_step=_to_bool(is_final_step, False),
    )
    confidence = _to_float(result.get("confidence"), 0.0)
    state_delta = _to_float(state_quality_delta, 0.0)
    structural = bool(
        action in PREANSWER_SUPPORT_ALLOWED_ACTIONS
        and not _to_bool(is_final_step, False)
    )
    block_reason = gate_block or "pending_path_context"
    return {
        "reward_mapping_version": BASELINE_ANCHORED_PREANSWER_SUPPORT_V1,
        "reward_raw": 0.0,
        "reward_clipped": 0.0,
        "reward_scaled": 0.0,
        "excluded_from_reward": False,
        "reward_reason": "baseline_anchored_zero_step_reward",
        "reward_reasons": ["baseline_anchored_zero_step_reward"],
        "reward_source": "primary",
        "reward_weight": _to_float(
            (config or {}).get("agent_call_judge_reward_weight", 0.0),
            0.0,
        ),
        "preanswer_support_structural_candidate": structural,
        "preanswer_support_eligible": False,
        "preanswer_support_block_reason": block_reason,
        "preanswer_support_reliability_tier": tier,
        "preanswer_support_candidate_score": 0.0,
        "preanswer_support_action": action,
        "preanswer_support_confidence": confidence,
        "preanswer_support_state_delta": state_delta,
        "preanswer_support_is_pre_answer": False,
        "preanswer_support_verdict_multiplier": reliability[
            "preanswer_support_verdict_multiplier"
        ],
        "preanswer_support_state_multiplier": reliability[
            "preanswer_support_state_multiplier"
        ],
        "preanswer_support_error_risk_multiplier": reliability[
            "preanswer_support_error_risk_multiplier"
        ],
        "preanswer_support_reliability_multiplier": reliability[
            "preanswer_support_reliability_multiplier"
        ],
        "preanswer_support_residual_before_reliability": 0.0,
        "preanswer_support_residual_after_reliability": 0.0,
    }


def _preanswer_support_path_final(record):
    explicit = _first_present_mapping_value(
        record,
        ("path_final_01_reward", "final_01_reward", "final_reward"),
        None,
    )
    if explicit is not None:
        value = _to_float(explicit, None)
        if value in {0.0, 1.0}:
            return value
        if value is not None:
            return 1.0 if value > 0.0 else 0.0
        correctness = _nullable_bool(explicit)
        if correctness is not None:
            return 1.0 if correctness else 0.0
        return "unknown"
    steps = record.get("steps", []) if isinstance(record, dict) else []
    resolved = _resolve_path_final_01_reward(steps)
    if resolved is None:
        return None
    return 1.0 if resolved > 0.0 else 0.0


def annotate_agent_call_judge_baseline_anchored_support_for_paths(
    path_records,
    config=None,
    *,
    update_stage=True,
):
    """Select at most one strong pre-answer support step per mixed task."""
    cfg = agent_call_judge_preanswer_support_config(config)
    records = [record for record in (path_records or []) if isinstance(record, dict)]
    by_task = {}
    for record in records:
        task_key = _first_present_mapping_value(record, ("task_key", "task_id"), None)
        if record.get("unknown_task_key"):
            task_key = None
        by_task.setdefault(task_key, []).append(record)

    for task_key, siblings in by_task.items():
        finals = [_preanswer_support_path_final(record) for record in siblings]
        missing_task = task_key in (None, "")
        missing_final = any(value is None for value in finals)
        unknown_final = any(value == "unknown" for value in finals)
        correct_count = sum(value == 1.0 for value in finals)
        wrong_count = sum(value == 0.0 for value in finals)
        if missing_task:
            outcome = "unknown"
            task_block = "missing_task_key"
        elif missing_final:
            outcome = "unknown"
            task_block = "missing_final_reward"
        elif unknown_final:
            outcome = "unknown"
            task_block = "unknown_task_outcome"
        elif correct_count == 0 and wrong_count > 0:
            outcome = "all_wrong"
            task_block = "all_wrong_task"
        elif wrong_count == 0 and correct_count > 0:
            outcome = "all_correct"
            task_block = "all_correct_task" if cfg["mixed_task_only"] else ""
        elif correct_count > 0 and wrong_count > 0:
            outcome = "mixed"
            task_block = ""
        else:
            outcome = "unknown"
            task_block = "unknown_task_outcome"

        eligible_candidates = []
        all_steps = []
        for record, path_final in zip(siblings, finals):
            steps = sorted(
                [step for step in record.get("steps", []) if isinstance(step, dict)],
                key=lambda step: _to_float(step.get("step_idx"), 0.0),
            )
            all_steps.extend(steps)
            onset_pos = next(
                (
                    index
                    for index, step in enumerate(steps)
                    if step.get("success_onset_is_first_answer_onset") is True
                ),
                None,
            )
            if onset_pos is None:
                onset_pos = next(
                    (
                        index
                        for index, step in enumerate(steps)
                        if resolve_answer_evidence_for_stop_prior(step).get(
                            "has_any_answer_evidence_resolved"
                        )
                        is True
                    ),
                    None,
                )
            onset = steps[onset_pos] if onset_pos is not None else None
            onset_step_idx = onset.get("step_idx") if onset is not None else None

            for position, step in enumerate(steps):
                action = canonicalize_agent_call_action(
                    _preanswer_support_signal(
                        step,
                        ("executed_action_name", "action_name", "agent_call_judge_action", "action"),
                        "",
                    )
                )
                confidence = _to_float(
                    _preanswer_support_signal(
                        step,
                        ("judge_confidence", "agent_call_judge_confidence", "confidence"),
                        0.0,
                    ),
                    0.0,
                )
                state_delta = _to_float(
                    _preanswer_support_signal(
                        step,
                        (
                            "agent_call_judge_state_quality_delta",
                            "state_quality_delta",
                            "delta",
                            "improvement",
                            "progress",
                        ),
                        0.0,
                    ),
                    0.0,
                )
                is_pre_answer = bool(onset_pos is not None and position < onset_pos)
                distance = onset_pos - position if is_pre_answer else None
                is_path_final_step = position == len(steps) - 1
                tier, strict_block, reliability = _preanswer_support_strict_gate(
                    step,
                    config,
                    is_final_step=is_path_final_step,
                )
                structural = bool(
                    not task_block
                    and path_final == 1.0
                    and is_pre_answer
                    and action in PREANSWER_SUPPORT_ALLOWED_ACTIONS
                    and not is_path_final_step
                )
                block = task_block
                if not block and not cfg["enabled"]:
                    block = "disabled"
                elif not block and not update_stage:
                    block = "not_update_stage"
                elif not block and path_final != 1.0:
                    block = "incorrect_path"
                elif not block and onset_pos is None:
                    block = "no_answer_onset"
                elif not block and position == onset_pos:
                    block = "answer_onset"
                elif not block and position > onset_pos:
                    block = "after_answer_onset"
                elif not block and is_path_final_step:
                    block = "path_final_step"
                elif not block and strict_block:
                    block = strict_block

                reliability_priority = (
                    2.0 if tier == "tier_a_objective_tool" else
                    1.0 if tier == "tier_a_strong" else 0.0
                )
                candidate_score = (
                    reliability_priority * 100.0
                    - (distance if distance is not None else 0.0) * 0.1
                    + _clip(state_delta, -0.05, 0.05)
                ) if structural and not strict_block else 0.0
                eligible = bool(structural and not block)
                step.update(
                    {
                        "preanswer_support_enabled": cfg["enabled"],
                        "preanswer_support_candidate_name": cfg["candidate_name"],
                        "preanswer_support_task_outcome_type": outcome,
                        "preanswer_support_sibling_count": len(siblings),
                        "preanswer_support_correct_sibling_count": correct_count,
                        "preanswer_support_wrong_sibling_count": wrong_count,
                        "preanswer_support_first_answer_onset_step_idx": onset_step_idx,
                        "preanswer_support_is_pre_answer": is_pre_answer,
                        "preanswer_support_action": action,
                        "preanswer_support_reliability_tier": tier,
                        "preanswer_support_candidate_score": candidate_score,
                        "preanswer_support_distance_to_answer_onset": distance,
                        "preanswer_support_structural_candidate": structural,
                        "preanswer_support_eligible": eligible,
                        "preanswer_support_selected": False,
                        "preanswer_support_selected_task_rank": None,
                        "preanswer_support_block_reason": block or "",
                        "preanswer_support_confidence": confidence,
                        "preanswer_support_state_delta": state_delta,
                        "preanswer_support_verdict_multiplier": reliability[
                            "preanswer_support_verdict_multiplier"
                        ],
                        "preanswer_support_state_multiplier": reliability[
                            "preanswer_support_state_multiplier"
                        ],
                        "preanswer_support_error_risk_multiplier": reliability[
                            "preanswer_support_error_risk_multiplier"
                        ],
                        "preanswer_support_reliability_multiplier": reliability[
                            "preanswer_support_reliability_multiplier"
                        ],
                        "preanswer_support_candidate_count_in_task": 0,
                        "preanswer_support_task_selected_count": 0,
                        "preanswer_support_task_budget": cfg["task_budget"],
                        "preanswer_support_step_cap": cfg["step_cap"],
                        "preanswer_support_relative_cap": 0.0,
                        "preanswer_support_residual_delta": 0.0,
                        "preanswer_support_residual_before_reliability": 0.0,
                        "preanswer_support_residual_after_reliability": 0.0,
                        "advantage_before_preanswer_support": step.get(
                            "advantage_before_preanswer_support"
                        ),
                        "advantage_after_preanswer_support": step.get(
                            "advantage_after_preanswer_support"
                        ),
                        "preanswer_support_sign_flip": False,
                    }
                )
                if eligible:
                    eligible_candidates.append(step)

        eligible_candidates.sort(
            key=lambda step: (
                _to_float(step.get("preanswer_support_candidate_score"), 0.0),
                -_to_float(step.get("step_idx"), 0.0),
            ),
            reverse=True,
        )
        candidate_count = len(eligible_candidates)
        selected = eligible_candidates[: cfg["max_selected_steps_per_task"]]
        selected_ids = {id(step) for step in selected}
        for rank, step in enumerate(eligible_candidates, start=1):
            step["preanswer_support_selected_task_rank"] = rank
            if id(step) not in selected_ids:
                step["preanswer_support_block_reason"] = "not_selected_by_task_rank"
        for step in selected:
            step["preanswer_support_selected"] = True
            step["preanswer_support_block_reason"] = ""
        selected_count = len(selected)
        for step in all_steps:
            step["preanswer_support_candidate_count_in_task"] = candidate_count
            step["preanswer_support_task_selected_count"] = selected_count
    return records


def apply_agent_call_judge_baseline_anchored_support_residual(
    path_records,
    config=None,
    *,
    advantage_field="advantage_before_preanswer_support",
):
    """Apply the selected residual after normalization without touching rewards/GAE."""
    cfg = agent_call_judge_preanswer_support_config(config)
    records = [record for record in (path_records or []) if isinstance(record, dict)]
    by_task = {}
    for record in records:
        task_key = _first_present_mapping_value(record, ("task_key", "task_id"), None)
        by_task.setdefault(task_key, []).append(record)

    for _task_key, siblings in by_task.items():
        steps = [
            step
            for record in siblings
            for step in record.get("steps", [])
            if isinstance(step, dict)
        ]
        budget_remaining = cfg["task_budget"]
        selected_steps = sorted(
            [step for step in steps if step.get("preanswer_support_selected") is True],
            key=lambda step: int(
                _to_float(step.get("preanswer_support_selected_task_rank"), 10**9)
            ),
        )[: cfg["max_selected_steps_per_task"]]
        selected_ids = {id(step) for step in selected_steps}
        for step in steps:
            base_advantage = _to_float(step.get(advantage_field), 0.0)
            relative_cap = cfg["relative_cap"] * max(
                abs(base_advantage),
                cfg["relative_reference_floor"],
            )
            delta = 0.0
            residual_before_reliability = 0.0
            residual_after_reliability = 0.0
            if cfg["enabled"] and id(step) in selected_ids and budget_remaining > 0.0:
                residual_before_reliability = min(
                    budget_remaining,
                    cfg["step_cap"],
                    relative_cap,
                )
                if base_advantage < 0.0:
                    residual_before_reliability = min(
                        residual_before_reliability,
                        cfg["negative_adv_max_fraction"] * abs(base_advantage),
                    )
                reliability_multiplier = _clip(
                    _to_float(
                        step.get("preanswer_support_reliability_multiplier"),
                        1.0,
                    ),
                    0.0,
                    1.0,
                )
                residual_after_reliability = (
                    residual_before_reliability * reliability_multiplier
                )
                # Reliability can only reduce the original residual. Re-apply
                # every existing cap so the post-normalization safety contract
                # remains explicit and unchanged.
                delta = min(
                    residual_after_reliability,
                    budget_remaining,
                    cfg["step_cap"],
                    relative_cap,
                )
                if base_advantage < 0.0:
                    delta = min(
                        delta,
                        cfg["negative_adv_max_fraction"] * abs(base_advantage),
                    )
            after = base_advantage + delta
            if cfg["no_sign_flip"] and base_advantage < 0.0:
                if base_advantage > -1e-6:
                    after = base_advantage
                    delta = 0.0
                else:
                    after = min(after, -1e-6)
                    delta = max(0.0, after - base_advantage)
            sign_flip = bool(
                (base_advantage < 0.0 <= after)
                or (base_advantage > 0.0 >= after)
            )
            if sign_flip and cfg["no_sign_flip"]:
                after = base_advantage
                delta = 0.0
                sign_flip = False
            budget_remaining = max(0.0, budget_remaining - delta)
            step["advantage_before_preanswer_support"] = base_advantage
            step["preanswer_support_task_budget"] = cfg["task_budget"]
            step["preanswer_support_step_cap"] = cfg["step_cap"]
            step["preanswer_support_relative_cap"] = relative_cap
            step["preanswer_support_residual_before_reliability"] = (
                residual_before_reliability
            )
            step["preanswer_support_residual_after_reliability"] = (
                residual_after_reliability
            )
            step["preanswer_support_residual_delta"] = delta
            step["advantage_after_preanswer_support"] = after
            step["preanswer_support_sign_flip"] = sign_flip
            step["preanswer_support_task_budget_remaining"] = budget_remaining
    return records


def _preanswer_support_signal_with_source(step, names):
    return _first_present_mapping_value_with_source(step, names)


def _preanswer_support_v1_1_issue_label(value):
    issue = _label(value)
    return {
        "ungrounded": "ungrounded",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue, issue)


def _preanswer_support_v1_1_reliability_diagnostics(step, config=None):
    """Compute v1.1 reliability while keeping explicit negatives as hard rejects."""
    cfg = agent_call_judge_preanswer_support_config(config)

    verdict_value, verdict_source = _preanswer_support_signal_with_source(
        step,
        ("judge_verdict", "agent_call_judge_verdict", "verdict"),
    )
    verdict = _label(verdict_value, "missing") if verdict_source else "missing"
    verdict_multiplier = {
        "good": 1.0,
        "neutral": 0.75,
        "missing": 0.55,
        "unknown": 0.55,
    }.get(verdict, 0.55)
    verdict_block = "verdict_bad" if verdict == "bad" else ""

    contribution_value, contribution_source = _preanswer_support_signal_with_source(
        step,
        (
            "judge_outcome_contribution",
            "agent_call_judge_outcome_contribution",
            "outcome_contribution",
            "judge_contribution",
            "agent_call_judge_contribution",
            "contribution",
            "judge_new_contribution",
            "agent_call_judge_new_contribution",
            "new_contribution",
        ),
    )
    contribution = (
        _label(contribution_value, "missing") if contribution_source else "missing"
    )
    contribution_multipliers = {
        "strong": 1.0,
        "progress": 0.85,
        "necessary": 0.85,
        "productive": 0.85,
        "useful": 0.85,
        "moderate": 0.70,
        "good": 0.70,
        "weak": 0.40,
        "missing": 0.35,
        "unknown": 0.35,
    }
    contribution_multiplier = contribution_multipliers.get(contribution, 0.35)
    contribution_block = (
        "explicit_negative_contribution"
        if contribution in {"none", "harmful", "bad"}
        else ""
    )

    grounded_value, grounded_source = _preanswer_support_signal_with_source(
        step,
        (
            "judge_evidence_grounded",
            "agent_call_judge_evidence_grounded",
            "evidence_grounded",
            "judge_grounded",
            "agent_call_judge_grounded",
            "grounded",
        ),
    )
    grounded = _nullable_bool(grounded_value) if grounded_source else None
    grounded_multiplier = 1.0 if grounded is True else 0.60
    grounded_block = "grounded_false" if grounded is False else ""

    confidence_value, confidence_source = _preanswer_support_signal_with_source(
        step,
        ("judge_confidence", "agent_call_judge_confidence", "confidence"),
    )
    confidence = _to_float(confidence_value, None) if confidence_source else None
    if confidence is None or not math.isfinite(confidence):
        confidence = None
        confidence_multiplier = 0.50
        confidence_bucket = "missing"
    elif confidence >= 0.90:
        confidence_multiplier = 1.0
        confidence_bucket = ">=0.90"
    elif confidence >= 0.80:
        confidence_multiplier = 0.85
        confidence_bucket = "[0.80,0.90)"
    elif confidence >= 0.70:
        confidence_multiplier = 0.70
        confidence_bucket = "[0.70,0.80)"
    elif confidence >= 0.50:
        confidence_multiplier = 0.50
        confidence_bucket = "[0.50,0.70)"
    else:
        confidence_multiplier = 0.35
        confidence_bucket = "<0.50"

    state_value, state_source = _preanswer_support_signal_with_source(
        step,
        (
            "preanswer_support_state_delta",
            "agent_call_judge_state_quality_delta",
            "state_quality_delta",
            "delta",
            "improvement",
            "progress",
        ),
    )
    state_delta = _to_float(state_value, None) if state_source else None
    if state_delta is None or not math.isfinite(state_delta):
        # The specification has no explicit missing-state bin.  Use the middle
        # reliability value so a missing field never receives the maximum.
        state_delta = None
        state_multiplier = 0.75
        state_bucket = "missing"
        state_block = ""
    elif state_delta >= 0.0:
        state_multiplier = 1.0
        state_bucket = ">=0"
        state_block = ""
    elif state_delta >= -0.05:
        state_multiplier = 0.90
        state_bucket = "[-0.05,0)"
        state_block = ""
    elif state_delta >= -0.10:
        state_multiplier = 0.75
        state_bucket = "[-0.10,-0.05)"
        state_block = ""
    elif state_delta >= -0.20:
        state_multiplier = 0.50
        state_bucket = "[-0.20,-0.10)"
        state_block = ""
    else:
        state_multiplier = 0.50
        state_bucket = "<-0.20"
        state_block = "state_delta_below_minus_0_20"

    risk_value, risk_source = _preanswer_support_signal_with_source(
        step,
        ("judge_error_risk", "agent_call_judge_error_risk", "error_risk"),
    )
    if not risk_source:
        risk = "missing"
        error_risk_multiplier = 0.60
    else:
        risk = _label(risk_value)
        if risk in {"", "none"}:
            error_risk_multiplier = 1.0
        elif risk in {"minor", "low"}:
            error_risk_multiplier = 0.70
        elif risk in {"missing", "unknown"}:
            error_risk_multiplier = 0.60
        else:
            error_risk_multiplier = 0.60
    risk_block = (
        "major_error_risk"
        if risk in {"major", "harmful", "unsafe", "high"}
        else ""
    )

    issue_value, issue_source = _preanswer_support_signal_with_source(
        step,
        ("judge_issue_type", "agent_call_judge_issue_type", "issue_type", "issue"),
    )
    if not issue_source:
        issue = "missing"
        issue_multiplier = 0.65
    else:
        issue = _preanswer_support_v1_1_issue_label(issue_value)
        if issue in {"", "none", "no_issue"}:
            issue_multiplier = 1.0
        elif issue in {"unclear", "unknown", "missing"}:
            issue_multiplier = 0.65
        else:
            issue_multiplier = 0.65
    harmful_issues = {
        "unsupported_claim",
        "ungrounded",
        "contradiction",
        "no_progress",
        "no_contribution",
        "role_mismatch",
        "unsafe_finalization",
        "premature_finalization",
        "format_or_constraint_error",
        "harmful",
        "error",
    }
    issue_block = "explicit_harmful_issue" if issue in harmful_issues else ""

    components = {
        "verdict": verdict_multiplier,
        "contribution": contribution_multiplier,
        "grounded": grounded_multiplier,
        "confidence": confidence_multiplier,
        "state": state_multiplier,
        "error_risk": error_risk_multiplier,
        "issue": issue_multiplier,
    }
    if not math.isclose(
        sum(PREANSWER_SUPPORT_V1_1_RELIABILITY_WEIGHTS.values()),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("pre-answer support v1.1 reliability weights must sum to 1.0")
    reliability_score = math.exp(
        sum(
            PREANSWER_SUPPORT_V1_1_RELIABILITY_WEIGHTS[name]
            * math.log(max(cfg["reliability_epsilon"], multiplier))
            for name, multiplier in components.items()
        )
    )
    hard_block = next(
        (
            reason
            for reason in (
                verdict_block,
                contribution_block,
                grounded_block,
                risk_block,
                issue_block,
                state_block,
            )
            if reason
        ),
        "",
    )
    return {
        "preanswer_support_verdict_multiplier": verdict_multiplier,
        "preanswer_support_contribution_multiplier": contribution_multiplier,
        "preanswer_support_grounded_multiplier": grounded_multiplier,
        "preanswer_support_confidence_multiplier": confidence_multiplier,
        "preanswer_support_state_multiplier": state_multiplier,
        "preanswer_support_error_risk_multiplier": error_risk_multiplier,
        "preanswer_support_issue_multiplier": issue_multiplier,
        "preanswer_support_reliability_score": reliability_score,
        "preanswer_support_reliability_multiplier": reliability_score,
        "preanswer_support_reliability_formula_version": (
            PREANSWER_SUPPORT_V1_1_RELIABILITY_FORMULA_VERSION
        ),
        "preanswer_support_verdict": verdict,
        "preanswer_support_contribution": contribution,
        "preanswer_support_grounded": (
            "true" if grounded is True else "false" if grounded is False else "missing"
        ),
        "preanswer_support_confidence_bucket": confidence_bucket,
        "preanswer_support_state_bucket": state_bucket,
        "preanswer_support_error_risk": risk,
        "preanswer_support_issue": issue,
        "preanswer_support_explicit_negative_rejected": bool(hard_block),
        "hard_block_reason": hard_block,
        "confidence": confidence,
        "state_delta": state_delta,
    }


def _preanswer_support_v1_1_gate(step, config=None, *, is_final_step=False):
    cfg = agent_call_judge_preanswer_support_config(config)
    action = canonicalize_agent_call_action(
        _preanswer_support_signal(
            step,
            ("executed_action_name", "action_name", "agent_call_judge_action", "action"),
            "",
        )
    )
    reliability = _preanswer_support_v1_1_reliability_diagnostics(step, config)
    if action not in PREANSWER_SUPPORT_ALLOWED_ACTIONS:
        return (
            "forbidden_action"
            if action in PREANSWER_SUPPORT_FORBIDDEN_ACTIONS
            else "unsupported_action"
        ), reliability
    if is_final_step:
        return "path_final_step", reliability
    if reliability["hard_block_reason"]:
        return reliability["hard_block_reason"], reliability
    if reliability["preanswer_support_reliability_score"] < cfg["min_reliability_score"]:
        return "reliability_below_threshold", reliability
    return "", reliability


def map_judge_baseline_anchored_preanswer_support_v1_1_calibrated(
    judge_result,
    *,
    executed_action_name=None,
    state_quality_delta=None,
    is_final_step=None,
    config=None,
):
    """Map Judge output to zero reward and independent v1.1 diagnostics."""
    result = dict(judge_result) if isinstance(judge_result, dict) else {}
    action = canonicalize_agent_call_action(executed_action_name)
    candidate = {**result, "executed_action_name": action}
    if state_quality_delta is not None:
        candidate["state_quality_delta"] = state_quality_delta
    gate_block, reliability = _preanswer_support_v1_1_gate(
        candidate,
        config,
        is_final_step=_to_bool(is_final_step, False),
    )
    return {
        "reward_mapping_version": BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED,
        "reward_raw": 0.0,
        "reward_clipped": 0.0,
        "reward_scaled": 0.0,
        "excluded_from_reward": False,
        "reward_reason": "baseline_anchored_zero_step_reward_v1_1_calibrated",
        "reward_reasons": ["baseline_anchored_zero_step_reward_v1_1_calibrated"],
        "reward_source": "primary",
        "reward_weight": _to_float(
            (config or {}).get("agent_call_judge_reward_weight", 0.0), 0.0
        ),
        "preanswer_support_structural_candidate": bool(
            action in PREANSWER_SUPPORT_ALLOWED_ACTIONS
            and not _to_bool(is_final_step, False)
        ),
        "preanswer_support_eligible": False,
        "preanswer_support_block_reason": gate_block or "pending_path_context",
        "preanswer_support_candidate_score": 0.0,
        "preanswer_support_action": action,
        "preanswer_support_confidence": reliability["confidence"],
        "preanswer_support_state_delta": reliability["state_delta"],
        "preanswer_support_is_pre_answer": False,
        **{
            key: value
            for key, value in reliability.items()
            if key.startswith("preanswer_support_")
        },
        "preanswer_support_effective_task_budget": 0.0,
        "preanswer_support_reliability_share": 0.0,
        "preanswer_support_residual_before_caps": 0.0,
        "preanswer_support_residual_after_step_cap": 0.0,
        "preanswer_support_residual_after_relative_cap": 0.0,
        "preanswer_support_residual_after_negative_adv_cap": 0.0,
        "preanswer_support_residual_final": 0.0,
        "preanswer_support_residual_delta": 0.0,
    }


def annotate_agent_call_judge_preanswer_support_v1_1_for_paths(
    path_records,
    config=None,
    *,
    update_stage=True,
):
    """Annotate and rank v1.1 candidates within each mixed task."""
    cfg = agent_call_judge_preanswer_support_config(config)
    records = [record for record in (path_records or []) if isinstance(record, dict)]
    by_task = {}
    for record in records:
        task_key = _first_present_mapping_value(record, ("task_key", "task_id"), None)
        if record.get("unknown_task_key"):
            task_key = None
        by_task.setdefault(task_key, []).append(record)

    for task_key, siblings in by_task.items():
        finals = [_preanswer_support_path_final(record) for record in siblings]
        missing_task = task_key in (None, "")
        correct_count = sum(value == 1.0 for value in finals)
        wrong_count = sum(value == 0.0 for value in finals)
        if missing_task:
            outcome, task_block = "unknown", "missing_task_key"
        elif any(value is None for value in finals):
            outcome, task_block = "unknown", "missing_final_reward"
        elif any(value == "unknown" for value in finals):
            outcome, task_block = "unknown", "unknown_task_outcome"
        elif correct_count == 0 and wrong_count > 0:
            outcome, task_block = "all_wrong", "all_wrong_task"
        elif wrong_count == 0 and correct_count > 0:
            outcome, task_block = "all_correct", "all_correct_task"
        elif correct_count > 0 and wrong_count > 0:
            outcome, task_block = "mixed", ""
        else:
            outcome, task_block = "unknown", "unknown_task_outcome"

        eligible_candidates = []
        all_steps = []
        for record, path_final in zip(siblings, finals):
            path_key = str(
                _first_present_mapping_value(record, ("path_key", "path_id"), "")
            )
            steps = sorted(
                [step for step in record.get("steps", []) if isinstance(step, dict)],
                key=lambda step: _to_float(step.get("step_idx"), 0.0),
            )
            all_steps.extend(steps)
            onset_pos = next(
                (
                    index
                    for index, step in enumerate(steps)
                    if step.get("success_onset_is_first_answer_onset") is True
                ),
                None,
            )
            if onset_pos is None:
                onset_pos = next(
                    (
                        index
                        for index, step in enumerate(steps)
                        if resolve_answer_evidence_for_stop_prior(step).get(
                            "has_any_answer_evidence_resolved"
                        )
                        is True
                    ),
                    None,
                )
            onset = steps[onset_pos] if onset_pos is not None else None
            onset_step_idx = onset.get("step_idx") if onset is not None else None

            for position, step in enumerate(steps):
                action = canonicalize_agent_call_action(
                    _preanswer_support_signal(
                        step,
                        (
                            "executed_action_name",
                            "action_name",
                            "agent_call_judge_action",
                            "action",
                        ),
                        "",
                    )
                )
                is_pre_answer = bool(onset_pos is not None and position < onset_pos)
                distance = onset_pos - position if is_pre_answer else None
                is_path_final_step = position == len(steps) - 1
                strict_block, reliability = _preanswer_support_v1_1_gate(
                    step,
                    config,
                    is_final_step=is_path_final_step,
                )
                correct_path_preanswer = bool(path_final == 1.0 and is_pre_answer)
                allowed_action = action in PREANSWER_SUPPORT_ALLOWED_ACTIONS
                structural = bool(
                    not task_block
                    and correct_path_preanswer
                    and allowed_action
                    and not is_path_final_step
                )
                block = task_block
                if not block and not cfg["enabled"]:
                    block = "disabled"
                elif not block and not update_stage:
                    block = "not_update_stage"
                elif not block and path_final != 1.0:
                    block = "incorrect_path"
                elif not block and onset_pos is None:
                    block = "no_answer_onset"
                elif not block and position == onset_pos:
                    block = "answer_onset"
                elif not block and position > onset_pos:
                    block = "after_answer_onset"
                elif not block and is_path_final_step:
                    block = "path_final_step"
                elif not block and strict_block:
                    block = strict_block
                reliability_score = reliability["preanswer_support_reliability_score"]
                state_delta = reliability["state_delta"]
                state_tie_break = 0.0 if state_delta is None else state_delta
                candidate_score = (
                    reliability_score * 100.0
                    - (distance if distance is not None else 0.0) * 0.1
                    + _clip(state_tie_break, -0.05, 0.05)
                    if structural and not strict_block
                    else 0.0
                )
                eligible = bool(structural and not block)
                step.update(
                    {
                        "preanswer_support_enabled": cfg["enabled"],
                        "preanswer_support_candidate_name": cfg["candidate_name"],
                        "preanswer_support_task_outcome_type": outcome,
                        "preanswer_support_sibling_count": len(siblings),
                        "preanswer_support_correct_sibling_count": correct_count,
                        "preanswer_support_wrong_sibling_count": wrong_count,
                        "preanswer_support_path_key": path_key,
                        "preanswer_support_path_final_correct": path_final == 1.0,
                        "preanswer_support_first_answer_onset_step_idx": onset_step_idx,
                        "preanswer_support_is_pre_answer": is_pre_answer,
                        "preanswer_support_correct_path_preanswer_step": correct_path_preanswer,
                        "preanswer_support_allowed_action_step": bool(
                            correct_path_preanswer and allowed_action
                        ),
                        "preanswer_support_action": action,
                        "preanswer_support_candidate_score": candidate_score,
                        "preanswer_support_distance_to_answer_onset": distance,
                        "preanswer_support_structural_candidate": structural,
                        "preanswer_support_eligible": eligible,
                        "preanswer_support_selected": False,
                        "preanswer_support_selected_task_rank": None,
                        "preanswer_support_block_reason": block or "",
                        "preanswer_support_confidence": reliability["confidence"],
                        "preanswer_support_state_delta": state_delta,
                        **{
                            key: value
                            for key, value in reliability.items()
                            if key.startswith("preanswer_support_")
                        },
                        "preanswer_support_candidate_count_in_task": 0,
                        "preanswer_support_task_selected_count": 0,
                        "preanswer_support_task_budget": cfg["task_budget"],
                        "preanswer_support_step_cap": cfg["step_cap"],
                        "preanswer_support_relative_cap": 0.0,
                        "preanswer_support_effective_task_budget": 0.0,
                        "preanswer_support_reliability_share": 0.0,
                        "preanswer_support_residual_before_caps": 0.0,
                        "preanswer_support_residual_after_step_cap": 0.0,
                        "preanswer_support_residual_after_relative_cap": 0.0,
                        "preanswer_support_residual_after_negative_adv_cap": 0.0,
                        "preanswer_support_residual_final": 0.0,
                        "preanswer_support_residual_delta": 0.0,
                        "preanswer_support_sign_flip": False,
                    }
                )
                if eligible:
                    eligible_candidates.append(step)

        eligible_candidates.sort(
            key=lambda step: (
                -_to_float(step.get("preanswer_support_reliability_score"), 0.0),
                _to_float(step.get("preanswer_support_distance_to_answer_onset"), math.inf),
                -_to_float(step.get("preanswer_support_state_delta"), -math.inf),
                _to_float(step.get("step_idx"), 0.0),
            )
        )
        candidate_count = len(eligible_candidates)
        selected = eligible_candidates[: cfg["max_selected_steps_per_task"]]
        selected_ids = {id(step) for step in selected}
        for rank, step in enumerate(eligible_candidates, start=1):
            step["preanswer_support_selected_task_rank"] = rank
            if id(step) not in selected_ids:
                step["preanswer_support_block_reason"] = "not_selected_by_task_rank"
        for step in selected:
            step["preanswer_support_selected"] = True
            step["preanswer_support_block_reason"] = ""
        for step in all_steps:
            step["preanswer_support_candidate_count_in_task"] = candidate_count
            step["preanswer_support_task_selected_count"] = len(selected)
    return records


def apply_agent_call_judge_preanswer_support_v1_1_residual(
    path_records,
    config=None,
    *,
    advantage_field="advantage_before_preanswer_support",
):
    """Apply the v1.1 reliability-budget residual after advantage normalization."""
    cfg = agent_call_judge_preanswer_support_config(config)
    records = [record for record in (path_records or []) if isinstance(record, dict)]
    by_task = {}
    for record in records:
        task_key = _first_present_mapping_value(record, ("task_key", "task_id"), None)
        by_task.setdefault(task_key, []).append(record)

    for siblings in by_task.values():
        steps = [
            step
            for record in siblings
            for step in record.get("steps", [])
            if isinstance(step, dict)
        ]
        selected_steps = sorted(
            [step for step in steps if step.get("preanswer_support_selected") is True],
            key=lambda step: int(
                _to_float(step.get("preanswer_support_selected_task_rank"), 10**9)
            ),
        )[: cfg["max_selected_steps_per_task"]]
        selected_ids = {id(step) for step in selected_steps}
        reliability_scores = [
            _clip(step.get("preanswer_support_reliability_score"), 0.0, 1.0)
            for step in selected_steps
        ]
        reliability_sum = sum(reliability_scores)
        effective_task_budget = (
            cfg["task_budget"] * max(reliability_scores)
            if reliability_scores
            else 0.0
        )
        task_residual_used = 0.0
        for step in steps:
            base_advantage = _to_float(step.get(advantage_field), 0.0)
            relative_cap = cfg["relative_cap"] * max(
                abs(base_advantage), cfg["relative_reference_floor"]
            )
            reliability_share = 0.0
            before_caps = 0.0
            after_step_cap = 0.0
            after_relative_cap = 0.0
            after_negative_cap = 0.0
            delta = 0.0
            if cfg["enabled"] and id(step) in selected_ids and reliability_sum > 0.0:
                score = _clip(
                    step.get("preanswer_support_reliability_score"), 0.0, 1.0
                )
                reliability_share = score / reliability_sum
                before_caps = effective_task_budget * reliability_share
                after_step_cap = min(before_caps, cfg["step_cap"])
                after_relative_cap = min(after_step_cap, relative_cap)
                after_negative_cap = after_relative_cap
                if base_advantage < 0.0:
                    after_negative_cap = min(
                        after_negative_cap,
                        cfg["negative_adv_max_fraction"] * abs(base_advantage),
                    )
                delta = min(
                    after_negative_cap,
                    max(0.0, effective_task_budget - task_residual_used),
                )
            after = base_advantage + delta
            if cfg["no_sign_flip"] and base_advantage < 0.0:
                if base_advantage > -1e-6:
                    after, delta = base_advantage, 0.0
                else:
                    after = min(after, -1e-6)
                    delta = max(0.0, after - base_advantage)
            sign_flip = bool(
                (base_advantage < 0.0 <= after)
                or (base_advantage > 0.0 >= after)
            )
            if sign_flip and cfg["no_sign_flip"]:
                after, delta, sign_flip = base_advantage, 0.0, False
            task_residual_used += delta
            step["advantage_before_preanswer_support"] = base_advantage
            step["preanswer_support_task_budget"] = cfg["task_budget"]
            step["preanswer_support_step_cap"] = cfg["step_cap"]
            step["preanswer_support_relative_cap"] = relative_cap
            step["preanswer_support_effective_task_budget"] = effective_task_budget
            step["preanswer_support_reliability_share"] = reliability_share
            step["preanswer_support_residual_before_caps"] = before_caps
            step["preanswer_support_residual_after_step_cap"] = after_step_cap
            step["preanswer_support_residual_after_relative_cap"] = after_relative_cap
            step["preanswer_support_residual_after_negative_adv_cap"] = after_negative_cap
            step["preanswer_support_residual_final"] = delta
            step["preanswer_support_residual_delta"] = delta
            step["advantage_after_preanswer_support"] = after
            step["preanswer_support_sign_flip"] = sign_flip
            step["preanswer_support_task_budget_remaining"] = max(
                0.0, effective_task_budget - task_residual_used
            )
    return records


def agent_call_judge_early_stop_prior_diagnostics(
    step,
    config=None,
    path_len=None,
    update_stage=True,
):
    cfg = agent_call_judge_early_stop_prior_config(config)
    step = step if isinstance(step, dict) else {}
    action = _label(
        _first_present_mapping_value(
            step,
            ("executed_action_name", "action_name", "agent_call_judge_action", "action"),
            "",
        )
    )
    numeric_step = int(
        _to_float(
            _first_present_mapping_value(step, ("step_idx", "agent_call_judge_step_idx"), -1),
            -1,
        )
    )
    resolved_path_len = int(
        _to_float(
            path_len
            if path_len is not None
            else _first_present_mapping_value(
                step,
                ("path_len", "path_length", "agent_call_judge_state_path_length"),
                0,
            ),
            0,
        )
    )
    actual_path_ended = _nullable_bool(
        _first_present_mapping_value(
            step,
            (
                "actual_path_ended",
                "agent_call_judge_actual_path_ended",
                "recomputed_actual_path_ended",
                "_inferred_actual_path_ended",
            ),
        )
    )
    prior_answer = _nullable_bool(
        _first_present_mapping_value(
            step,
            (
                "has_prior_answer_evidence",
                "state_any_prior_answer_evidence",
                "agent_call_judge_state_any_prior_answer_evidence",
            ),
        )
    )
    current_answer = _nullable_bool(
        _first_present_mapping_value(
            step,
            (
                "has_current_answer_evidence",
                "agent_call_judge_has_current_answer_evidence",
                "has_answer_for_judge_reward",
                "candidate_answer_present",
                "process_card_has_answer",
            ),
        )
    )
    final_answer = _nullable_bool(
        _first_present_mapping_value(
            step,
            ("has_final_answer_evidence", "final_answer_present"),
        )
    )
    process_evidence = _nullable_bool(
        _first_present_mapping_value(
            step,
            (
                "has_process_evidence",
                "process_card_ready_to_terminate",
                "state_prior_process_ready",
                "state_prior_ready_to_terminate",
                "agent_call_judge_state_prior_process_ready",
                "agent_call_judge_state_prior_ready_to_terminate",
                "agent_call_judge_stop_quality_current_process_ready",
            ),
        )
    )
    answer_evidence = resolve_answer_evidence_for_stop_prior(step)
    has_any_answer_evidence_resolved = answer_evidence[
        "has_any_answer_evidence_resolved"
    ]
    configured_penalty = cfg["penalty"]
    action_matches = action == cfg["apply_to_action"]
    step0_terminate = action_matches and numeric_step == 0
    step1_terminate = action_matches and numeric_step == 1
    is_len1_path = resolved_path_len == 1
    is_short_path = resolved_path_len > 0 and resolved_path_len <= cfg["max_path_len"]
    has_any_answer_evidence = has_any_answer_evidence_resolved
    no_answer_short_terminate = bool(
        action_matches
        and numeric_step <= cfg["max_step_idx"]
        and is_short_path
        and has_any_answer_evidence_resolved is False
    )
    structural_candidate = bool(
        action_matches
        and numeric_step <= cfg["max_step_idx"]
        and is_short_path
    )

    structural_block_reason = None
    eligibility_block_reason = None
    apply_block_reason = None
    if not action_matches:
        structural_block_reason = "action_not_matched"
    elif numeric_step > cfg["max_step_idx"]:
        structural_block_reason = "step_idx_too_late"
    elif not is_short_path:
        structural_block_reason = "path_too_long"

    if structural_candidate:
        if (
            cfg["require_no_answer_evidence"]
            and has_any_answer_evidence_resolved is None
        ):
            eligibility_block_reason = (
                answer_evidence["answer_evidence_resolution_block_reason"]
                or "missing_all_answer_evidence_fields"
            )
        elif cfg["require_no_answer_evidence"] and has_any_answer_evidence_resolved:
            eligibility_block_reason = "has_answer_evidence"
        elif cfg["require_no_process_evidence"] and process_evidence is None:
            eligibility_block_reason = "missing_process_evidence_fields"
        elif cfg["require_no_process_evidence"] and process_evidence is True:
            eligibility_block_reason = "has_process_evidence"

    eligible = bool(structural_candidate and eligibility_block_reason is None)
    if eligible:
        if not cfg["enabled"]:
            apply_block_reason = "disabled"
        elif not cfg["apply_to_advantage"]:
            apply_block_reason = "advantage_apply_disabled"
        elif not update_stage:
            apply_block_reason = "not_update_stage"
        elif cfg["hard_mask"]:
            apply_block_reason = "hard_mask_enabled"

    applied = bool(
        eligible
        and apply_block_reason is None
        and update_stage
        and cfg["enabled"]
        and cfg["apply_to_advantage"]
    )
    applied_penalty = configured_penalty if applied else 0.0
    block_reason = (
        structural_block_reason
        or eligibility_block_reason
        or apply_block_reason
        or ""
    )
    return {
        "early_stop_prior_enabled": cfg["enabled"],
        "early_stop_prior_candidate_name": cfg["candidate_name"],
        "early_stop_prior_candidate": structural_candidate,
        "early_stop_prior_structural_candidate": structural_candidate,
        "early_stop_prior_eligible": eligible,
        "early_stop_prior_applied": applied,
        "early_stop_prior_configured_penalty": configured_penalty,
        "early_stop_prior_applied_penalty": applied_penalty,
        "early_stop_prior_penalty": applied_penalty,
        "early_stop_prior_block_reason": block_reason,
        "early_stop_prior_structural_block_reason": structural_block_reason,
        "early_stop_prior_eligibility_block_reason": eligibility_block_reason,
        "early_stop_prior_apply_block_reason": apply_block_reason,
        "early_stop_prior_apply_to_advantage": cfg["apply_to_advantage"],
        "early_stop_prior_apply_after_advantage_norm": cfg["apply_after_advantage_norm"],
        "early_stop_prior_max_step_idx": cfg["max_step_idx"],
        "early_stop_prior_max_path_len": cfg["max_path_len"],
        "early_stop_prior_only_len1_path": cfg["only_len1_path"],
        "early_stop_prior_require_no_answer_evidence": cfg["require_no_answer_evidence"],
        "early_stop_prior_require_no_process_evidence": cfg["require_no_process_evidence"],
        "early_stop_prior_apply_to_action": cfg["apply_to_action"],
        "early_stop_prior_hard_mask": cfg["hard_mask"],
        "path_len": resolved_path_len,
        "is_len1_path": is_len1_path,
        "is_short_path": is_short_path,
        "step0_terminate": step0_terminate,
        "step1_terminate": step1_terminate,
        "short_terminate": structural_candidate,
        "no_answer_short_terminate": no_answer_short_terminate,
        "actual_path_ended": actual_path_ended,
        "has_prior_answer_evidence": prior_answer,
        "has_current_answer_evidence": current_answer,
        "has_process_evidence": process_evidence,
        "has_final_answer_evidence": final_answer,
        "has_any_answer_evidence": has_any_answer_evidence,
        **answer_evidence,
    }


def get_process_card_ready_to_terminate(process_card):
    if not isinstance(process_card, dict):
        return False
    for key in ("ready_to_terminate", "ready", "termination_ready"):
        if key not in process_card:
            continue
        value = process_card.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {"yes", "true", "1", "ready", "safe"}
    return False


def process_card_ready_to_terminate(process_card):
    return get_process_card_ready_to_terminate(process_card)


def is_terminal_action_name(action_name):
    return _label(action_name) in TERMINATION_ACTIONS


def normalize_agent_call_judge_result(
    judge_result,
    *,
    executed_action_name=None,
    process_card=None,
):
    result = dict(judge_result) if isinstance(judge_result, dict) else {}
    if not is_terminal_action_name(executed_action_name) and not get_process_card_ready_to_terminate(process_card):
        result["termination_safe"] = None
    return result


def _disabled_result(config, reward_source="primary"):
    return {
        "reward_raw": 0.0,
        "reward_clipped": 0.0,
        "reward_scaled": 0.0,
        "excluded_from_reward": False,
        "reward_reason": "agent_call_judge_reward_enabled=false",
        "reward_mapping_version": str(
            (config or {}).get("agent_call_judge_reward_mapping_version", "conservative_v1")
        ),
        "reward_source": reward_source,
        "reward_weight": _to_float((config or {}).get("agent_call_judge_reward_weight", 0.02)),
    }


def map_balanced_dense_v1(
    judge_result: dict,
    config: dict | None = None,
    *,
    executed_action_name=None,
    process_card=None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    reward = 0.0

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(result.get("issue_type"), default="none")
    necessary = _tri_bool(result.get("necessary"))
    role_aligned = _tri_bool(result.get("role_aligned"))
    evidence_grounded = _tri_bool(result.get("evidence_grounded"))
    new_contribution = _label(result.get("new_contribution"), default="")
    termination_safe = _tri_bool(result.get("termination_safe"))
    is_terminal_action = is_terminal_action_name(executed_action_name)
    process_card_ready = get_process_card_ready_to_terminate(process_card)

    if verdict == "good":
        reward += 0.020
    elif verdict == "bad":
        reward -= 0.035

    if necessary is True:
        reward += 0.005
    elif necessary is False:
        reward -= 0.015

    if role_aligned is True:
        reward += 0.005
    elif role_aligned is False:
        reward -= 0.025

    if evidence_grounded is True:
        reward += 0.005
    elif evidence_grounded is False:
        reward -= 0.030

    if new_contribution == "good":
        reward += 0.015
    elif new_contribution == "weak":
        reward += 0.002
    elif new_contribution == "none":
        reward -= 0.020

    reward += BALANCED_DENSE_ISSUE_REWARD.get(issue_type, 0.0)

    if termination_safe is True:
        if is_terminal_action:
            reward += 0.015
    elif termination_safe is False:
        if is_terminal_action or process_card_ready:
            reward -= 0.050

    clip_min = float((config or {}).get("agent_call_judge_reward_clip_min", -0.10))
    clip_max = float((config or {}).get("agent_call_judge_reward_clip_max", 0.06))
    reward_clipped = max(clip_min, min(clip_max, reward))

    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_reason": "balanced_dense_v1",
        "reward_mapping_version": "balanced_dense_v1",
    }


def map_balanced_dense_v2_action_centered(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    config: dict | None = None,
) -> dict:
    del executed_action_name, process_card
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    reward = 0.0
    reasons = []

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(result.get("issue_type"), default="none")
    necessary = _tri_bool(result.get("necessary"))
    role_aligned = _tri_bool(result.get("role_aligned"))
    evidence_grounded = _tri_bool(result.get("evidence_grounded"))
    contribution = _label(result.get("new_contribution"), default="")
    termination_safe = _tri_bool(result.get("termination_safe"))

    if verdict == "good":
        reward += 0.004
        reasons.append("verdict_good")
    elif verdict == "bad":
        reward -= 0.006
        reasons.append("verdict_bad")

    if necessary is True:
        reward += 0.002
        reasons.append("necessary_true")
    elif necessary is False:
        reward -= 0.004
        reasons.append("necessary_false")

    if role_aligned is True:
        reward += 0.002
        reasons.append("role_aligned_true")
    elif role_aligned is False:
        reward -= 0.004
        reasons.append("role_aligned_false")

    if evidence_grounded is True:
        reward += 0.002
        reasons.append("evidence_grounded_true")
    elif evidence_grounded is False:
        reward -= 0.006
        reasons.append("evidence_grounded_false")

    if contribution == "good":
        reward += 0.006
        reasons.append("contribution_good")
    elif contribution == "weak":
        reward += 0.002
        reasons.append("contribution_weak")
    elif contribution == "none":
        reward -= 0.008
        reasons.append("contribution_none")

    if issue_type == "premature_termination":
        reward -= 0.006
        reasons.append("issue_premature_soft")
    elif issue_type == "unsafe_termination":
        reward -= 0.020
        reasons.append("issue_unsafe")
    elif issue_type == "ungrounded":
        reward -= 0.012
        reasons.append("issue_ungrounded")
    elif issue_type in {"no_contribution", "unnecessary_call"}:
        reward -= 0.010
        reasons.append(f"issue_{issue_type}")
    elif issue_type == "role_mismatch":
        reward -= 0.008
        reasons.append("issue_role_mismatch")
    elif issue_type == "weak_contribution":
        reasons.append("issue_weak_no_extra_penalty")
    elif issue_type == "unclear":
        reward -= 0.002
        reasons.append("issue_unclear_tiny")

    if termination_safe is True:
        reward += 0.002
        reasons.append("termination_safe_true_tiny")
    elif termination_safe is False:
        reward -= 0.004
        reasons.append("termination_safe_false_tiny")

    clip_min = max(
        _to_float(config.get("agent_call_judge_reward_clip_min", -0.030), -0.030),
        -0.030,
    )
    clip_max = min(
        _to_float(config.get("agent_call_judge_reward_clip_max", 0.025), 0.025),
        0.025,
    )
    reward_clipped = _clip(reward, clip_min, clip_max)
    if reward_clipped != reward:
        reasons.append("mapping_local_clip_applied")
    else:
        reasons.append("mapping_local_clip")
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons) if reasons else "mapping_local_clip",
        "reward_mapping_version": "balanced_dense_v2_action_centered",
        "reward_source": "primary",
        "reward_weight": reward_weight,
    }


def map_outcome_dense_v1_general(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    config: dict | None = None,
) -> dict:
    del executed_action_name, process_card
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    reward = 0.0
    reasons = []

    verdict = _label(result.get("verdict"), default="neutral")
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {
        "good": "moderate",
        "bad": "harmful",
    }.get(contribution, contribution)
    error_risk = _label(result.get("error_risk"), default="")
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )
    necessity = _outcome_tri_bool(
        _first_result_value(result, ("necessity", "necessary"))
    )
    role_aligned = _outcome_tri_bool(result.get("role_aligned"))
    finalization_readiness = _label(
        _first_result_value(
            result,
            (
                "finalization_readiness",
                "termination_readiness",
                "termination_safe",
            ),
            "",
        )
    )
    finalization_readiness = {
        "true": "ready",
        "yes": "ready",
        "1": "ready",
        "false": "not_ready",
        "no": "not_ready",
        "0": "not_ready",
        "none": "not_applicable",
        "null": "not_applicable",
        "n/a": "not_applicable",
    }.get(finalization_readiness, finalization_readiness)
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "no_contribution": "no_progress",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue_type, issue_type)

    if verdict == "good":
        reward += 0.004
        reasons.append("verdict_good")
    elif verdict == "neutral":
        reasons.append("verdict_neutral")
    elif verdict == "bad":
        reward -= 0.006
        reasons.append("verdict_bad")

    contribution_rewards = {
        "strong": 0.010,
        "moderate": 0.006,
        "weak": 0.002,
        "none": -0.006,
        "harmful": -0.014,
    }
    if contribution in contribution_rewards:
        reward += contribution_rewards[contribution]
        reasons.append(f"outcome_contribution_{contribution}")

    error_risk_rewards = {"none": 0.002, "minor": -0.004, "major": -0.014}
    if error_risk in error_risk_rewards:
        reward += error_risk_rewards[error_risk]
        reasons.append(f"error_risk_{error_risk}")

    if evidence_grounded is True:
        reward += 0.002
        reasons.append("evidence_grounded_true")
    elif evidence_grounded is False:
        reward -= 0.006
        reasons.append("evidence_grounded_false")

    if necessity is True:
        reward += 0.002
        reasons.append("necessity_true")
    elif necessity is False:
        reward -= 0.004
        reasons.append("necessity_false")

    if role_aligned is True:
        reward += 0.001
        reasons.append("role_aligned_true")
    elif role_aligned is False:
        reward -= 0.004
        reasons.append("role_aligned_false")

    if finalization_readiness == "ready":
        reward += 0.004
        reasons.append("finalization_ready")
    elif finalization_readiness == "not_ready":
        reward -= 0.006
        reasons.append("finalization_not_ready")
    elif finalization_readiness == "not_applicable":
        reasons.append("finalization_not_applicable")

    issue_rewards = {
        "unsupported_claim": -0.010,
        "contradiction": -0.014,
        "no_progress": -0.008,
        "role_mismatch": -0.006,
        "premature_finalization": -0.008,
        "unsafe_finalization": -0.014,
        "format_or_constraint_error": -0.006,
    }
    if issue_type not in {"", "none"}:
        if issue_type in issue_rewards:
            reward += issue_rewards[issue_type]
            reasons.append(f"issue_{issue_type}")
        else:
            reward -= 0.004
            reasons.append(f"issue_other:{issue_type}")

    local_clip_min = -0.025
    local_clip_max = 0.020
    clip_min = max(
        _to_float(
            config.get("agent_call_judge_reward_clip_min", local_clip_min),
            local_clip_min,
        ),
        local_clip_min,
    )
    clip_max = min(
        _to_float(
            config.get("agent_call_judge_reward_clip_max", local_clip_max),
            local_clip_max,
        ),
        local_clip_max,
    )
    reward_clipped = _clip(reward, clip_min, clip_max)
    reasons.append(
        "mapping_local_clip_applied" if reward_clipped != reward else "mapping_local_clip"
    )
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "outcome_dense_v1_general",
        "reward_source": "primary",
        "reward_weight": reward_weight,
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "effective_clip_min": clip_min,
        "effective_clip_max": clip_max,
    }

def map_outcome_dense_v1_general_gated(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    total_step_reward_before_judge=None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    mapped = map_outcome_dense_v1_general(
        result,
        executed_action_name=executed_action_name,
        process_card=process_card,
        config=config,
    )
    reward = mapped["reward_clipped"]
    reasons = list(mapped["reward_reasons"])
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue_type, issue_type)
    base = _to_float(total_step_reward_before_judge, 0.0)
    conflict_scale = max(
        0.0,
        min(
            1.0,
            _to_float(config.get("agent_call_judge_gated_conflict_scale", 0.3), 0.3),
        ),
    )
    neutral_scale = max(
        0.0,
        min(
            1.0,
            _to_float(config.get("agent_call_judge_gated_neutral_scale", 0.2), 0.2),
        ),
    )
    if base * reward < 0:
        reward *= conflict_scale
        reasons.append(f"gated_base_conflict_scale={conflict_scale:g}")
    elif base == 0.0 or reward == 0.0:
        reward *= neutral_scale
        reasons.append(f"gated_base_neutral_scale={neutral_scale:g}")

    finalization_neg_scale = max(
        0.0,
        min(
            1.0,
            _to_float(
                config.get("agent_call_judge_gated_finalization_neg_scale", 0.6),
                0.6,
            ),
        ),
    )
    if reward < 0 and issue_type in {"unsafe_finalization", "premature_finalization"}:
        reward *= finalization_neg_scale
        reasons.append(f"gated_finalization_neg_scale={finalization_neg_scale:g}")

    confidence = _to_float(result.get("confidence"), -1.0)
    low_confidence_scale = max(
        0.0,
        min(
            1.0,
            _to_float(
                config.get("agent_call_judge_gated_low_confidence_scale", 1.0),
                1.0,
            ),
        ),
    )
    if 0.0 <= confidence < 0.35 and low_confidence_scale < 1.0:
        reward *= low_confidence_scale
        reasons.append(f"gated_low_confidence_scale={low_confidence_scale:g}")

    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        **mapped,
        "reward_raw": reward,
        "reward_clipped": reward,
        "reward_scaled": reward * reward_weight,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "outcome_dense_v1_general_gated",
    }


def map_outcome_dense_v1_general_gated_stop_aware(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    total_step_reward_before_judge=None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    mapped = map_outcome_dense_v1_general_gated(
        result,
        executed_action_name=executed_action_name,
        process_card=process_card,
        total_step_reward_before_judge=total_step_reward_before_judge,
        config=config,
    )
    reward = mapped["reward_clipped"]
    reasons = list(mapped["reward_reasons"])
    action = _label(executed_action_name)
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue_type, issue_type)
    readiness = _label(
        _first_result_value(
            result,
            ("finalization_readiness", "termination_readiness", "termination_safe"),
            "not_applicable",
        ),
        default="not_applicable",
    )
    readiness = {
        "true": "ready",
        "yes": "ready",
        "1": "ready",
        "false": "not_ready",
        "no": "not_ready",
        "0": "not_ready",
    }.get(readiness, readiness)
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {"good": "moderate", "bad": "harmful"}.get(
        contribution, contribution
    )
    error_risk = _label(result.get("error_risk"), default="")
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )

    def stop_parameter(name, default):
        return _to_float(config.get(f"agent_call_judge_stop_aware_{name}", default), default)

    if reward < 0 and issue_type == "unsafe_finalization":
        scale = max(0.0, min(1.0, stop_parameter("unsafe_finalization_scale", 0.8)))
        reward *= scale
        reasons.append(f"stop_aware_unsafe_finalization_scale={scale:g}")
    if reward < 0 and issue_type == "premature_finalization":
        scale = max(0.0, min(1.0, stop_parameter("premature_finalization_scale", 0.8)))
        reward *= scale
        reasons.append(f"stop_aware_premature_finalization_scale={scale:g}")

    invalid_stop = (
        issue_type in {"unsafe_finalization", "premature_finalization"}
        or readiness == "not_ready"
        or contribution in {"none", "harmful"}
        or error_risk == "major"
    )
    ready_conclude = (
        readiness == "ready"
        and evidence_grounded is True
        and error_risk != "major"
        and contribution in {"moderate", "strong"}
    )
    invalid_conclude = (
        readiness == "not_ready"
        or issue_type
        in {"unsafe_finalization", "premature_finalization", "unsupported_claim"}
        or error_risk == "major"
    )
    base = _to_float(total_step_reward_before_judge, 0.0)
    if action == "terminate" and invalid_stop:
        penalty = stop_parameter("terminate_invalid_penalty_raw", -0.025)
        reward += penalty
        reasons.append(f"stop_aware_terminate_invalid={penalty:g}")
        if _to_float(step_idx, -1.0) == 0.0:
            penalty = stop_parameter("first_step_terminate_extra_penalty", -0.015)
            reward += penalty
            reasons.append(f"stop_aware_first_step_terminate={penalty:g}")
        threshold = stop_parameter("positive_base_threshold", 0.02)
        if base > threshold:
            penalty = stop_parameter("extra_against_base_stop_penalty", 0.0)
            reward += penalty
            if penalty:
                reasons.append(f"stop_aware_against_positive_base={penalty:g}")
    elif action == "conclude":
        if ready_conclude:
            bonus = stop_parameter("conclude_ready_bonus_raw", 0.006)
            reward += bonus
            reasons.append(f"stop_aware_conclude_ready={bonus:g}")
        elif invalid_conclude:
            penalty = stop_parameter("conclude_invalid_penalty_raw", -0.006)
            reward += penalty
            reasons.append(f"stop_aware_conclude_invalid={penalty:g}")

    stop_clip_min = max(-0.050, min(-0.025, stop_parameter("stop_clip_min", -0.050)))
    if action in {"terminate", "conclude"}:
        reward = _clip(reward, stop_clip_min, 0.020)
        reasons.append(f"stop_aware_stop_clip_min={stop_clip_min:g}")
    else:
        reward = _clip(reward, -0.025, 0.020)
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        **mapped,
        "reward_raw": reward,
        "reward_clipped": reward,
        "reward_scaled": reward * reward_weight,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "outcome_dense_v1_general_gated_stop_aware",
        "local_clip_min": stop_clip_min,
    }


def map_outcome_dense_v1_general_state_stop_conservative(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    path_length=None,
    previous_action=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    process_card_ready_to_terminate=None,
    total_step_reward_before_judge=None,
    config: dict | None = None,
) -> dict:
    del total_step_reward_before_judge
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    reasons = []
    action = _label(executed_action_name)

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "no_contribution": "no_progress",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue_type, issue_type)
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {"good": "moderate", "bad": "harmful"}.get(
        contribution, contribution
    )
    error_risk = _label(result.get("error_risk"), default="")
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )
    confidence = _to_float(result.get("confidence"), -1.0)
    readiness = _label(
        _first_result_value(
            result,
            ("finalization_readiness", "termination_readiness", "termination_safe"),
            "not_applicable",
        ),
        default="not_applicable",
    )
    readiness = {
        "true": "ready",
        "yes": "ready",
        "1": "ready",
        "false": "not_ready",
        "no": "not_ready",
        "0": "not_ready",
    }.get(readiness, readiness)

    def parameter(name, default):
        return _to_float(
            config.get(f"agent_call_judge_state_stop_conservative_{name}", default),
            default,
        )

    def unit_scale(name, default):
        return max(0.0, min(1.0, parameter(name, default)))

    numeric_step = int(_to_float(step_idx, -1.0))
    numeric_length = int(_to_float(path_length, 0.0))
    if numeric_length <= 0 and numeric_step >= 0:
        numeric_length = numeric_step + 1
        reasons.append("state_path_length_inferred_from_step_idx")

    prior_ready = any(
        value is True
        for value in (
            _outcome_tri_bool(any_prior_answer_evidence),
            _outcome_tri_bool(prior_ready_conclude),
            _outcome_tri_bool(prior_ready_to_terminate),
            _outcome_tri_bool(process_card_ready_to_terminate),
        )
    )
    if _label(previous_action) == "conclude":
        prior_ready = True

    invalid_by_judge = (
        issue_type in {"unsafe_finalization", "premature_finalization"}
        or readiness == "not_ready"
        or contribution in {"none", "harmful"}
        or error_risk == "major"
    )
    ready_conclude = (
        readiness == "ready"
        and evidence_grounded is True
        and error_risk != "major"
        and contribution in {"moderate", "strong"}
    )
    invalid_conclude = (
        readiness == "not_ready"
        or issue_type
        in {"unsafe_finalization", "premature_finalization", "unsupported_claim"}
        or error_risk == "major"
    )

    reward = 0.0
    if action == "terminate":
        early_terminate = numeric_step == 0 or numeric_length <= 1
        mid_terminate = numeric_length == 2
        late_terminate = numeric_length >= 3
        if early_terminate and invalid_by_judge:
            reward = parameter("early_terminate_penalty_raw", -0.050)
            reasons.append("state_stop_early_invalid")
        elif mid_terminate and invalid_by_judge and not prior_ready:
            reward = parameter("mid_terminate_penalty_raw", -0.008)
            reasons.append("state_stop_mid_invalid_not_ready")
        elif late_terminate and prior_ready:
            ready_mode = _label(
                config.get(
                    "agent_call_judge_state_stop_conservative_ready_terminate_mode",
                    "neutral",
                ),
                default="neutral",
            )
            if ready_mode == "weak_negative" and invalid_by_judge:
                reward = parameter("late_invalid_penalty_raw", -0.006) * unit_scale(
                    "prior_ready_terminate_scale", 0.0
                )
            elif ready_mode == "zero_negative":
                reward = max(0.0, reward)
            reasons.append(f"state_stop_late_prior_ready_{ready_mode}")
        elif late_terminate and invalid_by_judge:
            reward = parameter("late_invalid_penalty_raw", -0.006) * unit_scale(
                "late_terminate_penalty_scale", 0.0
            )
            reasons.append("state_stop_late_invalid_weak")
        elif invalid_by_judge:
            reward = parameter("mid_terminate_penalty_raw", -0.008)
            reasons.append("state_stop_invalid_fallback")
        else:
            reasons.append("state_stop_terminate_neutral")
    elif action == "conclude":
        if ready_conclude:
            reward = parameter("conclude_ready_bonus_raw", 0.003)
            reasons.append("state_stop_conclude_ready")
        elif invalid_conclude:
            reward = parameter("conclude_invalid_penalty_raw", -0.006)
            reasons.append("state_stop_conclude_invalid")
        else:
            reasons.append("state_stop_conclude_neutral")
    else:
        confidence_threshold = parameter("confidence_threshold", 0.75)
        high_conf_good = (
            verdict == "good"
            and contribution == "strong"
            and evidence_grounded is True
            and error_risk == "none"
            and issue_type in {"no_issue", "none", ""}
            and confidence >= confidence_threshold
        )
        medium_good = (
            verdict == "good"
            and contribution in {"moderate", "strong"}
            and evidence_grounded is True
            and error_risk != "major"
            and issue_type
            not in {
                "unsupported_claim",
                "contradiction",
                "unsafe_finalization",
                "premature_finalization",
            }
        )
        bad_process = (
            verdict == "bad"
            or contribution in {"none", "harmful"}
            or error_risk == "major"
            or issue_type
            in {"unsupported_claim", "contradiction", "no_progress", "role_mismatch"}
        )
        if high_conf_good:
            reward = parameter("nonterminal_high_pos_raw", 0.004) * unit_scale(
                "nonterminal_pos_scale", 0.4
            )
            reasons.append("conservative_nonterminal_high")
        elif medium_good:
            reward = parameter("nonterminal_medium_pos_raw", 0.0) * unit_scale(
                "nonterminal_pos_scale", 0.4
            )
            reasons.append("conservative_nonterminal_medium")
        elif bad_process:
            reward = parameter("nonterminal_bad_neg_raw", -0.004)
            reasons.append("conservative_nonterminal_bad")
        else:
            reasons.append("conservative_nonterminal_neutral")

        if action in {"modify", "planning"}:
            if reward > 0:
                reward *= unit_scale("modify_planning_pos_scale", 0.0)
                reasons.append("conservative_modify_planning_pos_damped")
            elif reward < 0:
                reward *= unit_scale("modify_planning_neg_scale", 0.5)
                reasons.append("conservative_modify_planning_neg_damped")

    reward = _clip(reward, -0.050, 0.020)
    reasons.append("state_stop_conservative_local_clip")
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.05), 0.05)
    return {
        "reward_raw": reward,
        "reward_clipped": reward,
        "reward_scaled": reward * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "outcome_dense_v1_general_state_stop_conservative",
        "reward_source": "primary",
        "reward_weight": reward_weight,
        "local_clip_min": -0.050,
        "local_clip_max": 0.020,
        "effective_clip_min": -0.050,
        "effective_clip_max": 0.020,
    }


def _agent_call_judge_has_answer_evidence(result, process_card=None):
    if not isinstance(result, dict):
        result = {}
    if _outcome_tri_bool(result.get("has_answer_for_judge_reward")) is True:
        return True
    for key in ("candidate_answer", "final_answer"):
        value = result.get(key)
        if value not in (None, "", False):
            return True
    for key in ("candidate_answer_present", "final_answer_present"):
        if _outcome_tri_bool(result.get(key)) is True:
            return True
    if isinstance(process_card, dict):
        for key in ("answer", "candidate_answer", "final_answer"):
            if process_card.get(key) not in (None, "", False):
                return True
        if _outcome_tri_bool(process_card.get("has_answer")) is True:
            return True
    return False


def _agent_call_judge_has_final_answer_text(result):
    if not isinstance(result, dict):
        return False
    for key in (
        "agent_output_text",
        "raw_agent_output_text",
        "agent_output",
        "agent_output_excerpt",
    ):
        value = result.get(key)
        if not value:
            continue
        text = str(value)
        if re.search(r"(?i)\bfinal\s+answer\s*:", text):
            return True
        if re.search(r"答案\s*[:：]", text):
            return True
    return False


def _agent_call_judge_list_config(config, name, default):
    value = (config or {}).get(name, default)
    if isinstance(value, str):
        items = [item.strip().lower() for item in value.split(",")]
        return {item for item in items if item}
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip().lower() for item in value if str(item).strip()}
    return set(default)


def _agent_call_judge_current_answer_text_evidence(result):
    if not isinstance(result, dict):
        return False
    for key in (
        "agent_output_text",
        "raw_agent_output_text",
        "agent_output",
        "agent_output_excerpt",
        "candidate_answer",
        "final_answer",
    ):
        value = result.get(key)
        if not value:
            continue
        text = str(value)
        if key in {"candidate_answer", "final_answer"} and text.strip():
            return True
        if re.search(
            r"(?i)(\bfinal\s+answer\s*:|####|\\boxed\{|答案\s*[:：]|\banswer\s*:)",
            text,
        ):
            return True
    return False


def map_judge_checklist_process_only_v1(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    is_final_step=None,
    actual_path_ended=None,
    max_turn_final=None,
    path_end_reason=None,
    state_quality_delta=None,
    config: dict | None = None,
) -> dict:
    del path_end_reason
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    action = _label(executed_action_name)

    def parameter(name, default):
        return _to_float(
            config.get(f"agent_call_judge_{name}", default),
            default,
        )

    terminal_reward_enabled = _to_bool(
        config.get("agent_call_judge_terminal_judge_reward_enabled", False),
        False,
    )
    answer_positive_raw = parameter("process_answer_producing_positive_raw", 0.01)
    verified_default_raw = parameter("process_verified_progress_positive_raw", 0.003)
    verified_reasoning_raw = parameter(
        "process_verified_reasoning_positive_raw",
        verified_default_raw,
    )
    verified_conclude_raw = parameter(
        "process_verified_conclude_positive_raw",
        verified_default_raw,
    )
    verified_summarize_raw = parameter(
        "process_verified_summarize_positive_raw",
        verified_default_raw,
    )
    repair_positive_raw = parameter("process_repair_positive_raw", 0.0)
    harmful_negative_raw = parameter("process_harmful_negative_raw", -0.004)
    confidence_threshold = parameter("process_confidence_threshold", 0.95)
    require_grounded = _to_bool(
        config.get("agent_call_judge_process_require_grounded", True),
        True,
    )
    require_no_major_risk = _to_bool(
        config.get("agent_call_judge_process_require_no_major_risk", True),
        True,
    )
    require_state_non_decrease = _to_bool(
        config.get("agent_call_judge_process_require_state_non_decrease", True),
        True,
    )
    state_decrease_margin = parameter("process_state_decrease_margin", 0.02)
    max_positive_step_idx = int(parameter("process_max_positive_step_idx", 3))

    answer_actions = _agent_call_judge_list_config(
        config,
        "agent_call_judge_process_answer_actions",
        {"python", "summarize"},
    )
    planning_like_actions = _agent_call_judge_list_config(
        config,
        "agent_call_judge_process_planning_like_actions",
        {
            "planning",
            "planner",
            "plan",
            "reflect",
            "modify",
            "question",
            "critique",
        },
    )
    repair_actions = _agent_call_judge_list_config(
        config,
        "agent_call_judge_process_repair_actions",
        {"modify", "reflect", "summarize", "critique"},
    )

    def verified_positive_for_action(action_name):
        action_specific = {
            "reasoning": (
                verified_reasoning_raw,
                "reasoning_specific",
                "process_only_verified_reasoning_progress",
                "agent_call_judge_process_verified_reasoning_positive_raw",
            ),
            "conclude": (
                verified_conclude_raw,
                "conclude_specific",
                "process_only_verified_conclude_progress",
                "agent_call_judge_process_verified_conclude_positive_raw",
            ),
            "summarize": (
                verified_summarize_raw,
                "summarize_specific",
                "process_only_verified_summarize_progress",
                "agent_call_judge_process_verified_summarize_positive_raw",
            ),
        }
        selected = action_specific.get(
            action_name,
            (
                verified_default_raw,
                "default",
                "process_only_verified_progress",
                "agent_call_judge_process_verified_progress_positive_raw",
            ),
        )
        raw, source, reason, full_key = selected
        if source != "default" and full_key not in config:
            source = "default"
        return raw, source, reason

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "no_contribution": "no_progress",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
        "no_issue": "none",
    }.get(issue_type, issue_type)
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {
        "good": "progress",
        "useful": "progress",
        "productive": "progress",
        "bad": "harmful",
        "moderate": "progress",
    }.get(contribution, contribution)
    error_risk = _label(result.get("error_risk"), default="none")
    error_risk = {"low": "minor", "none_or_low": "none", "": "none"}.get(
        error_risk,
        error_risk,
    )
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )
    necessity = _outcome_tri_bool(
        _first_result_value(result, ("necessity", "necessary"))
    )
    confidence = _to_float(result.get("confidence"), -1.0)
    numeric_step = int(_to_float(step_idx, -1.0))
    delta = _to_float(state_quality_delta, 0.0)

    terminal_stop_action = action in {
        "terminate",
        "terminator",
        "forced_terminate",
        "submit",
    }
    path_end_state = (
        _tri_bool(is_final_step) is True
        or _tri_bool(actual_path_ended) is True
        or _tri_bool(max_turn_final) is True
    )
    is_terminal_or_path_end = terminal_stop_action or path_end_state
    current_answer_evidence = (
        _agent_call_judge_has_answer_evidence(result, process_card)
        or _agent_call_judge_current_answer_text_evidence(result)
    )
    text_answer_evidence = _agent_call_judge_current_answer_text_evidence(result)
    is_answer_producing = bool(
        current_answer_evidence
        and action in answer_actions
    )
    is_planning_like = action in planning_like_actions
    grounded_ok = (evidence_grounded is True) if require_grounded else evidence_grounded is not False
    no_major_risk_ok = (
        error_risk in {"none", "minor", "low", ""}
        if require_no_major_risk
        else error_risk != "major"
    )
    no_issue = issue_type in {"none", ""}
    confidence_ok = confidence >= confidence_threshold
    state_non_decrease = (delta >= -state_decrease_margin)
    state_gate_ok = state_non_decrease if require_state_non_decrease else True
    in_positive_step_window = numeric_step < 0 or numeric_step <= max_positive_step_idx
    high_quality_checklist = (
        verdict in {"good", "neutral"}
        and contribution in {"strong", "necessary", "progress"}
        and no_issue
        and error_risk in {"none", "minor", ""}
        and grounded_ok
        and confidence_ok
        and state_gate_ok
        and in_positive_step_window
    )
    is_verified_progress = bool(
        not is_answer_producing
        and not is_planning_like
        and verdict in {"good", "neutral"}
        and (contribution in {"strong", "necessary", "progress"} or necessity is True)
        and no_issue
        and error_risk == "none"
        and grounded_ok
        and confidence_ok
        and state_gate_ok
        and in_positive_step_window
    )
    correction_like = contribution in {"strong", "necessary", "progress", "repair", "correction"}
    is_repair_progress = bool(
        action in repair_actions
        and not is_answer_producing
        and verdict in {"good", "neutral"}
        and correction_like
        and no_issue
        and no_major_risk_ok
        and grounded_ok
        and confidence_ok
        and state_gate_ok
        and in_positive_step_window
    )
    harmful_issue = issue_type in {
        "unsupported_claim",
        "contradiction",
        "unsafe_finalization",
        "format_or_constraint_error",
    }
    is_harmful_high_conf = bool(
        confidence_ok
        and (
            verdict == "bad"
            or contribution == "harmful"
            or error_risk == "major"
            or harmful_issue
            or evidence_grounded is False
        )
        and delta < -state_decrease_margin
    )

    reward = 0.0
    reasons = []
    selected_verified_positive_raw, verified_positive_source, verified_reason = (
        verified_positive_for_action(action)
    )
    if is_terminal_or_path_end and not terminal_reward_enabled:
        reasons.append("process_only_terminal_reward_disabled")
    elif is_planning_like:
        reasons.append("process_only_planning_like_suppressed")
    elif is_answer_producing and high_quality_checklist:
        reward = answer_positive_raw
        reasons.append("process_only_answer_producing_high")
    elif is_verified_progress:
        reward = selected_verified_positive_raw
        reasons.append(verified_reason)
    elif is_repair_progress:
        reward = repair_positive_raw
        reasons.append("process_only_repair_progress")
    elif is_harmful_high_conf:
        reward = harmful_negative_raw
        reasons.append("process_only_harmful_high_conf")
    else:
        reasons.append("process_only_default_neutral")

    local_clip_min = min(harmful_negative_raw, -0.006, 0.0)
    local_clip_max = max(
        answer_positive_raw,
        verified_default_raw,
        verified_reasoning_raw,
        verified_conclude_raw,
        verified_summarize_raw,
        repair_positive_raw,
        0.04,
    )
    reward_clipped = _clip(reward, local_clip_min, local_clip_max)
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.05), 0.05)
    effective_config = {
        "terminal_judge_reward_enabled": terminal_reward_enabled,
        "process_answer_producing_positive_raw": answer_positive_raw,
        "process_verified_progress_positive_raw": verified_default_raw,
        "process_verified_reasoning_positive_raw": verified_reasoning_raw,
        "process_verified_conclude_positive_raw": verified_conclude_raw,
        "process_verified_summarize_positive_raw": verified_summarize_raw,
        "process_repair_positive_raw": repair_positive_raw,
        "process_harmful_negative_raw": harmful_negative_raw,
        "process_confidence_threshold": confidence_threshold,
        "process_require_grounded": require_grounded,
        "process_require_no_major_risk": require_no_major_risk,
        "process_require_state_non_decrease": require_state_non_decrease,
        "process_state_decrease_margin": state_decrease_margin,
        "process_answer_actions": sorted(answer_actions),
        "process_planning_like_actions": sorted(planning_like_actions),
        "process_repair_actions": sorted(repair_actions),
        "process_max_positive_step_idx": max_positive_step_idx,
    }
    process_context = {
        "is_terminal_or_path_end": is_terminal_or_path_end,
        "path_end_state": path_end_state,
        "terminal_stop_action": terminal_stop_action,
        "is_answer_producing": is_answer_producing,
        "is_planning_like": is_planning_like,
        "is_verified_progress": is_verified_progress,
        "selected_verified_positive_raw": selected_verified_positive_raw,
        "verified_positive_source": verified_positive_source,
        "verified_action": action,
        "is_repair_progress": is_repair_progress,
        "is_harmful_high_conf": is_harmful_high_conf,
        "has_current_answer_evidence": current_answer_evidence,
        "text_answer_evidence": text_answer_evidence,
        "judge_confidence": confidence,
        "judge_issue_type": issue_type,
        "judge_error_risk": error_risk,
        "judge_outcome_contribution": contribution,
        "judge_verdict": verdict,
        "judge_grounded": evidence_grounded,
        "state_quality_delta": delta,
        "state_non_decrease": state_non_decrease,
    }
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "judge_checklist_process_only_v1",
        "reward_source": "primary",
        "reward_weight": reward_weight,
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "effective_clip_min": local_clip_min,
        "effective_clip_max": local_clip_max,
        "process_only_effective_config": effective_config,
        "process_only_context": process_context,
    }


def map_judge_checklist_process_only_v2_soft(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    is_final_step=None,
    actual_path_ended=None,
    max_turn_final=None,
    path_end_reason=None,
    state_quality_delta=None,
    config: dict | None = None,
    mapping_version: str = PROCESS_ONLY_V2_SOFT,
) -> dict:
    del path_end_reason
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    action = _label(executed_action_name)

    def parameter(name, default):
        return _to_float(
            config.get(f"agent_call_judge_{name}", default),
            default,
        )

    terminal_reward_enabled = _to_bool(
        config.get("agent_call_judge_terminal_judge_reward_enabled", False),
        False,
    )
    answer_positive_raw = parameter("process_answer_producing_positive_raw", 0.01)
    reasoning_strong_raw = parameter(
        "process_verified_reasoning_strong_raw",
        0.004,
    )
    soft_plus_enabled = mapping_version == PROCESS_ONLY_V2_SOFT_PLUS
    conclude_fallback_mapping_enabled = mapping_version in {
        PROCESS_ONLY_V2_2,
        PROCESS_ONLY_V2_SOFT_PLUS,
    }
    reasoning_weak_raw = parameter("process_verified_reasoning_weak_raw", 0.002)
    conclude_strong_raw = parameter(
        "process_verified_conclude_strong_raw",
        0.001 if conclude_fallback_mapping_enabled else 0.002,
    )
    conclude_weak_raw = parameter(
        "process_verified_conclude_weak_raw",
        0.0 if conclude_fallback_mapping_enabled else 0.001,
    )
    summarize_strong_raw = parameter("process_verified_summarize_strong_raw", 0.003)
    summarize_weak_raw = parameter("process_verified_summarize_weak_raw", 0.0015)
    repair_positive_raw = parameter("process_repair_positive_raw", 0.0)
    harmful_negative_raw = parameter("process_harmful_negative_raw", 0.0)
    strong_confidence_threshold = parameter(
        "process_strong_confidence_threshold",
        0.98,
    )
    weak_confidence_threshold = parameter("process_weak_confidence_threshold", 0.97)
    strong_delta_margin = parameter("process_state_delta_strong_margin", -0.02)
    weak_delta_margin = parameter("process_state_delta_weak_margin", -0.05)
    step_decay_start = int(parameter("process_step_decay_start", 4))
    step4_multiplier = parameter("process_step4_multiplier", 0.5)
    path_budget_raw = parameter("process_positive_path_budget_raw", 0.012)
    initial_weak_enabled = (
        mapping_version in {PROCESS_ONLY_V2_1, PROCESS_ONLY_V2_2, PROCESS_ONLY_V2_SOFT_PLUS}
        and _to_bool(config.get("agent_call_judge_process_initial_weak_enabled", True), True)
    )
    initial_reasoning_weak_raw = parameter(
        "process_initial_reasoning_weak_raw",
        0.00025 if soft_plus_enabled else 0.0015,
    )
    initial_summarize_weak_raw = parameter("process_initial_summarize_weak_raw", 0.001)
    initial_conclude_weak_raw = parameter("process_initial_conclude_weak_raw", 0.0)
    initial_confidence_threshold = parameter("process_initial_confidence_threshold", 0.95)
    initial_step_scope = int(parameter("process_initial_step_scope", 0))
    conclude_fallback_enabled = _to_bool(
        config.get("agent_call_judge_process_conclude_fallback_enabled", True),
        True,
    )
    conclude_once_per_path = _to_bool(
        config.get("agent_call_judge_process_conclude_once_per_path", True),
        True,
    )
    conclude_requires_no_prior_positive = _to_bool(
        config.get("agent_call_judge_process_conclude_requires_no_prior_positive", True),
        True,
    )
    conclude_max_full_step_idx = int(
        parameter("process_conclude_max_full_step_idx", 1 if soft_plus_enabled else 2)
    )
    conclude_step3_multiplier = parameter(
        "process_conclude_step3_multiplier",
        0.0 if soft_plus_enabled else 0.5,
    )
    conclude_disable_after_step_idx = int(parameter("process_conclude_disable_after_step_idx", 4))

    answer_actions = _agent_call_judge_list_config(
        config,
        "agent_call_judge_process_answer_actions",
        {"python", "summarize"},
    )
    planning_like_actions = _agent_call_judge_list_config(
        config,
        "agent_call_judge_process_planning_like_actions",
        {
            "planning",
            "planner",
            "plan",
            "reflect",
            "modify",
            "question",
            "critique",
        },
    )

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "no_contribution": "no_progress",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
        "no_issue": "none",
    }.get(issue_type, issue_type)
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {
        "good": "progress",
        "useful": "progress",
        "productive": "progress",
        "bad": "harmful",
        "moderate": "progress",
    }.get(contribution, contribution)
    error_risk = _label(result.get("error_risk"), default="none")
    error_risk = {"low": "minor", "none_or_low": "none", "": "none"}.get(
        error_risk,
        error_risk,
    )
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )
    necessity = _outcome_tri_bool(
        _first_result_value(result, ("necessity", "necessary"))
    )
    confidence = _to_float(result.get("confidence"), -1.0)
    numeric_step = int(_to_float(step_idx, -1.0))
    delta = _to_float(state_quality_delta, 0.0)

    terminal_stop_action = action in {
        "terminate",
        "terminator",
        "forced_terminate",
        "submit",
    }
    path_end_state = (
        _tri_bool(is_final_step) is True
        or _tri_bool(actual_path_ended) is True
        or _tri_bool(max_turn_final) is True
    )
    is_terminal_or_path_end = terminal_stop_action or path_end_state
    current_answer_evidence = (
        _agent_call_judge_has_answer_evidence(result, process_card)
        or _agent_call_judge_current_answer_text_evidence(result)
    )
    text_answer_evidence = _agent_call_judge_current_answer_text_evidence(result)
    is_answer_producing = bool(current_answer_evidence and action in answer_actions)
    is_planning_like = action in planning_like_actions
    no_issue = issue_type in {"none", ""}
    core_verified_ok = (
        verdict in {"good", "neutral"}
        and (contribution in {"strong", "necessary", "progress"} or necessity is True)
        and evidence_grounded is True
        and no_issue
        and error_risk == "none"
        and action in {"reasoning", "conclude", "summarize"}
    )

    if numeric_step < 0 or numeric_step < step_decay_start:
        step_multiplier = 1.0
    elif numeric_step == step_decay_start:
        step_multiplier = step4_multiplier
    else:
        step_multiplier = 0.0

    state_allows_only_reasoning_weak = False
    if delta >= 0.02:
        state_delta_multiplier = 1.0
    elif delta >= 0.0:
        state_delta_multiplier = 0.8
    elif delta >= -0.02:
        state_delta_multiplier = 0.6
    elif delta >= -0.05:
        state_delta_multiplier = 0.4
        state_allows_only_reasoning_weak = True
    else:
        state_delta_multiplier = 0.0

    strong_raw_by_action = {
        "reasoning": reasoning_strong_raw,
        "conclude": conclude_strong_raw,
        "summarize": summarize_strong_raw,
    }
    weak_raw_by_action = {
        "reasoning": reasoning_weak_raw,
        "conclude": conclude_weak_raw,
        "summarize": summarize_weak_raw,
    }
    initial_weak_raw_by_action = {
        "reasoning": initial_reasoning_weak_raw,
        "summarize": initial_summarize_weak_raw,
        "conclude": initial_conclude_weak_raw,
    }

    strong_verified = bool(
        core_verified_ok
        and confidence >= strong_confidence_threshold
        and delta >= strong_delta_margin
        and step_multiplier > 0
        and not state_allows_only_reasoning_weak
    )
    conclude_fallback_candidate = bool(
        conclude_fallback_mapping_enabled
        and conclude_fallback_enabled
        and action == "conclude"
        and strong_verified
    )
    conclude_step_multiplier = 1.0
    conclude_fallback_block_reason = ""
    if conclude_fallback_mapping_enabled and action == "conclude":
        if conclude_weak_raw <= 0:
            conclude_fallback_block_reason = "conclude_weak_disabled"
        if conclude_fallback_candidate:
            if numeric_step >= conclude_disable_after_step_idx:
                conclude_step_multiplier = 0.0
                conclude_fallback_candidate = False
                conclude_fallback_block_reason = "conclude_step_too_late"
            elif numeric_step == 3:
                conclude_step_multiplier = conclude_step3_multiplier
                if conclude_step_multiplier <= 0:
                    conclude_fallback_candidate = False
                    conclude_fallback_block_reason = "conclude_step_too_late"
            elif numeric_step > conclude_max_full_step_idx:
                conclude_step_multiplier = 0.0
                conclude_fallback_candidate = False
                conclude_fallback_block_reason = "conclude_step_too_late"
    weak_verified = bool(
        core_verified_ok
        and confidence >= weak_confidence_threshold
        and delta >= weak_delta_margin
        and step_multiplier > 0
        and (
            not state_allows_only_reasoning_weak
            or action == "reasoning"
        )
    )
    high_quality_answer = bool(
        is_answer_producing
        and verdict in {"good", "neutral"}
        and contribution in {"strong", "necessary", "progress"}
        and evidence_grounded is True
        and no_issue
        and error_risk in {"none", "minor", ""}
        and confidence >= strong_confidence_threshold
        and step_multiplier > 0
        and state_delta_multiplier > 0
    )
    harmful_issue = issue_type in {
        "unsupported_claim",
        "contradiction",
        "unsafe_finalization",
        "format_or_constraint_error",
    }
    is_harmful_high_conf = bool(
        confidence >= weak_confidence_threshold
        and (
            verdict == "bad"
            or contribution == "harmful"
            or error_risk == "major"
            or harmful_issue
            or evidence_grounded is False
        )
    )
    initial_step_ok = numeric_step >= 0 and numeric_step <= initial_step_scope
    initial_weak_candidate = bool(
        initial_weak_enabled
        and initial_step_ok
        and not is_terminal_or_path_end
        and not is_planning_like
        and action in initial_weak_raw_by_action
        and initial_weak_raw_by_action[action] > 0
        and verdict in {"good", "neutral"}
        and contribution in {"strong", "progress", "necessary"}
        and evidence_grounded is True
        and no_issue
        and error_risk == "none"
        and confidence >= initial_confidence_threshold
        and step_multiplier > 0
    )
    initial_weak_applied = False
    initial_weak_block_reason = ""
    initial_raw_used = (
        initial_weak_raw_by_action.get(action, 0.0)
        if action in initial_weak_raw_by_action
        else 0.0
    )

    reward = 0.0
    raw_reward_before_multiplier = 0.0
    selected_verified_level = "none"
    selected_verified_action = "fallback"
    reasons = []
    planning_like_suppressed = False
    if is_terminal_or_path_end and not terminal_reward_enabled:
        reasons.append("process_only_terminal_reward_disabled")
    elif is_planning_like:
        planning_like_suppressed = True
        reasons.append("process_only_planning_like_suppressed")
    elif high_quality_answer:
        raw_reward_before_multiplier = answer_positive_raw
        selected_verified_action = "fallback"
        reasons.append("process_only_answer_producing_high")
    elif strong_verified and not (conclude_fallback_mapping_enabled and action == "conclude"):
        raw_reward_before_multiplier = strong_raw_by_action[action]
        selected_verified_level = "strong"
        selected_verified_action = action
        reasons.append(f"process_only_verified_{action}_strong")
    elif conclude_fallback_candidate:
        raw_reward_before_multiplier = strong_raw_by_action[action]
        selected_verified_level = "strong"
        selected_verified_action = action
        reasons.append("process_only_verified_conclude_fallback")
    elif weak_verified and not (conclude_fallback_mapping_enabled and action == "conclude"):
        raw_reward_before_multiplier = weak_raw_by_action[action]
        selected_verified_level = "weak"
        selected_verified_action = action
        reasons.append(f"process_only_verified_{action}_weak")
    elif conclude_fallback_mapping_enabled and action == "conclude" and weak_verified:
        reasons.append("process_only_default_neutral")
        if not conclude_fallback_block_reason:
            conclude_fallback_block_reason = "conclude_weak_disabled"
    elif initial_weak_candidate:
        raw_reward_before_multiplier = initial_weak_raw_by_action[action]
        reward = raw_reward_before_multiplier * step_multiplier
        selected_verified_level = "initial_weak"
        selected_verified_action = action
        initial_weak_applied = reward > 0
        if not initial_weak_applied:
            initial_weak_block_reason = "step_multiplier_zero"
        reasons.append(f"process_only_initial_{action}_weak")
    elif repair_positive_raw > 0 and False:
        reward = repair_positive_raw
        reasons.append("process_only_repair_progress")
    elif is_harmful_high_conf:
        reward = harmful_negative_raw
        reasons.append("process_only_harmful_high_conf")
    else:
        reasons.append("process_only_default_neutral")
        if initial_weak_enabled:
            if not initial_step_ok:
                initial_weak_block_reason = "outside_initial_step_scope"
            elif is_terminal_or_path_end:
                initial_weak_block_reason = "terminal_or_path_end"
            elif is_planning_like:
                initial_weak_block_reason = "planning_like"
            elif action not in initial_weak_raw_by_action:
                initial_weak_block_reason = "action_not_initial_content"
            elif initial_weak_raw_by_action[action] <= 0:
                initial_weak_block_reason = "initial_raw_zero"
            elif confidence < initial_confidence_threshold:
                initial_weak_block_reason = "confidence_below_threshold"
            elif not core_verified_ok:
                initial_weak_block_reason = "judge_conditions_not_met"

    if raw_reward_before_multiplier > 0 and not initial_weak_applied:
        reward = (
            raw_reward_before_multiplier
            * state_delta_multiplier
            * step_multiplier
            * conclude_step_multiplier
        )
        if reward <= 0:
            reasons.append("process_only_soft_multiplier_zero")

    raw_reward_before_budget = reward
    raw_reward_after_budget = reward
    local_clip_min = min(harmful_negative_raw, 0.0)
    local_clip_max = max(
        answer_positive_raw,
        reasoning_strong_raw,
        reasoning_weak_raw,
        conclude_strong_raw,
        conclude_weak_raw,
        summarize_strong_raw,
        summarize_weak_raw,
        initial_reasoning_weak_raw,
        initial_summarize_weak_raw,
        initial_conclude_weak_raw,
        0.02,
    )
    reward_clipped = _clip(reward, local_clip_min, local_clip_max)
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.05), 0.05)
    effective_config = {
        "terminal_judge_reward_enabled": terminal_reward_enabled,
        "process_answer_producing_positive_raw": answer_positive_raw,
        "process_verified_reasoning_strong_raw": reasoning_strong_raw,
        "process_verified_reasoning_weak_raw": reasoning_weak_raw,
        "process_verified_conclude_strong_raw": conclude_strong_raw,
        "process_verified_conclude_weak_raw": conclude_weak_raw,
        "process_verified_summarize_strong_raw": summarize_strong_raw,
        "process_verified_summarize_weak_raw": summarize_weak_raw,
        "process_strong_confidence_threshold": strong_confidence_threshold,
        "process_weak_confidence_threshold": weak_confidence_threshold,
        "process_state_delta_strong_margin": strong_delta_margin,
        "process_state_delta_weak_margin": weak_delta_margin,
        "process_step_decay_start": step_decay_start,
        "process_step4_multiplier": step4_multiplier,
        "process_positive_path_budget_raw": path_budget_raw,
        "process_initial_weak_enabled": initial_weak_enabled,
        "process_initial_reasoning_weak_raw": initial_reasoning_weak_raw,
        "process_initial_summarize_weak_raw": initial_summarize_weak_raw,
        "process_initial_conclude_weak_raw": initial_conclude_weak_raw,
        "process_initial_confidence_threshold": initial_confidence_threshold,
        "process_initial_step_scope": initial_step_scope,
        "process_conclude_fallback_enabled": conclude_fallback_enabled,
        "process_conclude_once_per_path": conclude_once_per_path,
        "process_conclude_requires_no_prior_positive": conclude_requires_no_prior_positive,
        "process_conclude_max_full_step_idx": conclude_max_full_step_idx,
        "process_conclude_step3_multiplier": conclude_step3_multiplier,
        "process_conclude_disable_after_step_idx": conclude_disable_after_step_idx,
        "process_repair_positive_raw": repair_positive_raw,
        "process_harmful_negative_raw": harmful_negative_raw,
        "process_answer_actions": sorted(answer_actions),
        "process_planning_like_actions": sorted(planning_like_actions),
    }
    process_context = {
        "mapping_version": mapping_version,
        "reward_reason": ",".join(reasons),
        "action": action,
        "is_terminal_or_path_end": is_terminal_or_path_end,
        "terminal_or_path_end": is_terminal_or_path_end,
        "path_end_state": path_end_state,
        "terminal_stop_action": terminal_stop_action,
        "is_answer_producing": is_answer_producing,
        "is_planning_like": is_planning_like,
        "planning_like_suppressed": planning_like_suppressed,
        "is_verified_progress": selected_verified_level != "none",
        "selected_verified_level": selected_verified_level,
        "selected_verified_action": selected_verified_action,
        "is_repair_progress": False,
        "is_harmful_high_conf": is_harmful_high_conf,
        "has_current_answer_evidence": current_answer_evidence,
        "text_answer_evidence": text_answer_evidence,
        "judge_confidence": confidence,
        "confidence": confidence,
        "judge_issue_type": issue_type,
        "judge_error_risk": error_risk,
        "judge_outcome_contribution": contribution,
        "judge_verdict": verdict,
        "judge_grounded": evidence_grounded,
        "state_quality_delta": delta,
        "state_delta_multiplier": state_delta_multiplier,
        "step_multiplier": step_multiplier,
        "state_allows_only_reasoning_weak": state_allows_only_reasoning_weak,
        "initial_weak_candidate": initial_weak_candidate,
        "initial_weak_applied": initial_weak_applied,
        "initial_weak_block_reason": initial_weak_block_reason,
        "initial_raw_used": initial_raw_used,
        "initial_reasoning_raw_used": initial_reasoning_weak_raw,
        "initial_summarize_raw_used": initial_summarize_weak_raw,
        "conclude_fallback_candidate": conclude_fallback_candidate,
        "conclude_fallback_applied": False,
        "conclude_fallback_block_reason": conclude_fallback_block_reason,
        "conclude_step_multiplier": conclude_step_multiplier,
        "conclude_positive_count_in_path": 0,
        "prior_positive_before_conclude": False,
        "process_conclude_max_full_step_idx": conclude_max_full_step_idx,
        "process_conclude_step3_multiplier": conclude_step3_multiplier,
        "process_verified_conclude_strong_raw": conclude_strong_raw,
        "raw_reward_before_multiplier": raw_reward_before_multiplier,
        "raw_reward_before_budget": raw_reward_before_budget,
        "raw_reward_after_budget": raw_reward_after_budget,
        "path_positive_raw_before_cap": raw_reward_before_budget,
        "path_positive_raw_after_cap": raw_reward_after_budget,
        "positive_budget_used": 0.0,
        "positive_budget_clipped_count": 0,
        "path_positive_budget_used": 0.0,
        "path_positive_budget_remaining": path_budget_raw,
        "process_positive_path_budget_raw": path_budget_raw,
    }
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": mapping_version,
        "reward_source": "primary",
        "reward_weight": reward_weight,
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "effective_clip_min": local_clip_min,
        "effective_clip_max": local_clip_max,
        "process_only_effective_config": effective_config,
        "process_only_context": process_context,
    }


def apply_process_positive_path_budget(
    reward_info,
    budget_used_raw=0.0,
    config=None,
    initial_weak_used=False,
    conclude_positive_count_in_path=0,
):
    result = dict(reward_info) if isinstance(reward_info, dict) else {}
    context = dict(result.get("process_only_context") or {})
    effective_config = result.get("process_only_effective_config") or {}
    config = config if isinstance(config, dict) else {}
    budget = _to_float(
        config.get(
            "agent_call_judge_process_positive_path_budget_raw",
            effective_config.get("process_positive_path_budget_raw", 0.012),
        ),
        0.012,
    )
    used_before = max(0.0, _to_float(budget_used_raw, 0.0))
    raw_before = _to_float(
        context.get("raw_reward_before_budget", result.get("reward_raw", 0.0)),
        0.0,
    )
    initial_weak_applied = _to_bool(context.get("initial_weak_applied"), False)
    conclude_candidate = _to_bool(context.get("conclude_fallback_candidate"), False)
    conclude_once_per_path = _to_bool(
        config.get(
            "agent_call_judge_process_conclude_once_per_path",
            effective_config.get("process_conclude_once_per_path", True),
        ),
        True,
    )
    conclude_requires_no_prior_positive = _to_bool(
        config.get(
            "agent_call_judge_process_conclude_requires_no_prior_positive",
            effective_config.get("process_conclude_requires_no_prior_positive", True),
        ),
        True,
    )
    conclude_count_before = max(0, int(_to_float(conclude_positive_count_in_path, 0.0)))
    context["prior_positive_before_conclude"] = bool(conclude_candidate and used_before > 0)
    remaining_before = max(0.0, budget - used_before)
    clipped_count = 0

    def block_conclude(reason):
        context["conclude_fallback_candidate"] = bool(context.get("conclude_fallback_candidate"))
        context["conclude_fallback_applied"] = False
        context["conclude_fallback_block_reason"] = reason
        context["selected_verified_level"] = "none"
        context["is_verified_progress"] = False
        reasons = list(result.get("reward_reasons") or [])
        if reason not in reasons:
            reasons.append(reason)
        result["reward_reasons"] = reasons
        result["reward_reason"] = ",".join(reasons)
        return 0.0

    if conclude_candidate and conclude_once_per_path and conclude_count_before > 0:
        raw_after = block_conclude("conclude_positive_already_used")
    elif conclude_candidate and conclude_requires_no_prior_positive and used_before > 0:
        raw_after = block_conclude("conclude_blocked_by_prior_positive")
    elif initial_weak_applied and initial_weak_used:
        raw_after = 0.0
        context["initial_weak_applied"] = False
        context["initial_weak_block_reason"] = "path_initial_weak_already_used"
        context["selected_verified_level"] = "none"
        reasons = list(result.get("reward_reasons") or [])
        if "process_only_initial_weak_path_once_cap" not in reasons:
            reasons.append("process_only_initial_weak_path_once_cap")
        result["reward_reasons"] = reasons
        result["reward_reason"] = ",".join(reasons)
    elif raw_before > 0:
        raw_after = min(raw_before, remaining_before)
        if raw_after + 1e-12 < raw_before:
            clipped_count = 1
    else:
        raw_after = raw_before
    used_after = min(budget, used_before + max(raw_after, 0.0))
    remaining_after = max(0.0, budget - used_after)
    if clipped_count:
        reasons = list(result.get("reward_reasons") or [])
        if "process_only_positive_path_budget_cap" not in reasons:
            reasons.append("process_only_positive_path_budget_cap")
        result["reward_reasons"] = reasons
        result["reward_reason"] = ",".join(reasons)
        if context.get("initial_weak_applied") and raw_after <= 0:
            context["initial_weak_applied"] = False
            context["initial_weak_block_reason"] = "path_positive_budget_exhausted"
        if conclude_candidate and raw_after <= 0:
            context["conclude_fallback_applied"] = False
            context["conclude_fallback_block_reason"] = "path_positive_budget_exhausted"
    conclude_applied = bool(conclude_candidate and raw_after > 0)
    if conclude_applied:
        context["conclude_fallback_applied"] = True
        context["conclude_fallback_block_reason"] = ""
    context.update(
        {
            "raw_reward_before_budget": raw_before,
            "raw_reward_after_budget": raw_after,
            "path_positive_raw_before_cap": used_before + max(raw_before, 0.0),
            "path_positive_raw_after_cap": used_after,
            "positive_budget_used": used_after,
            "positive_budget_clipped_count": clipped_count,
            "path_positive_budget_used": used_after,
            "path_positive_budget_remaining": remaining_after,
            "process_positive_path_budget_raw": budget,
            "conclude_positive_count_in_path": conclude_count_before
            + (1 if conclude_applied else 0),
        }
    )
    result["process_only_context"] = context
    result["reward_raw"] = raw_after
    clip_min = _to_float(result.get("effective_clip_min", result.get("local_clip_min", 0.0)), 0.0)
    clip_max = _to_float(result.get("effective_clip_max", result.get("local_clip_max", 0.02)), 0.02)
    result["reward_clipped"] = _clip(raw_after, clip_min, clip_max)
    reward_weight = _to_float(result.get("reward_weight"), 0.05)
    result["reward_scaled"] = result["reward_clipped"] * reward_weight
    context["reward_reason"] = result.get("reward_reason")
    return result


def map_outcome_dense_v1_general_stop_quality_aware(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    path_length=None,
    previous_action=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    process_card_ready_to_terminate=None,
    total_step_reward_before_judge=None,
    config: dict | None = None,
) -> dict:
    del total_step_reward_before_judge
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    reasons = []
    action = _label(executed_action_name)

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "no_contribution": "no_progress",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue_type, issue_type)
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {"good": "moderate", "bad": "harmful"}.get(
        contribution, contribution
    )
    error_risk = _label(result.get("error_risk"), default="")
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )
    confidence = _to_float(result.get("confidence"), -1.0)
    readiness = _label(
        _first_result_value(
            result,
            ("finalization_readiness", "termination_readiness", "termination_safe"),
            "not_applicable",
        ),
        default="not_applicable",
    )
    readiness = {
        "true": "ready",
        "yes": "ready",
        "1": "ready",
        "false": "not_ready",
        "no": "not_ready",
        "0": "not_ready",
    }.get(readiness, readiness)

    def parameter(name, default):
        return _to_float(
            config.get(f"agent_call_judge_stop_quality_aware_{name}", default),
            default,
        )

    def unit_scale(name, default):
        return max(0.0, min(1.0, parameter(name, default)))

    local_clip_min = parameter("local_clip_min", -0.070)
    local_clip_max = parameter("local_clip_max", 0.020)
    if local_clip_min > local_clip_max:
        local_clip_min, local_clip_max = local_clip_max, local_clip_min

    effective_stop_quality_config = {
        "confidence_threshold": parameter("confidence_threshold", 0.65),
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "early_low_quality_conclude_penalty_raw": parameter(
            "early_low_quality_conclude_penalty_raw",
            -0.025,
        ),
        "mid_low_quality_conclude_penalty_raw": parameter(
            "mid_low_quality_conclude_penalty_raw",
            -0.010,
        ),
        "late_low_quality_conclude_penalty_raw": parameter(
            "late_low_quality_conclude_penalty_raw",
            -0.004,
        ),
        "uncertain_conclude_raw": parameter("uncertain_conclude_raw", -0.001),
        "early_bad_terminate_penalty_raw": parameter(
            "early_bad_terminate_penalty_raw",
            -0.050,
        ),
        "mid_bad_terminate_penalty_raw": parameter(
            "mid_bad_terminate_penalty_raw",
            -0.015,
        ),
        "valid_late_terminate_raw": parameter("valid_late_terminate_raw", 0.0),
        "uncertain_late_terminate_raw": parameter(
            "uncertain_late_terminate_raw",
            -0.004,
        ),
        "no_prior_answer_terminate_penalty_raw": parameter(
            "no_prior_answer_terminate_penalty_raw",
            parameter("uncertain_late_terminate_raw", -0.004),
        ),
        "high_quality_conclude_bonus_raw": parameter(
            "high_quality_conclude_bonus_raw",
            0.003,
        ),
        "high_quality_nonterminal_bonus_raw": parameter(
            "high_quality_nonterminal_bonus_raw",
            0.003,
        ),
        "nonterminal_confidence_threshold": parameter(
            "nonterminal_confidence_threshold",
            0.75,
        ),
        "nonterminal_pos_scale": unit_scale("nonterminal_pos_scale", 0.2),
        "modify_planning_pos_scale": unit_scale("modify_planning_pos_scale", 0.0),
        "nonterminal_medium_pos_raw": parameter("nonterminal_medium_pos_raw", 0.0),
        "nonterminal_bad_neg_raw": parameter("nonterminal_bad_neg_raw", 0.0),
        "nonterminal_max_bonus_step_idx": int(
            _to_float(config.get("agent_call_judge_stop_quality_aware_nonterminal_max_bonus_step_idx", 3), 3)
        ),
    }

    numeric_step = int(_to_float(step_idx, -1.0))
    numeric_length = int(_to_float(path_length, 0.0))
    if numeric_length <= 0 and numeric_step >= 0:
        numeric_length = numeric_step + 1
        reasons.append("stop_quality_path_length_inferred_from_step_idx")

    current_answer = _agent_call_judge_has_answer_evidence(result, process_card)
    prior_answer = _outcome_tri_bool(any_prior_answer_evidence) is True
    current_process_ready = (
        _outcome_tri_bool(process_card_ready_to_terminate) is True
        or get_process_card_ready_to_terminate(process_card)
    )
    prior_conclude_ready = _outcome_tri_bool(prior_ready_conclude) is True
    prior_process_ready = _outcome_tri_bool(prior_ready_to_terminate) is True
    has_any_answer_evidence = current_answer or prior_answer

    bad_terminal_issues = {
        "unsupported_claim",
        "contradiction",
        "unsafe_finalization",
        "premature_finalization",
        "format_or_constraint_error",
    }
    high_quality_conclude = (
        action == "conclude"
        and readiness == "ready"
        and evidence_grounded is True
        and error_risk != "major"
        and contribution in {"moderate", "strong"}
        and issue_type not in bad_terminal_issues
        and (
            has_any_answer_evidence
            or prior_answer
            or confidence >= parameter("confidence_threshold", 0.65)
        )
    )
    low_quality_conclude = (
        action == "conclude"
        and (
            readiness in {"not_ready", "not_applicable"}
            or issue_type in bad_terminal_issues
            or error_risk == "major"
            or contribution in {"none", "harmful"}
            or evidence_grounded is False
        )
    )
    bad_terminate = (
        action == "terminate"
        and (
            not has_any_answer_evidence
            or issue_type
            in {
                "unsafe_finalization",
                "premature_finalization",
                "unsupported_claim",
                "contradiction",
            }
            or error_risk == "major"
            or contribution in {"none", "harmful"}
        )
    )
    valid_late_terminate = (
        action == "terminate"
        and numeric_length >= 3
        and prior_answer
        and (prior_conclude_ready or prior_process_ready or prior_answer)
        and not bad_terminate
    )

    reward = 0.0
    if action == "conclude":
        if high_quality_conclude:
            reward = parameter("high_quality_conclude_bonus_raw", 0.003)
            reasons.append("stop_quality_high_quality_conclude")
        elif low_quality_conclude:
            if numeric_step == 0 or numeric_length <= 1:
                reward = parameter("early_low_quality_conclude_penalty_raw", -0.025)
                reasons.append("stop_quality_early_low_quality_conclude")
            elif numeric_length == 2:
                reward = parameter("mid_low_quality_conclude_penalty_raw", -0.010)
                reasons.append("stop_quality_mid_low_quality_conclude")
            else:
                reward = parameter("late_low_quality_conclude_penalty_raw", -0.004)
                reasons.append("stop_quality_late_low_quality_conclude")
        else:
            reward = parameter("uncertain_conclude_raw", -0.001)
            reasons.append("stop_quality_uncertain_conclude")
    elif action == "terminate":
        early_terminate = numeric_step == 0 or numeric_length <= 1
        mid_terminate = numeric_length == 2
        if bad_terminate and not prior_answer:
            reward = parameter(
                "no_prior_answer_terminate_penalty_raw",
                parameter("uncertain_late_terminate_raw", -0.004),
            )
            reasons.append("stop_quality_no_prior_answer_terminate")
            if early_terminate:
                reasons.append("stop_quality_early_bad_terminate")
            elif mid_terminate:
                reasons.append("stop_quality_mid_bad_terminate")
        elif early_terminate and bad_terminate:
            reward = parameter("early_bad_terminate_penalty_raw", -0.050)
            reasons.append("stop_quality_early_bad_terminate")
        elif mid_terminate and bad_terminate:
            reward = parameter("mid_bad_terminate_penalty_raw", -0.015)
            reasons.append("stop_quality_mid_bad_terminate")
        elif bad_terminate:
            reward = parameter("uncertain_late_terminate_raw", -0.004)
            if not prior_answer:
                reasons.append("stop_quality_no_prior_answer_terminate")
            else:
                reasons.append("stop_quality_late_bad_or_unsupported_terminate")
        elif valid_late_terminate:
            reward = parameter("valid_late_terminate_raw", 0.0)
            reasons.append("stop_quality_valid_late_terminate")
        elif not prior_answer:
            reward = parameter("uncertain_late_terminate_raw", -0.004)
            reasons.append("stop_quality_no_prior_answer_terminate")
        else:
            reward = parameter("uncertain_late_terminate_raw", -0.002)
            reasons.append("stop_quality_uncertain_terminate")
        if current_process_ready:
            reasons.append("stop_quality_current_terminate_ready_ignored")
    else:
        confidence_threshold = parameter("nonterminal_confidence_threshold", 0.75)
        nonterminal_max_bonus_step_idx = int(
            _to_float(
                config.get(
                    "agent_call_judge_stop_quality_aware_nonterminal_max_bonus_step_idx",
                    3,
                ),
                3,
            )
        )
        high_confidence_process_step = (
            numeric_step >= 0
            and numeric_step <= nonterminal_max_bonus_step_idx
            and evidence_grounded is True
            and error_risk in {"", "none", "minor", "low"}
            and issue_type
            not in {
                "unsupported_claim",
                "contradiction",
                "no_progress",
                "premature_finalization",
                "unsafe_finalization",
                "format_or_constraint_error",
                "role_mismatch",
            }
            and confidence >= confidence_threshold
        )
        high_quality_nonterminal = (
            verdict == "good"
            and contribution in {"strong", "progress", "necessary"}
            and issue_type in {"no_issue", "none", ""}
            and high_confidence_process_step
        )
        medium_good = (
            verdict == "good"
            and contribution in {"moderate", "strong"}
            and evidence_grounded is True
            and error_risk != "major"
            and issue_type not in bad_terminal_issues
        )
        bad_process = (
            verdict == "bad"
            or contribution in {"none", "harmful"}
            or error_risk == "major"
            or issue_type
            in {"unsupported_claim", "contradiction", "no_progress", "role_mismatch"}
        )
        if high_quality_nonterminal:
            reward = parameter("high_quality_nonterminal_bonus_raw", 0.003) * unit_scale(
                "nonterminal_pos_scale", 0.2
            )
            reasons.append("stop_quality_nonterminal_high")
        elif medium_good:
            reward = parameter("nonterminal_medium_pos_raw", 0.0) * unit_scale(
                "nonterminal_pos_scale", 0.2
            )
            reasons.append("stop_quality_nonterminal_medium")
        elif bad_process:
            reward = parameter("nonterminal_bad_neg_raw", 0.0)
            reasons.append("stop_quality_nonterminal_bad")
        else:
            reasons.append("stop_quality_nonterminal_neutral")

        if action in {"modify", "planning"} and reward > 0:
            reward *= unit_scale("modify_planning_pos_scale", 0.0)
            reasons.append("stop_quality_modify_planning_pos_damped")

    reward = _clip(reward, local_clip_min, local_clip_max)
    reasons.append("stop_quality_aware_local_clip")
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.05), 0.05)
    return {
        "reward_raw": reward,
        "reward_clipped": reward,
        "reward_scaled": reward * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "outcome_dense_v1_general_stop_quality_aware",
        "reward_source": "primary",
        "reward_weight": reward_weight,
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "effective_clip_min": local_clip_min,
        "effective_clip_max": local_clip_max,
        "stop_quality_effective_config": effective_stop_quality_config,
        "stop_quality_prior_answer": prior_answer,
        "stop_quality_prior_ready_conclude": prior_conclude_ready,
        "stop_quality_prior_process_ready": prior_process_ready,
        "stop_quality_current_process_ready": current_process_ready,
    }


def map_judge_calibrated_stop_process_v1(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    is_final_step=None,
    path_length=None,
    previous_action=None,
    actual_path_ended=None,
    max_turn_final=None,
    path_end_reason=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    process_card_ready_to_terminate=None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    reasons = []
    action = _label(executed_action_name)

    def parameter(name, default):
        return _to_float(
            config.get(f"agent_call_judge_stop_process_{name}", default),
            default,
        )

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(
        _first_result_value(result, ("issue_type", "issue"), "none"),
        default="none",
    )
    issue_type = {
        "ungrounded": "unsupported_claim",
        "no_contribution": "no_progress",
        "premature_termination": "premature_finalization",
        "unsafe_termination": "unsafe_finalization",
        "format_error": "format_or_constraint_error",
    }.get(issue_type, issue_type)
    contribution = _label(
        _first_result_value(
            result,
            ("outcome_contribution", "new_contribution", "contribution"),
            "",
        )
    )
    contribution = {
        "good": "moderate",
        "bad": "harmful",
        "useful": "progress",
        "productive": "progress",
    }.get(contribution, contribution)
    error_risk = _label(result.get("error_risk"), default="")
    error_risk = {"low": "minor", "none_or_low": "none"}.get(error_risk, error_risk)
    evidence_grounded = _outcome_tri_bool(
        _first_result_value(result, ("evidence_grounded", "grounded"))
    )
    necessity = _outcome_tri_bool(
        _first_result_value(result, ("necessity", "necessary"))
    )
    confidence = _to_float(result.get("confidence"), -1.0)
    readiness = _label(
        _first_result_value(
            result,
            ("finalization_readiness", "termination_readiness", "termination_safe"),
            "not_applicable",
        ),
        default="not_applicable",
    )
    readiness = {
        "true": "ready",
        "yes": "ready",
        "1": "ready",
        "false": "not_ready",
        "no": "not_ready",
        "0": "not_ready",
        "none": "not_applicable",
        "null": "not_applicable",
        "n/a": "not_applicable",
    }.get(readiness, readiness)

    local_clip_min = parameter("local_clip_min", -0.160)
    local_clip_max = parameter("local_clip_max", 0.020)
    if local_clip_min > local_clip_max:
        local_clip_min, local_clip_max = local_clip_max, local_clip_min
    min_confidence = parameter("min_confidence_for_positive", 0.70)
    nonterminal_max_bonus_step_idx = int(
        parameter("nonterminal_max_bonus_step_idx", 3)
    )

    numeric_step = int(_to_float(step_idx, -1.0))
    numeric_length = int(_to_float(path_length, 0.0))
    if numeric_length <= 0 and numeric_step >= 0:
        numeric_length = numeric_step + 1
        reasons.append("stop_process_path_length_inferred_from_step_idx")

    final_step = _tri_bool(is_final_step) is True
    actual_path_end = (
        final_step
        or _tri_bool(actual_path_ended) is True
        or _tri_bool(max_turn_final) is True
    )
    terminal_stop_action = action in {
        "terminate",
        "terminator",
        "forced_terminate",
        "submit",
    }
    is_answer_producing_terminal = action in {"conclude", "final"}
    path_end_state = actual_path_end or terminal_stop_action
    path_end_reason_label = _label(path_end_reason)
    max_turn_final_state = (
        _tri_bool(max_turn_final) is True
        or (
            actual_path_end
            and not terminal_stop_action
            and not is_answer_producing_terminal
            and path_end_reason_label in {"max_turn", "budget_exhausted"}
        )
    )
    post_conclude_terminate = action == "terminate" and _label(previous_action) == "conclude"
    current_answer = _agent_call_judge_has_answer_evidence(result, process_card)
    text_answer_evidence = (
        is_answer_producing_terminal
        and _agent_call_judge_has_final_answer_text(result)
    )
    current_answer = current_answer or text_answer_evidence
    prior_answer = _outcome_tri_bool(any_prior_answer_evidence) is True
    has_answer_evidence = current_answer or prior_answer
    current_process_ready = (
        _outcome_tri_bool(process_card_ready_to_terminate) is True
        or get_process_card_ready_to_terminate(process_card)
    )
    prior_conclude_ready = _outcome_tri_bool(prior_ready_conclude) is True
    prior_process_ready = _outcome_tri_bool(prior_ready_to_terminate) is True

    bad_stop_issue = issue_type in {
        "unsupported_claim",
        "contradiction",
        "unsafe_finalization",
        "premature_finalization",
        "format_or_constraint_error",
    }
    unsupported_stop = (
        evidence_grounded is False
        or issue_type in {"unsupported_claim", "contradiction"}
    )
    premature_stop = (
        issue_type == "premature_finalization"
        or readiness == "not_ready"
    )
    unsafe_stop = issue_type == "unsafe_finalization" or error_risk == "major"
    supported_condition = (
        evidence_grounded is True
        and issue_type in {"", "none", "no_issue"}
        and error_risk in {"", "none", "minor"}
    )
    ready_condition = (
        readiness == "ready"
        or (prior_conclude_ready and not terminal_stop_action)
        or (prior_process_ready and action == "terminate")
    )
    confidence_condition = confidence >= min_confidence
    progress_condition = (
        verdict == "good"
        and (
            contribution in {"strong", "progress", "necessary"}
            or necessity is True
        )
        and supported_condition
        and confidence_condition
    )
    valid_stop = (
        path_end_state
        and has_answer_evidence
        and supported_condition
        and ready_condition
        and confidence_condition
        and contribution in {"moderate", "strong", "progress", "necessary", ""}
    )
    valid_supported_conclude = (
        path_end_state
        and is_answer_producing_terminal
        and actual_path_end
        and has_answer_evidence
        and verdict in {"good", "neutral"}
        and contribution in {"strong", "progress", "necessary"}
        and issue_type in {"", "none", "no_issue"}
        and error_risk in {"", "none", "minor"}
        and confidence_condition
    )

    stop_process_context = {
        "path_end_state": path_end_state,
        "actual_path_end": actual_path_end,
        "path_end_reason": path_end_reason,
        "max_turn_final": max_turn_final_state,
        "terminal_stop_action": terminal_stop_action,
        "answer_producing_terminal": is_answer_producing_terminal,
        "post_conclude_terminate": post_conclude_terminate,
        "has_answer_evidence": has_answer_evidence,
        "current_answer_evidence": current_answer,
        "text_answer_evidence": text_answer_evidence,
        "prior_answer_evidence": prior_answer,
        "supported_condition": supported_condition,
        "ready_condition": ready_condition,
        "valid_supported_conclude": valid_supported_conclude,
        "confidence_condition": confidence_condition,
        "low_risk_condition": error_risk in {"", "none", "minor"},
        "current_process_ready_ignored_for_terminal": bool(
            current_process_ready and terminal_stop_action
        ),
        "issue_type": issue_type,
        "contribution": contribution,
        "readiness": readiness,
        "error_risk": error_risk,
        "confidence": confidence,
    }

    if path_end_state:
        if post_conclude_terminate and not has_answer_evidence:
            reward = parameter("stop_post_conclude_terminate_raw", -0.002)
            reasons.append("stop_process_post_conclude_terminate_weak")
        elif not has_answer_evidence:
            reward = parameter("stop_bad_no_answer_raw", -0.120)
            reasons.append("stop_process_bad_stop_no_answer")
        elif unsafe_stop:
            reward = parameter("stop_bad_unsafe_raw", -0.140)
            reasons.append("stop_process_bad_stop_unsafe")
        elif unsupported_stop:
            reward = parameter("stop_bad_unsupported_raw", -0.100)
            reasons.append("stop_process_bad_stop_unsupported")
        elif premature_stop:
            reward = parameter("stop_bad_premature_raw", -0.080)
            reasons.append("stop_process_bad_stop_premature")
        elif bad_stop_issue or contribution in {"none", "harmful"}:
            reward = parameter("stop_bad_unsupported_raw", -0.100)
            reasons.append("stop_process_bad_stop_quality")
        elif valid_stop:
            reward = parameter("stop_valid_positive_raw", 0.018)
            reasons.append("stop_process_valid_supported_stop")
        elif valid_supported_conclude:
            reward = parameter(
                "stop_conclude_valid_positive_raw",
                parameter("stop_valid_positive_raw", 0.018),
            )
            reasons.append("stop_process_valid_supported_conclude")
        else:
            reward = parameter("stop_uncertain_raw", -0.010)
            reasons.append("stop_process_uncertain_stop")
        if max_turn_final_state:
            reasons.append("stop_process_max_turn_nonterminal_final")
        if current_process_ready and terminal_stop_action:
            reasons.append("stop_process_current_terminal_ready_ignored")
    else:
        if (
            numeric_step >= 0
            and numeric_step <= nonterminal_max_bonus_step_idx
            and progress_condition
            and not is_answer_producing_terminal
            and action not in {"planning", "modify", "reflect", "summarize"}
        ):
            reward = parameter("process_high_conf_positive_raw", 0.001)
            reasons.append("stop_process_high_conf_productive_nonterminal")
        elif (
            numeric_step >= 0
            and numeric_step <= nonterminal_max_bonus_step_idx
            and is_answer_producing_terminal
            and has_answer_evidence
            and progress_condition
        ):
            reward = parameter("process_high_conf_positive_raw", 0.001)
            reasons.append("stop_process_answer_producing_process_high")
        elif (
            numeric_step >= 0
            and numeric_step <= nonterminal_max_bonus_step_idx
            and progress_condition
            and action in {"planning", "modify", "reflect", "summarize"}
        ):
            reward = parameter("process_default_raw", 0.0)
            reasons.append("stop_process_planning_like_positive_suppressed")
        elif (
            verdict == "bad"
            or contribution == "harmful"
            or error_risk == "major"
            or issue_type in {"unsupported_claim", "contradiction"}
        ):
            reward = parameter("process_harmful_negative_raw", -0.002)
            reasons.append("stop_process_harmful_nonterminal")
        else:
            reward = parameter("process_default_raw", 0.0)
            reasons.append("stop_process_default_nonterminal")

    reward_clipped = _clip(reward, local_clip_min, local_clip_max)
    reasons.append(
        "stop_process_local_clip_applied"
        if reward_clipped != reward
        else "stop_process_local_clip"
    )
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.05), 0.05)
    effective_config = {
        "stop_valid_positive_raw": parameter("stop_valid_positive_raw", 0.018),
        "stop_bad_no_answer_raw": parameter("stop_bad_no_answer_raw", -0.120),
        "stop_bad_unsupported_raw": parameter("stop_bad_unsupported_raw", -0.100),
        "stop_bad_premature_raw": parameter("stop_bad_premature_raw", -0.080),
        "stop_bad_unsafe_raw": parameter("stop_bad_unsafe_raw", -0.140),
        "stop_uncertain_raw": parameter("stop_uncertain_raw", -0.010),
        "process_high_conf_positive_raw": parameter(
            "process_high_conf_positive_raw",
            0.001,
        ),
        "stop_post_conclude_terminate_raw": parameter(
            "stop_post_conclude_terminate_raw",
            -0.002,
        ),
        "stop_conclude_valid_positive_raw": parameter(
            "stop_conclude_valid_positive_raw",
            parameter("stop_valid_positive_raw", 0.018),
        ),
        "process_harmful_negative_raw": parameter(
            "process_harmful_negative_raw",
            -0.002,
        ),
        "process_default_raw": parameter("process_default_raw", 0.0),
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "min_confidence_for_positive": min_confidence,
        "nonterminal_max_bonus_step_idx": nonterminal_max_bonus_step_idx,
    }
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons),
        "reward_reasons": reasons,
        "reward_mapping_version": "judge_calibrated_stop_process_v1",
        "reward_source": "primary",
        "reward_weight": reward_weight,
        "local_clip_min": local_clip_min,
        "local_clip_max": local_clip_max,
        "effective_clip_min": local_clip_min,
        "effective_clip_max": local_clip_max,
        "stop_quality_effective_config": effective_config,
        "stop_process_context": stop_process_context,
        "stop_quality_prior_answer": prior_answer,
        "stop_quality_prior_ready_conclude": prior_conclude_ready,
        "stop_quality_prior_process_ready": prior_process_ready,
        "stop_quality_current_process_ready": current_process_ready,
    }


def map_issue_sparse_v2(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    reward = 0.0

    verdict = _label(result.get("verdict"), default="neutral")
    issue_type = _label(result.get("issue_type"), default="none")
    necessary = _tri_bool(result.get("necessary"))
    role_aligned = _tri_bool(result.get("role_aligned"))
    evidence_grounded = _tri_bool(result.get("evidence_grounded"))
    new_contribution = _label(result.get("new_contribution"), default="")
    termination_safe = _tri_bool(result.get("termination_safe"))
    is_terminal_action = is_terminal_action_name(executed_action_name)
    process_card_ready = get_process_card_ready_to_terminate(process_card)
    has_answer = bool(result.get("candidate_answer")) or bool(result.get("final_answer"))

    if issue_type == "unsafe_termination":
        reward -= 0.080
    elif issue_type == "ungrounded":
        reward -= 0.080
    elif issue_type == "premature_termination":
        if not has_answer:
            reward -= 0.020
        elif is_terminal_action and not process_card_ready:
            reward -= 0.015
        elif is_terminal_action:
            reward -= 0.002
        else:
            reward -= 0.003
    elif issue_type in {"no_contribution", "unnecessary_call"}:
        reward -= 0.035
    elif issue_type == "role_mismatch":
        reward -= 0.010
    elif issue_type == "weak_contribution":
        reward -= 0.003
    elif issue_type == "format_error":
        reward -= 0.020
    elif issue_type == "unclear":
        reward -= 0.003

    if necessary is False:
        reward -= 0.010
    if role_aligned is False:
        reward -= 0.010
    if evidence_grounded is False:
        reward -= 0.020
    if new_contribution == "none" and issue_type != "premature_termination":
        reward -= 0.015

    bool_ok = (
        necessary is not False
        and role_aligned is not False
        and evidence_grounded is not False
    )
    clean_good = (
        issue_type == "none"
        and verdict == "good"
        and new_contribution == "good"
        and bool_ok
    )
    if clean_good:
        if is_terminal_action:
            if termination_safe is True:
                reward += 0.025
                if has_answer:
                    reward += 0.010
            elif has_answer:
                reward += 0.020
            else:
                reward += 0.006
        else:
            reward += 0.008
    elif issue_type == "none" and verdict == "neutral" and new_contribution == "weak":
        reward += 0.001

    clip_min = float(config.get("agent_call_judge_reward_clip_min", -0.08))
    clip_max = float(config.get("agent_call_judge_reward_clip_max", 0.03))
    reward_clipped = max(clip_min, min(clip_max, reward))
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": "issue_sparse_v2",
        "reward_mapping_version": "issue_sparse_v2",
        "reward_source": "primary",
        "reward_weight": reward_weight,
    }


def map_issue_sparse_v3_calibrated(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    issue_type = _label(result.get("issue_type"), default="none")
    verdict = _label(result.get("verdict"), default="neutral")
    contribution = _label(result.get("new_contribution"), default="")
    termination_safe = _tri_bool(result.get("termination_safe"))
    action = _label(executed_action_name)
    is_terminal = is_terminal_action_name(action)
    process_card_ready = get_process_card_ready_to_terminate(process_card)
    reward = 0.0
    reasons = []

    if (
        is_terminal
        and verdict == "good"
        and issue_type == "none"
        and termination_safe is True
    ):
        reward += 0.028
        reasons.append("safe_terminal_good")
        if process_card_ready:
            reward += 0.006
            reasons.append("process_card_ready_terminal")
    elif not is_terminal and verdict == "good" and issue_type == "none":
        if contribution == "good":
            reward += 0.006
            reasons.append("clean_nonterminal_good")
        elif contribution == "weak":
            reward += 0.002
            reasons.append("clean_nonterminal_weak")

    if issue_type == "premature_termination":
        if action == "terminate":
            reward -= 0.026
            reasons.append("premature_terminate")
        elif is_terminal:
            reward -= 0.015
            reasons.append("premature_terminal")
        else:
            reward -= 0.004
            reasons.append("premature_nonterminal")

    if issue_type == "unsafe_termination":
        reward -= 0.045
        reasons.append("unsafe_termination")

    if issue_type == "ungrounded":
        if action == "conclude":
            reward -= 0.018
            reasons.append("ungrounded_conclude_light")
        else:
            reward -= 0.032
            reasons.append("ungrounded")

    if issue_type in {"no_contribution", "unnecessary_call"}:
        reward -= 0.022
        reasons.append(issue_type)

    if issue_type == "role_mismatch":
        reward -= 0.014
        reasons.append("role_mismatch")

    if contribution == "none" and issue_type not in {
        "premature_termination",
        "no_contribution",
        "unnecessary_call",
    }:
        reward -= 0.018
        reasons.append("new_contribution_none")

    if issue_type == "weak_contribution":
        reasons.append("weak_contribution_no_penalty")

    if verdict == "bad":
        if issue_type in {"none", "unclear"}:
            reward -= 0.018
            reasons.append("bad_verdict_clean_issue")
        else:
            reward -= 0.006
            reasons.append("bad_verdict_extra")

    if is_terminal and termination_safe is False:
        reward -= 0.020
        reasons.append("terminal_not_safe")

    clip_min = max(
        _to_float(config.get("agent_call_judge_reward_clip_min", -0.055), -0.055),
        -0.055,
    )
    clip_max = min(
        _to_float(config.get("agent_call_judge_reward_clip_max", 0.040), 0.040),
        0.040,
    )
    reward_clipped = _clip(reward, clip_min, clip_max)
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons) if reasons else "neutral",
        "reward_mapping_version": "issue_sparse_v3_calibrated",
        "reward_source": "primary",
        "reward_weight": reward_weight,
    }


def map_issue_sparse_v3_1_antihack(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    is_final_step=None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    issue_type = _label(result.get("issue_type"), default="none")
    verdict = _label(result.get("verdict"), default="neutral")
    contribution = _label(result.get("new_contribution"), default="")
    termination_safe = _tri_bool(result.get("termination_safe"))
    action = _label(executed_action_name)
    final_step = _tri_bool(is_final_step) is True
    is_stop_action = action == "terminate" or final_step
    is_conclude_action = action == "conclude"
    process_card_ready = get_process_card_ready_to_terminate(process_card)
    positive_reward = 0.0
    negative_reward = 0.0
    reasons = []

    if (
        is_stop_action
        and verdict == "good"
        and issue_type == "none"
        and termination_safe is True
    ):
        positive_reward += 0.028
        reasons.append("safe_stop_good")
        if process_card_ready:
            positive_reward += 0.004
            reasons.append("process_card_ready_stop")
    elif (
        is_conclude_action
        and not is_stop_action
        and verdict == "good"
        and issue_type == "none"
        and termination_safe is True
    ):
        positive_reward += 0.006
        reasons.append("conclude_good_light")
        if process_card_ready:
            positive_reward += 0.002
            reasons.append("conclude_ready_tiny_bonus")
    elif (
        not is_stop_action
        and not is_conclude_action
        and verdict == "good"
        and issue_type == "none"
    ):
        if contribution == "good":
            positive_reward += 0.005
            reasons.append("clean_nonterminal_good")
        elif contribution == "weak":
            positive_reward += 0.001
            reasons.append("clean_nonterminal_weak")

    if issue_type == "premature_termination":
        if action == "terminate":
            negative_reward -= 0.026
            reasons.append("premature_terminate")
        elif is_conclude_action:
            negative_reward -= 0.010
            reasons.append("premature_conclude_light")
        elif is_stop_action:
            negative_reward -= 0.015
            reasons.append("premature_stop")
        else:
            negative_reward -= 0.004
            reasons.append("premature_nonterminal")

    if issue_type == "unsafe_termination":
        negative_reward -= 0.045 if (is_stop_action or is_conclude_action) else 0.030
        reasons.append("unsafe_termination")

    if issue_type == "ungrounded":
        if is_conclude_action:
            negative_reward -= 0.020
            reasons.append("ungrounded_conclude")
        elif is_stop_action:
            negative_reward -= 0.032
            reasons.append("ungrounded_stop")
        else:
            negative_reward -= 0.030
            reasons.append("ungrounded")

    if issue_type in {"no_contribution", "unnecessary_call"}:
        negative_reward -= 0.022
        reasons.append(issue_type)

    if issue_type == "role_mismatch":
        negative_reward -= 0.014
        reasons.append("role_mismatch")

    if contribution == "none" and issue_type not in {
        "premature_termination",
        "no_contribution",
        "unnecessary_call",
    }:
        negative_reward -= 0.018
        reasons.append("new_contribution_none")

    if issue_type == "weak_contribution":
        reasons.append("weak_contribution_no_penalty")

    if verdict == "bad":
        if issue_type in {"none", "unclear"}:
            negative_reward -= 0.018
            reasons.append("bad_verdict_clean_issue")
        else:
            negative_reward -= 0.006
            reasons.append("bad_verdict_extra")

    if (is_stop_action or is_conclude_action) and termination_safe is False:
        negative_reward -= 0.020
        reasons.append("terminal_or_conclude_not_safe")

    if is_conclude_action and not is_stop_action:
        positive_cap = 0.008
        try:
            early_conclude = step_idx is not None and int(step_idx) <= 1
        except (TypeError, ValueError):
            early_conclude = False
        if early_conclude:
            positive_cap = 0.002
            reasons.append("early_conclude_positive_cap")
    elif is_stop_action:
        positive_cap = 0.034
    else:
        positive_cap = 0.006
    positive_reward = min(positive_reward, positive_cap)
    reward = positive_reward + negative_reward

    clip_min = max(
        _to_float(config.get("agent_call_judge_reward_clip_min", -0.055), -0.055),
        -0.055,
    )
    clip_max = min(
        _to_float(config.get("agent_call_judge_reward_clip_max", 0.040), 0.040),
        0.040,
    )
    reward_clipped = _clip(reward, clip_min, clip_max)
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons) if reasons else "neutral",
        "reward_mapping_version": "issue_sparse_v3_1_antihack",
        "reward_source": "primary",
        "reward_weight": reward_weight,
    }


def map_issue_sparse_v3_2_balanced_antihack(
    judge_result: dict,
    *,
    executed_action_name: str | None = None,
    process_card: dict | None = None,
    step_idx=None,
    is_final_step=None,
    config: dict | None = None,
) -> dict:
    result = judge_result if isinstance(judge_result, dict) else {}
    config = config if isinstance(config, dict) else {}
    issue_type = _label(result.get("issue_type"), default="none")
    verdict = _label(result.get("verdict"), default="neutral")
    contribution = _label(result.get("new_contribution"), default="")
    necessary = _tri_bool(result.get("necessary"))
    role_aligned = _tri_bool(result.get("role_aligned"))
    evidence_grounded = _tri_bool(result.get("evidence_grounded"))
    termination_safe = _tri_bool(result.get("termination_safe"))
    action = _label(executed_action_name)
    final_step = _tri_bool(is_final_step) is True
    is_stop_action = action == "terminate" or final_step
    is_conclude_action = action == "conclude"
    try:
        is_early_step = step_idx is not None and int(step_idx) <= 1
    except (TypeError, ValueError):
        is_early_step = False
    process_card_ready = get_process_card_ready_to_terminate(process_card)
    positive_reward = 0.0
    negative_reward = 0.0
    reasons = []

    if (
        is_stop_action
        and verdict == "good"
        and issue_type == "none"
        and termination_safe is True
    ):
        positive_reward += 0.032
        reasons.append("safe_stop_good")
        if process_card_ready:
            positive_reward += 0.006
            reasons.append("process_card_ready_stop")
    elif (
        is_conclude_action
        and not is_stop_action
        and verdict == "good"
        and issue_type == "none"
        and termination_safe is True
    ):
        positive_reward += 0.010
        reasons.append("conclude_good_balanced")
        if process_card_ready:
            positive_reward += 0.004
            reasons.append("conclude_ready_bonus")
        if contribution == "good":
            positive_reward += 0.002
            reasons.append("conclude_good_contribution")
    elif (
        not is_stop_action
        and not is_conclude_action
        and verdict == "good"
        and issue_type == "none"
    ):
        if contribution == "good":
            positive_reward += 0.008
            reasons.append("clean_nonterminal_good")
        elif contribution == "weak":
            positive_reward += 0.002
            reasons.append("clean_nonterminal_weak")

    if (
        verdict == "good"
        and issue_type == "none"
        and necessary is True
        and role_aligned is True
        and evidence_grounded is True
    ):
        positive_reward += 0.002
        reasons.append("role_quality_tiny_bonus")

    if issue_type == "premature_termination":
        if action == "terminate":
            negative_reward -= 0.040
            reasons.append("premature_terminate")
        elif is_conclude_action:
            negative_reward -= 0.010
            reasons.append("premature_conclude_light")
        elif is_stop_action:
            negative_reward -= 0.016
            reasons.append("premature_stop")
        else:
            negative_reward -= 0.004
            reasons.append("premature_nonterminal")

    if issue_type == "unsafe_termination":
        negative_reward -= 0.045 if (is_stop_action or is_conclude_action) else 0.030
        reasons.append("unsafe_termination")

    if issue_type == "ungrounded":
        if is_conclude_action:
            negative_reward -= 0.010
            reasons.append("ungrounded_conclude")
        elif is_stop_action:
            negative_reward -= 0.032
            reasons.append("ungrounded_stop")
        else:
            negative_reward -= 0.024
            reasons.append("ungrounded")

    if issue_type in {"no_contribution", "unnecessary_call"}:
        negative_reward -= 0.022
        reasons.append(issue_type)

    if issue_type == "role_mismatch":
        negative_reward -= 0.014
        reasons.append("role_mismatch")

    if contribution == "none" and issue_type not in {
        "premature_termination",
        "no_contribution",
        "unnecessary_call",
    }:
        negative_reward -= 0.008
        reasons.append("new_contribution_none")

    if issue_type == "weak_contribution":
        reasons.append("weak_contribution_no_penalty")

    if verdict == "bad":
        if issue_type in {"none", "unclear"}:
            negative_reward -= 0.018
            reasons.append("bad_verdict_clean_issue")
        else:
            negative_reward -= 0.002
            reasons.append("bad_verdict_extra")

    if (is_stop_action or is_conclude_action) and termination_safe is False:
        negative_reward -= 0.006
        reasons.append("terminal_or_conclude_not_safe")

    if is_stop_action:
        positive_cap = 0.010 if is_early_step else 0.040
        if is_early_step:
            reasons.append("early_stop_positive_cap")
    elif is_conclude_action:
        positive_cap = 0.004 if is_early_step else 0.014
        if is_early_step:
            reasons.append("early_conclude_positive_cap")
    else:
        positive_cap = 0.008
    positive_reward = min(positive_reward, positive_cap)
    reward = positive_reward + negative_reward

    clip_min = max(
        _to_float(config.get("agent_call_judge_reward_clip_min", -0.055), -0.055),
        -0.055,
    )
    clip_max = min(
        _to_float(config.get("agent_call_judge_reward_clip_max", 0.040), 0.040),
        0.040,
    )
    reward_clipped = _clip(reward, clip_min, clip_max)
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.1), 0.1)
    return {
        "reward_raw": reward,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_clipped * reward_weight,
        "excluded_from_reward": False,
        "reward_reason": ",".join(reasons) if reasons else "neutral",
        "reward_mapping_version": "issue_sparse_v3_2_balanced_antihack",
        "reward_source": "primary",
        "reward_weight": reward_weight,
    }


def map_agent_call_judge_reward(
    judge_result,
    *,
    executed_action_name=None,
    process_card=None,
    step_idx=None,
    is_final_step=None,
    path_length=None,
    previous_action=None,
    actual_path_ended=None,
    max_turn_final=None,
    path_end_reason=None,
    any_prior_answer_evidence=None,
    prior_ready_conclude=None,
    prior_ready_to_terminate=None,
    process_card_ready_to_terminate=None,
    total_step_reward_before_judge=None,
    state_quality_delta=None,
    config=None,
):
    config = config if isinstance(config, dict) else {}
    result = normalize_agent_call_judge_result(
        judge_result if isinstance(judge_result, dict) else {},
        executed_action_name=executed_action_name,
        process_card=process_card,
    )
    mapping_version = str(
        config.get("agent_call_judge_reward_mapping_version", "conservative_v1")
    )
    if mapping_version not in {
        "conservative_v1",
        "balanced_dense_v1",
        "balanced_dense_v2_action_centered",
        "outcome_dense_v1_general",
        "outcome_dense_v1_general_gated",
        "outcome_dense_v1_general_gated_stop_aware",
        "outcome_dense_v1_general_state_stop_conservative",
        "outcome_dense_v1_general_stop_quality_aware",
        "judge_calibrated_stop_process_v1",
        "judge_checklist_process_only_v1",
        PROCESS_ONLY_V2_SOFT,
        PROCESS_ONLY_V2_1,
        PROCESS_ONLY_V2_2,
        PROCESS_ONLY_V2_SOFT_PLUS,
        PROCESS_ONLY_V2_SOFT_REPAIRED_V1,
        PROCESS_ONLY_V2_SOFT_REPAIRED_V1_STRICT_WEAK,
        HISTORICAL_SPARSE_CALIBRATED_V1,
        HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
        HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
        NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL,
        BASELINE_ANCHORED_PREANSWER_SUPPORT_V1,
        BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED,
        "process_checklist_v2",
        "issue_sparse_v2",
        "issue_sparse_v3_calibrated",
        "issue_sparse_v3_1_antihack",
        "issue_sparse_v3_2_balanced_antihack",
    }:
        raise ValueError(f"unsupported mapping version: {mapping_version}")

    source = _label(result.get("source"), default="primary")
    error_type = _label(result.get("error_type"), default="")
    effective_source = error_type if source == "error" and error_type else source
    fallback_used = _to_bool(result.get("fallback_used"), False)
    fallback_success = _to_bool(result.get("fallback_success"), False)
    reward_source = "primary"
    reward_weight = _to_float(config.get("agent_call_judge_reward_weight", 0.02))
    fallback_scale = _to_float(
        config.get("agent_call_judge_fallback_reward_scale", 1.0),
        1.0,
    )

    if fallback_used and fallback_success:
        reward_source = "fallback_success"

    if not _to_bool(config.get("agent_call_judge_reward_enabled", False), False):
        return _disabled_result(config, reward_source=reward_source)

    if mapping_version in REPAIRED_PROCESS_MAPPING_VERSIONS:
        if mapping_version == HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT:
            mapped = (
                map_judge_checklist_historical_sparse_calibrated_v3_weak_path_supplement(
                    result,
                    executed_action_name=executed_action_name,
                    process_card=process_card,
                    step_idx=step_idx,
                    state_quality_delta=state_quality_delta,
                    previous_action=previous_action,
                    any_prior_answer_evidence=any_prior_answer_evidence,
                    prior_ready_conclude=prior_ready_conclude,
                    prior_ready_to_terminate=prior_ready_to_terminate,
                    config=config,
                )
            )
            mapped["reward_source"] = reward_source
            return mapped
        if mapping_version == HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20:
            mapped = map_judge_checklist_historical_sparse_calibrated_v2_weak20(
                result,
                executed_action_name=executed_action_name,
                process_card=process_card,
                step_idx=step_idx,
                state_quality_delta=state_quality_delta,
                previous_action=previous_action,
                any_prior_answer_evidence=any_prior_answer_evidence,
                prior_ready_conclude=prior_ready_conclude,
                prior_ready_to_terminate=prior_ready_to_terminate,
                config=config,
            )
            mapped["reward_source"] = reward_source
            return mapped
        if mapping_version == HISTORICAL_SPARSE_CALIBRATED_V1:
            mapped = map_judge_checklist_historical_sparse_calibrated_v1(
                result,
                executed_action_name=executed_action_name,
                process_card=process_card,
                step_idx=step_idx,
                state_quality_delta=state_quality_delta,
                previous_action=previous_action,
                any_prior_answer_evidence=any_prior_answer_evidence,
                prior_ready_conclude=prior_ready_conclude,
                prior_ready_to_terminate=prior_ready_to_terminate,
                config=config,
            )
            mapped["reward_source"] = reward_source
            return mapped
        mapped = map_judge_checklist_process_only_v2_soft_repaired_v1(
            result,
            executed_action_name=executed_action_name,
            step_idx=step_idx,
            state_quality_delta=state_quality_delta,
            config=config,
            matched_control=(
                mapping_version == NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL
            ),
            strict_weak=(
                mapping_version == PROCESS_ONLY_V2_SOFT_REPAIRED_V1_STRICT_WEAK
            ),
        )
        mapped["reward_source"] = reward_source
        return mapped

    # This mapping is deliberately terminal here: source/fallback/clipping logic
    # must never turn its zero step reward into a GAE input.
    if mapping_version == BASELINE_ANCHORED_PREANSWER_SUPPORT_V1:
        mapped = map_judge_baseline_anchored_preanswer_support_v1(
            result,
            executed_action_name=executed_action_name,
            state_quality_delta=state_quality_delta,
            is_final_step=is_final_step,
            config=config,
        )
        mapped["reward_source"] = reward_source
        return mapped
    if mapping_version == BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED:
        mapped = map_judge_baseline_anchored_preanswer_support_v1_1_calibrated(
            result,
            executed_action_name=executed_action_name,
            state_quality_delta=state_quality_delta,
            is_final_step=is_final_step,
            config=config,
        )
        mapped["reward_source"] = reward_source
        return mapped

    excluded = False
    excluded_reason = None
    if effective_source in {"timeout", "timeout_deadline_exceeded"} and _to_bool(
        config.get("agent_call_judge_reward_exclude_timeout", True),
        True,
    ):
        excluded = True
        excluded_reason = f"excluded_source={effective_source}"
    elif effective_source == "api_error" and _to_bool(
        config.get("agent_call_judge_reward_exclude_api_error", True),
        True,
    ):
        excluded = True
        excluded_reason = "excluded_source=api_error"
    elif effective_source == "provider_wrong_content" and _to_bool(
        config.get("agent_call_judge_reward_exclude_provider_wrong_content", True),
        True,
    ):
        excluded = True
        excluded_reason = "excluded_source=provider_wrong_content"
    elif fallback_used and not fallback_success and _to_bool(
        config.get("agent_call_judge_reward_exclude_fallback_failed", True),
        True,
    ):
        excluded = True
        excluded_reason = "fallback_failed"

    if excluded:
        return {
            "reward_raw": 0.0,
            "reward_clipped": 0.0,
            "reward_scaled": 0.0,
            "excluded_from_reward": True,
            "reward_reason": excluded_reason,
            "reward_mapping_version": mapping_version,
            "reward_source": "excluded",
            "reward_weight": reward_weight,
        }

    if mapping_version == "balanced_dense_v1":
        mapped = map_balanced_dense_v1(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "outcome_dense_v1_general":
        mapped = map_outcome_dense_v1_general(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "outcome_dense_v1_general_gated":
        mapped = map_outcome_dense_v1_general_gated(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            total_step_reward_before_judge=total_step_reward_before_judge,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "outcome_dense_v1_general_gated_stop_aware":
        mapped = map_outcome_dense_v1_general_gated_stop_aware(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            total_step_reward_before_judge=total_step_reward_before_judge,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "outcome_dense_v1_general_state_stop_conservative":
        mapped = map_outcome_dense_v1_general_state_stop_conservative(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            path_length=path_length,
            previous_action=previous_action,
            actual_path_ended=actual_path_ended,
            max_turn_final=max_turn_final,
            path_end_reason=path_end_reason,
            any_prior_answer_evidence=any_prior_answer_evidence,
            prior_ready_conclude=prior_ready_conclude,
            prior_ready_to_terminate=prior_ready_to_terminate,
            process_card_ready_to_terminate=process_card_ready_to_terminate,
            total_step_reward_before_judge=total_step_reward_before_judge,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "outcome_dense_v1_general_stop_quality_aware":
        mapped = map_outcome_dense_v1_general_stop_quality_aware(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            path_length=path_length,
            previous_action=previous_action,
            any_prior_answer_evidence=any_prior_answer_evidence,
            prior_ready_conclude=prior_ready_conclude,
            prior_ready_to_terminate=prior_ready_to_terminate,
            process_card_ready_to_terminate=process_card_ready_to_terminate,
            total_step_reward_before_judge=total_step_reward_before_judge,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "judge_calibrated_stop_process_v1":
        mapped = map_judge_calibrated_stop_process_v1(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            is_final_step=is_final_step,
            path_length=path_length,
            previous_action=previous_action,
            actual_path_ended=actual_path_ended,
            max_turn_final=max_turn_final,
            path_end_reason=path_end_reason,
            any_prior_answer_evidence=any_prior_answer_evidence,
            prior_ready_conclude=prior_ready_conclude,
            prior_ready_to_terminate=prior_ready_to_terminate,
            process_card_ready_to_terminate=process_card_ready_to_terminate,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version in {"judge_checklist_process_only_v1", "process_checklist_v2"}:
        mapped = map_judge_checklist_process_only_v1(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            is_final_step=is_final_step,
            actual_path_ended=actual_path_ended,
            max_turn_final=max_turn_final,
            path_end_reason=path_end_reason,
            state_quality_delta=state_quality_delta,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version in {
        PROCESS_ONLY_V2_SOFT,
        PROCESS_ONLY_V2_1,
        PROCESS_ONLY_V2_2,
        PROCESS_ONLY_V2_SOFT_PLUS,
    }:
        mapped = map_judge_checklist_process_only_v2_soft(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            is_final_step=is_final_step,
            actual_path_ended=actual_path_ended,
            max_turn_final=max_turn_final,
            path_end_reason=path_end_reason,
            state_quality_delta=state_quality_delta,
            mapping_version=mapping_version,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "balanced_dense_v2_action_centered":
        mapped = map_balanced_dense_v2_action_centered(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "issue_sparse_v2":
        mapped = map_issue_sparse_v2(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "issue_sparse_v3_calibrated":
        mapped = map_issue_sparse_v3_calibrated(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "issue_sparse_v3_1_antihack":
        mapped = map_issue_sparse_v3_1_antihack(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            is_final_step=is_final_step,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    elif mapping_version == "issue_sparse_v3_2_balanced_antihack":
        mapped = map_issue_sparse_v3_2_balanced_antihack(
            result,
            config=config,
            executed_action_name=executed_action_name,
            process_card=process_card,
            step_idx=step_idx,
            is_final_step=is_final_step,
        )
        reward_raw = mapped["reward_raw"]
        reason = mapped["reward_reason"]
    else:
        issue_type = _label(result.get("issue_type"), default="none")
        verdict = _label(result.get("verdict"), default="neutral")
        reward_raw = 0.0
        reason = "neutral"
        if issue_type in ISSUE_REWARD:
            reward_raw = ISSUE_REWARD[issue_type]
            reason = f"issue_type={issue_type}"
        else:
            reason = f"unknown_issue_type={issue_type}"

        if issue_type == "none" and verdict == "bad":
            reward_raw = -0.02
            reason = "verdict=bad,issue_type=none"
        elif issue_type == "none" and verdict == "good":
            if _to_bool(config.get("agent_call_judge_reward_no_good_bonus", True), True):
                reward_raw = 0.0
                reason = "verdict=good,issue_type=none,good_bonus_disabled"
            else:
                reward_raw = _to_float(config.get("agent_call_judge_good_bonus", 0.0), 0.0)
                reason = "verdict=good,issue_type=none,good_bonus"
        elif issue_type == "none" and verdict == "neutral":
            reward_raw = 0.0
            reason = "verdict=neutral,issue_type=none"

    if reward_source == "fallback_success":
        reward_raw *= fallback_scale
        reason = f"{reason},fallback_reward_scale={fallback_scale:g}"

    if mapping_version in {
        "outcome_dense_v1_general",
        "outcome_dense_v1_general_gated",
        "outcome_dense_v1_general_gated_stop_aware",
        "outcome_dense_v1_general_state_stop_conservative",
        "outcome_dense_v1_general_stop_quality_aware",
        "judge_calibrated_stop_process_v1",
        "judge_checklist_process_only_v1",
        PROCESS_ONLY_V2_SOFT,
        PROCESS_ONLY_V2_1,
        PROCESS_ONLY_V2_2,
        PROCESS_ONLY_V2_SOFT_PLUS,
        "process_checklist_v2",
    }:
        stop_quality = mapping_version == "outcome_dense_v1_general_stop_quality_aware"
        stop_process = mapping_version == "judge_calibrated_stop_process_v1"
        process_only = mapping_version in PROCESS_ONLY_MAPPING_VERSIONS
        if stop_quality:
            clip_min = _to_float(
                config.get(
                    "agent_call_judge_stop_quality_aware_local_clip_min",
                    mapped.get("local_clip_min", -0.070),
                ),
                -0.070,
            )
            clip_max = _to_float(
                config.get(
                    "agent_call_judge_stop_quality_aware_local_clip_max",
                    mapped.get("local_clip_max", 0.020),
                ),
                0.020,
            )
            if clip_min > clip_max:
                clip_min, clip_max = clip_max, clip_min
        elif stop_process:
            clip_min = _to_float(
                config.get(
                    "agent_call_judge_stop_process_local_clip_min",
                    mapped.get("local_clip_min", -0.160),
                ),
                -0.160,
            )
            clip_max = _to_float(
                config.get(
                    "agent_call_judge_stop_process_local_clip_max",
                    mapped.get("local_clip_max", 0.020),
                ),
                0.020,
            )
            if clip_min > clip_max:
                clip_min, clip_max = clip_max, clip_min
        elif process_only:
            clip_min = _to_float(mapped.get("local_clip_min", -0.006), -0.006)
            clip_max = _to_float(mapped.get("local_clip_max", 0.040), 0.040)
            if clip_min > clip_max:
                clip_min, clip_max = clip_max, clip_min
        else:
            clip_min = max(
                _to_float(
                    config.get(
                        "agent_call_judge_reward_clip_min",
                        -0.050
                        if mapping_version.endswith(
                            ("stop_aware", "state_stop_conservative")
                        )
                        else -0.025,
                    ),
                    -0.050
                    if mapping_version.endswith(("stop_aware", "state_stop_conservative"))
                    else -0.025,
                ),
                -0.050
                if mapping_version.endswith(("stop_aware", "state_stop_conservative"))
                else -0.025,
            )
            clip_max = min(
                _to_float(config.get("agent_call_judge_reward_clip_max", 0.020), 0.020),
                0.020,
            )
    elif mapping_version == "balanced_dense_v2_action_centered":
        clip_min = max(
            _to_float(config.get("agent_call_judge_reward_clip_min", -0.030), -0.030),
            -0.030,
        )
        clip_max = min(
            _to_float(config.get("agent_call_judge_reward_clip_max", 0.025), 0.025),
            0.025,
        )
    elif mapping_version in {
        "issue_sparse_v3_calibrated",
        "issue_sparse_v3_1_antihack",
        "issue_sparse_v3_2_balanced_antihack",
    }:
        clip_min = max(
            _to_float(config.get("agent_call_judge_reward_clip_min", -0.055), -0.055),
            -0.055,
        )
        clip_max = min(
            _to_float(config.get("agent_call_judge_reward_clip_max", 0.040), 0.040),
            0.040,
        )
    else:
        default_clip_max = 0.03 if mapping_version == "issue_sparse_v2" else 0.02
        clip_min = config.get("agent_call_judge_reward_clip_min", -0.08)
        clip_max = config.get("agent_call_judge_reward_clip_max", default_clip_max)
    reward_clipped = _clip(
        reward_raw,
        clip_min,
        clip_max,
    )
    reward_scaled = reward_clipped * reward_weight
    output = {
        "reward_raw": reward_raw,
        "reward_clipped": reward_clipped,
        "reward_scaled": reward_scaled,
        "excluded_from_reward": False,
        "reward_reason": reason,
        "reward_mapping_version": mapping_version,
        "reward_source": reward_source,
        "reward_weight": reward_weight,
    }
    if mapping_version in {
        "outcome_dense_v1_general",
        "outcome_dense_v1_general_gated",
        "outcome_dense_v1_general_gated_stop_aware",
        "outcome_dense_v1_general_state_stop_conservative",
        "outcome_dense_v1_general_stop_quality_aware",
        "judge_calibrated_stop_process_v1",
        "judge_checklist_process_only_v1",
        PROCESS_ONLY_V2_SOFT,
        PROCESS_ONLY_V2_1,
        PROCESS_ONLY_V2_2,
        PROCESS_ONLY_V2_SOFT_PLUS,
        "process_checklist_v2",
    }:
        output.update(
            {
                "reward_reasons": mapped["reward_reasons"],
                "local_clip_min": mapped["local_clip_min"],
                "local_clip_max": mapped["local_clip_max"],
                "effective_clip_min": clip_min,
                "effective_clip_max": clip_max,
            }
        )
        if mapping_version in {
            "outcome_dense_v1_general_stop_quality_aware",
            "judge_calibrated_stop_process_v1",
            "judge_checklist_process_only_v1",
            PROCESS_ONLY_V2_SOFT,
            PROCESS_ONLY_V2_1,
            PROCESS_ONLY_V2_2,
            PROCESS_ONLY_V2_SOFT_PLUS,
            "process_checklist_v2",
        }:
            for key in (
                "stop_quality_effective_config",
                "stop_process_context",
                "process_only_effective_config",
                "process_only_context",
                "stop_quality_prior_answer",
                "stop_quality_prior_ready_conclude",
                "stop_quality_prior_process_ready",
                "stop_quality_current_process_ready",
            ):
                if key in mapped:
                    output[key] = mapped[key]
    return output
