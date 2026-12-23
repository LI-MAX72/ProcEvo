import atexit
import concurrent.futures
import copy
import datetime
import hashlib
import json
import json.decoder
import logging
import math
import os
import re
import threading
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from inference.policy.base_policy import LLMPolicy, LearningPolicy
from inference.policy.canonical_positive_monotonic import (
    GAIN_PRESERVING_MAPPING_VERSION as CANONICAL_POSITIVE_MONOTONIC_MAPPING_VERSION,
    POSITIVE_PATH_BUDGET as CANONICAL_POSITIVE_MONOTONIC_PATH_BUDGET,
    inject_monotonic_positive_step_reward,
    map_gain_preserving_positive_path,
)
from inference.policy.canonical_positive_monotonic_online import (
    CANDIDATE_NAME as CANONICAL_POSITIVE_MONOTONIC_CANDIDATE,
    CanonicalPositiveMonotonicOnline,
)
from inference.policy.verified_progress_credit import (
    CANDIDATE_NAME as VERIFIED_PROGRESS_CANDIDATE,
    MAPPING_VERSION as VERIFIED_PROGRESS_MAPPING_VERSION,
    apply_action_mask,
    build_tool_provenance,
    map_verified_progress_path,
    sample_requested_siblings,
)
from inference.policy.policy_runtime_state import (
    can_terminate,
    initial_policy_runtime_state,
    policy_runtime_readiness,
    update_policy_runtime_state,
)
from inference.policy.agent_call_judge_utils import (
    build_agent_call_judge_prompt,
    is_provider_wrong_content,
    parse_agent_call_judge_response,
    prepare_agent_call_judge_request_kwargs,
)
from inference.policy.agent_call_judge_reward import (
    HISTORICAL_SPARSE_CALIBRATED_V1,
    HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
    HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
    BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED,
    NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL,
    PROCESS_ONLY_BUDGETED_MAPPING_VERSIONS,
    PROCESS_ONLY_REPAIRED_V2_HISTORICAL_SCALE_CANDIDATE,
    PROCESS_ONLY_V2_SOFT_REPAIRED_V1,
    REPAIRED_PROCESS_MAPPING_VERSIONS,
    TERMINATION_ACTIONS,
    annotate_agent_call_judge_mixed_core_residual_for_paths,
    annotate_agent_call_judge_baseline_anchored_support_for_paths,
    annotate_agent_call_judge_preanswer_support_v1_1_for_paths,
    annotate_agent_call_judge_success_support_for_paths,
    annotate_agent_call_judge_success_onset_for_path,
    agent_call_judge_early_stop_prior_config,
    agent_call_judge_early_stop_prior_diagnostics,
    agent_call_judge_path_process_adv_config,
    agent_call_judge_path_process_score_for_step,
    agent_call_judge_resolve_path_process_task_key,
    apply_process_positive_path_budget,
    apply_repaired_process_path_budget,
    compute_agent_call_judge_path_process_advantages,
    get_process_card_ready_to_terminate,
    map_agent_call_judge_reward,
    normalize_agent_call_judge_result,
    repaired_process_reward_config,
    apply_agent_call_judge_baseline_anchored_support_residual,
    apply_agent_call_judge_preanswer_support_v1_1_residual,
)
from model import global_openai_client
from model.embedding import APIEmbeddingStateRepresentation, RewardModelTokenRepresentation
from utils.other_utils import Singleton


os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

global_config = yaml.safe_load(open("./config/global.yaml", "r"))
logger = logging.getLogger("train")


DEFAULT_TRAINING_CONFIG = {
    "best_bonus_alpha": 0.6,
    "best_bonus_margin": 0.02,
    "stagnation_free_steps": 3,
    "stagnation_penalty_coef": 0.005,
    "stagnation_penalty_power": 2.0,
    "stagnation_penalty_cap": 0.03,
    "relative_length_penalty_coef": 0.15,
    "path_return_weight": 0.7,
    "terminal_score_weight": 0.3,
    "process_gate_beta": 1.0,
    "process_advantage_alpha": 0.2,
    "terminal_recent_k": 2,
    "terminal_recent_bonus_alpha": 0.12,
    "terminal_recent_penalty_alpha": 0.20,
    "terminal_recent_process_clip": 0.05,
    "promise_quality_margin": 0.03,
    "promise_bonus_alpha": 0.06,
    "promise_bonus_cap": 0.04,
    "consistency_bonus_alpha": 0.05,
    "consistency_penalty_alpha": 0.06,
    "consistency_deadband": 0.01,
    "role_cooldown_updates": 1,
    "enable_agent_call_judge": True,
    "agent_call_judge_prompt_file": "prompts/agent_call_judge_v2_outcome_general.txt",
    "agent_call_judge_model": "deepseek-v3.2",
    "agent_call_judge_api_key": "",
    "agent_call_judge_base_url": "",
    "agent_call_judge_fallback_model": "gpt-4.1-mini",
    "agent_call_judge_fallback_api_key": "",
    "agent_call_judge_fallback_base_url": "",
    "agent_call_judge_enable_fallback": True,
    "agent_call_judge_temperature": 0.0,
    "agent_call_judge_max_tokens": 200,
    "agent_call_judge_budget_per_task": 4,
    "agent_call_judge_max_input_chars": 1600,
    "agent_call_judge_step_chars": 400,
    "agent_call_judge_apply_reward": False,
    "agent_call_judge_max_workers": 20,
    "agent_call_judge_collect_grace_sec": 2.0,
    "agent_call_judge_async_mode": "action",
    "agent_call_judge_max_retries": 0,
    "agent_call_judge_retry_on_length": True,
    "agent_call_judge_retry_on_empty": True,
    "agent_call_judge_retry_on_parse_error": True,
    "agent_call_judge_retry_on_abort": True,
    "agent_call_judge_retry_on_api_error": True,
    "agent_call_judge_retry_on_timeout": False,
    "agent_call_judge_retry_on_reasoning_leak": True,
    "agent_call_judge_retry_on_token_abnormal": True,
    "agent_call_judge_retry_max_tokens": 800,
    "agent_call_judge_timeout_sec": 10,
    "agent_call_judge_fallback_timeout_sec": 10,
    "agent_call_judge_dump_raw_debug": True,
    "agent_call_judge_raw_debug_path": "agent_call_judge_raw_debug.jsonl",
    "agent_call_judge_raw_debug_max_records_per_task": 20,
    "agent_call_judge_raw_debug_content_chars": 3000,
    "agent_call_judge_raw_debug_prompt_chars": 1200,
    "agent_call_judge_eval_record_enabled": False,
    "agent_call_judge_eval_record_path": "logs/agent_call_judge_eval.jsonl",
    "agent_call_judge_eval_record_max_records": 0,
    "agent_call_judge_eval_record_include_judge_result": True,
    "agent_call_judge_eval_record_include_prompt": False,
    "agent_call_judge_eval_record_include_raw_output": True,
    "agent_call_judge_eval_record_only_judged_steps": True,
    "agent_call_judge_selection_mode": "full",
    "agent_call_judge_execution_mode": "sync",
    "agent_call_judge_input_price_per_1k": 0.0008,
    "agent_call_judge_output_price_per_1k": 0.0016,
    "agent_call_judge_reward_enabled": False,
    "agent_call_judge_reward_apply_to_ppo": False,
    "agent_call_judge_reward_mapping_version": "conservative_v1",
    "agent_call_judge_reward_weight": 0.02,
    "agent_call_judge_reward_no_good_bonus": True,
    "agent_call_judge_good_bonus": 0.0,
    "agent_call_judge_fallback_reward_scale": 1.0,
    "agent_call_judge_reward_clip_min": -0.08,
    "agent_call_judge_reward_clip_max": 0.02,
    "agent_call_judge_terminal_judge_reward_enabled": False,
    "agent_call_judge_process_answer_producing_positive_raw": 0.01,
    "agent_call_judge_process_verified_progress_positive_raw": 0.003,
    "agent_call_judge_process_verified_reasoning_positive_raw": 0.004,
    "agent_call_judge_process_verified_conclude_positive_raw": 0.001,
    "agent_call_judge_process_verified_summarize_positive_raw": 0.003,
    "agent_call_judge_process_verified_reasoning_strong_raw": 0.004,
    "agent_call_judge_process_verified_reasoning_weak_raw": 0.002,
    "agent_call_judge_process_verified_conclude_strong_raw": 0.002,
    "agent_call_judge_process_verified_conclude_weak_raw": 0.001,
    "agent_call_judge_process_verified_summarize_strong_raw": 0.003,
    "agent_call_judge_process_verified_summarize_weak_raw": 0.0015,
    "agent_call_judge_process_repair_positive_raw": 0.0,
    "agent_call_judge_process_harmful_negative_raw": 0.0,
    "agent_call_judge_process_confidence_threshold": 0.95,
    "agent_call_judge_process_strong_confidence_threshold": 0.98,
    "agent_call_judge_process_weak_confidence_threshold": 0.97,
    "agent_call_judge_process_require_grounded": True,
    "agent_call_judge_process_require_no_major_risk": True,
    "agent_call_judge_process_require_state_non_decrease": True,
    "agent_call_judge_process_state_decrease_margin": 0.02,
    "agent_call_judge_process_max_positive_step_idx": 3,
    "agent_call_judge_process_state_delta_strong_margin": -0.02,
    "agent_call_judge_process_state_delta_weak_margin": -0.05,
    "agent_call_judge_process_step_decay_start": 4,
    "agent_call_judge_process_step4_multiplier": 0.5,
    "agent_call_judge_process_positive_path_budget_raw": 0.012,
    "agent_call_judge_repaired_strong_reasoning_reward": 0.004,
    "agent_call_judge_repaired_weak_reasoning_reward": 0.002,
    "agent_call_judge_repaired_strong_summarize_reward": 0.003,
    "agent_call_judge_repaired_weak_summarize_reward": 0.0015,
    "agent_call_judge_repaired_historical_weak_reasoning_reward": 0.002,
    "agent_call_judge_repaired_historical_weak_summarize_reward": 0.0015,
    "agent_call_judge_repaired_weak_reward_scale": 0.20,
    "agent_call_judge_repaired_moderate_negative_reward": -0.004,
    "agent_call_judge_repaired_severe_negative_reward": -0.006,
    "agent_call_judge_repaired_step_decay_rate": 0.06,
    "agent_call_judge_repaired_step_decay_floor": 0.70,
    "agent_call_judge_repaired_positive_path_budget": 0.012,
    "agent_call_judge_repaired_negative_path_budget": 0.012,
    "agent_call_judge_repaired_state_delta_missing_multiplier": 0.80,
    "agent_call_judge_repaired_min_strong_confidence": 0.90,
    "agent_call_judge_repaired_min_weak_confidence": 0.80,
    "agent_call_judge_repaired_strong_state_delta_threshold": -0.02,
    "agent_call_judge_repaired_weak_state_delta_threshold": -0.05,
    "agent_call_judge_repaired_historical_step_decay_start": 4,
    "agent_call_judge_repaired_historical_step4_multiplier": 0.50,
    "agent_call_judge_repaired_positive_scale": 1.0,
    "agent_call_judge_repaired_negative_scale": 1.0,
    "agent_call_judge_repaired_weak_ratio": 0.50,
    "agent_call_judge_process_answer_actions": [
        "python",
        "summarize",
    ],
    "agent_call_judge_process_planning_like_actions": [
        "planning",
        "planner",
        "plan",
        "reflect",
        "modify",
        "question",
        "critique",
    ],
    "agent_call_judge_gated_conflict_scale": 0.3,
    "agent_call_judge_gated_neutral_scale": 0.2,
    "agent_call_judge_gated_finalization_neg_scale": 0.6,
    "agent_call_judge_gated_low_confidence_scale": 1.0,
    "agent_call_judge_reward_exclude_timeout": True,
    "agent_call_judge_reward_exclude_api_error": True,
    "agent_call_judge_reward_exclude_provider_wrong_content": True,
    "agent_call_judge_reward_exclude_fallback_failed": True,
    "agent_call_judge_reward_probe_enabled": True,
    "agent_call_judge_reward_probe_path": "logs/agent_call_judge_reward_probe.jsonl",
    "agent_call_judge_path_process_adv_enabled": False,
    "agent_call_judge_path_process_adv_mode": "sibling_centered_zscore",
    "agent_call_judge_path_process_adv_weight": 0.05,
    "agent_call_judge_path_process_adv_score_norm": 0.01,
    "agent_call_judge_path_process_adv_clip": 1.0,
    "agent_call_judge_path_process_adv_apply_negative": True,
    "agent_call_judge_path_process_adv_min_sibling_paths": 2,
    "agent_call_judge_path_process_adv_eps": 1e-6,
    "agent_call_judge_path_process_adv_distribute_over_steps": True,
    "agent_call_judge_path_process_adv_initial_reasoning_multiplier": 0.0,
    "agent_call_judge_path_process_adv_initial_summarize_multiplier": 1.0,
    "agent_call_judge_path_process_adv_weak_reasoning_multiplier": 1.0,
    "agent_call_judge_path_process_adv_weak_summarize_multiplier": 1.0,
    "agent_call_judge_path_process_adv_reasoning_strong_multiplier": 1.0,
    "agent_call_judge_path_process_adv_summarize_strong_multiplier": 1.0,
    "agent_call_judge_path_process_adv_answer_high_multiplier": 1.0,
    "agent_call_judge_path_process_adv_conclude_fallback_multiplier": 1.0,
    "agent_call_judge_path_process_adv_outcome_gate_enabled": False,
    "agent_call_judge_path_process_adv_require_positive_final_reward": False,
    "agent_call_judge_early_stop_prior_enabled": False,
    "agent_call_judge_early_stop_prior_candidate_name": "",
    "agent_call_judge_early_stop_prior_penalty": -0.03,
    "agent_call_judge_early_stop_prior_apply_step_idx": 0,
    "agent_call_judge_early_stop_prior_max_step_idx": 0,
    "agent_call_judge_early_stop_prior_only_len1_path": True,
    "agent_call_judge_early_stop_prior_max_path_len": 1,
    "agent_call_judge_early_stop_prior_require_no_answer_evidence": True,
    "agent_call_judge_early_stop_prior_require_no_process_evidence": True,
    "agent_call_judge_early_stop_prior_apply_to_advantage": True,
    "agent_call_judge_early_stop_prior_apply_after_advantage_norm": True,
    "agent_call_judge_early_stop_prior_apply_to_action": "terminate",
    "agent_call_judge_early_stop_prior_hard_mask": False,
    "agent_call_judge_success_onset_bonus_enabled": False,
    "agent_call_judge_success_onset_candidate_name": "",
    "agent_call_judge_success_onset_require_final_correct": True,
    "agent_call_judge_success_onset_bonus": 0.015,
    "agent_call_judge_success_onset_apply_after_advantage_norm": True,
    "agent_call_judge_success_onset_once_per_path": True,
    "agent_call_judge_success_onset_max_step_idx": 4,
    "agent_call_judge_success_onset_apply_negative": False,
    "agent_call_judge_success_onset_reasoning_multiplier": 1.0,
    "agent_call_judge_success_onset_summarize_multiplier": 1.0,
    "agent_call_judge_success_onset_python_multiplier": 1.0,
    "agent_call_judge_success_onset_conclude_multiplier": 0.5,
    "agent_call_judge_success_onset_step0_conclude_rebalance_enabled": False,
    "agent_call_judge_success_onset_step0_conclude_multiplier": 0.5,
    "agent_call_judge_success_onset_exclude_terminal": True,
    "agent_call_judge_success_onset_exclude_planning_like": True,
    "agent_call_judge_success_support_enabled": False,
    "agent_call_judge_success_support_candidate_name": "",
    "agent_call_judge_success_support_require_final_correct": True,
    "agent_call_judge_success_support_direct_conclude_bonus": 0.0,
    "agent_call_judge_success_support_backtrack_enabled": True,
    "agent_call_judge_success_support_max_backtrack_steps": 2,
    "agent_call_judge_success_support_allowed_actions": ["reasoning", "summarize", "python", "run_python"],
    "agent_call_judge_success_support_allowed_reasons": ["process_only_answer_producing_high", "process_only_verified_reasoning_strong", "process_only_verified_summarize_strong"],
    "agent_call_judge_success_support_strict_checklist_enabled": False,
    "agent_call_judge_success_support_strict_checklist_confidence_threshold": 0.95,
    "agent_call_judge_success_support_core_onset_fallback_enabled": False,
    "agent_call_judge_success_support_mixed_conclude_fallback_enabled": False,
    "agent_call_judge_success_support_step0_conclude_multiplier": 0.10,
    "agent_call_judge_success_support_non_step0_conclude_multiplier": 0.25,
    "agent_call_judge_success_support_require_mixed_outcomes": False,
    "agent_call_judge_success_support_task_balanced": True,
    "agent_call_judge_success_support_mixed_task_budget": 0.0,
    "agent_call_judge_success_support_all_correct_task_budget": 0.0,
    "agent_call_judge_success_support_global_task_budget": 0.0,
    "agent_call_judge_success_support_apply_negative": False,
    "agent_call_judge_success_support_once_per_path": True,
    "agent_call_judge_mixed_core_residual_enabled": False,
    "agent_call_judge_mixed_core_residual_candidate_name": "",
    "agent_call_judge_mixed_core_residual_task_budget": 0.010,
    "agent_call_judge_mixed_core_residual_all_correct_task_budget": 0.0,
    "agent_call_judge_mixed_core_residual_step_cap": 0.005,
    "agent_call_judge_mixed_core_residual_relocate_from_conclude": False,
    "agent_call_judge_mixed_core_residual_max_backtrack_steps": 0,
    "agent_call_judge_mixed_core_residual_minimum_advantage": 0.0,
    "agent_call_judge_mixed_core_residual_exclude_weak_initial_reasons": False,
    "agent_call_judge_preanswer_support_enabled": False,
    "agent_call_judge_preanswer_support_candidate_name": "baseline_anchored_preanswer_v1",
    "agent_call_judge_preanswer_support_mixed_task_only": True,
    "agent_call_judge_preanswer_support_task_budget": 0.006,
    "agent_call_judge_preanswer_support_step_cap": 0.006,
    "agent_call_judge_preanswer_support_relative_cap": 0.02,
    "agent_call_judge_preanswer_support_relative_reference_floor": 0.25,
    "agent_call_judge_preanswer_support_negative_adv_max_fraction": 0.20,
    "agent_call_judge_preanswer_support_no_sign_flip": True,
    "agent_call_judge_preanswer_support_min_confidence": 0.90,
    "agent_call_judge_preanswer_support_min_state_delta": -0.10,
    "agent_call_judge_preanswer_support_min_reliability_score": 0.50,
    "agent_call_judge_preanswer_support_reliability_epsilon": 1e-12,
    "agent_call_judge_preanswer_support_max_selected_steps_per_task": 1,
    "main_model_input_price_per_1k": 0.0016,
    "main_model_output_price_per_1k": 0.0064,
    "process_card_instruction_chars_est": 900,
}


def resolve_agent_call_judge_online_candidate(training_config):
    """Resolve one named preset without any silent candidate fallback."""
    requested = str(
        training_config.get("agent_call_judge_online_candidate_name", "") or ""
    ).strip()
    if not requested:
        training_config["agent_call_judge_requested_candidate_name"] = ""
        training_config["agent_call_judge_resolved_candidate_name"] = ""
        return "", ""

    candidates = training_config.get("agent_call_judge_online_candidates", {})
    candidate = candidates.get(requested) if isinstance(candidates, dict) else None
    if not isinstance(candidate, dict):
        raise ValueError(
            "unknown training.agent_call_judge_online_candidate_name="
            f"{requested!r}"
        )
    resolved = str(candidate.get("candidate_name", requested) or "").strip()
    if requested != resolved:
        raise RuntimeError(
            "Agent-call Judge candidate resolution mismatch: "
            f"requested={requested!r}, resolved={resolved!r}"
        )

    training_config.update(
        {key: value for key, value in candidate.items() if key != "candidate_name"}
    )
    training_config["agent_call_judge_online_candidate_name"] = requested
    training_config["agent_call_judge_requested_candidate_name"] = requested
    training_config["agent_call_judge_resolved_candidate_name"] = resolved
    return requested, resolved


def expected_online_candidate_contract(mapping_version):
    """Return the candidate and mapping expected by the online smoke gates."""
    contracts = {
        VERIFIED_PROGRESS_MAPPING_VERSION: (
            VERIFIED_PROGRESS_CANDIDATE,
            VERIFIED_PROGRESS_MAPPING_VERSION,
        ),
        CANONICAL_POSITIVE_MONOTONIC_MAPPING_VERSION: (
            CANONICAL_POSITIVE_MONOTONIC_CANDIDATE,
            CANONICAL_POSITIVE_MONOTONIC_MAPPING_VERSION,
        ),
    }
    return contracts.get(str(mapping_version or ""), ("", ""))


def online_candidate_contract_is_valid(requested, resolved, mapping_version):
    """Validate candidate resolution against the active reward mapping."""
    expected_candidate, expected_mapping = expected_online_candidate_contract(
        mapping_version
    )
    return bool(expected_candidate) and (
        str(requested or "")
        == str(resolved or "")
        == expected_candidate
        and str(mapping_version or "") == expected_mapping
    )


@Singleton
class MLP_PolicyNetwork(nn.Module):
    def __init__(self, state_dim, persona_dim, output_dim, persona_embed_dim=64):
        super().__init__()
        self.state_dim = state_dim
        self.persona_dim = persona_dim
        self.output_dim = output_dim
        self.persona_embed_dim = persona_embed_dim

        self.fc1 = nn.Linear(state_dim, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 32)
        self.fc4 = nn.Linear(32, output_dim)
        self.aux_value_fc = nn.Linear(128, 32)
        self.aux_value_out = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def get_shared_features(self, state):
        x = state.to(torch.float32)
        x = self.relu(self.fc1(x))
        return self.relu(self.fc2(x))

    def get_actor_logits(self, state, personas_matrix=None):
        x = self.relu(self.fc3(self.get_shared_features(state)))
        return self.fc4(x)

    def get_actor_probs(self, state, personas_matrix=None):
        return self.softmax(self.get_actor_logits(state, personas_matrix))

    def get_aux_value(self, state, personas_matrix=None):
        x = self.relu(self.aux_value_fc(self.get_shared_features(state)))
        return self.aux_value_out(x)

    def forward(self, state, personas_matrix):
        return self.get_actor_probs(state, personas_matrix)


class ValueNetwork(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.state_dim = state_dim
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, state):
        x = state.to(torch.float32)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


@Singleton
class ProcEvoPolicy(LearningPolicy):
    def __init__(self, agent_graph, action_graph, config_path="config/policy.json"):
        super().__init__(agent_graph, action_graph)
        with open(config_path, "r") as f:
            self.config = json.load(f)

        training_config = self.config.setdefault("training", {})
        requested_candidate_name, _ = resolve_agent_call_judge_online_candidate(
            training_config
        )
        if requested_candidate_name:
            logger.info(
                "Applied Agent-call Judge online candidate: %s",
                requested_candidate_name,
            )
        for key, value in DEFAULT_TRAINING_CONFIG.items():
            training_config.setdefault(key, value)

        self._load_config(training_config)
        self._print_judge_process_reward_config()
        state_representation_type = str(
            training_config.get("state_representation_type", "reward_model")
        ).strip().lower()
        if state_representation_type == "api_embedding":
            self.state_representation = APIEmbeddingStateRepresentation()
        elif state_representation_type == "reward_model":
            self.state_representation = RewardModelTokenRepresentation()
        else:
            raise ValueError(
                "state_representation_type must be reward_model or api_embedding"
            )

        self.persona_optimizer = None
        if self.enable_persona_optimization:
            raise RuntimeError(
                "Persona optimization is not supported in this release. "
                "Set enable_persona_optimization=false."
            )

        self.agent_hash_list = agent_graph.hash_nodes
        self.agent_role_list = agent_graph.role_nodes
        self.persona_action_map = {}
        self.persona_embedding_matrix = None
        self._refresh_persona_embedding()

        embed_dim = self.state_representation.dim
        self.policy_network = MLP_PolicyNetwork(
            state_dim=embed_dim,
            persona_dim=embed_dim,
            output_dim=self.actions_dim,
            persona_embed_dim=64,
        ).to(self.device)
        self.value_network = ValueNetwork(state_dim=embed_dim).to(self.device)

        self.policy_optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=self.learning_rate,
            eps=1e-5,
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_network.parameters(),
            lr=self.value_learning_rate,
            eps=1e-5,
        )
        self.optimizer = self.policy_optimizer

        if not self.training:
            self.load_model(self.get_latest_model_path())
        if self.loading:
            self.load_model(self.model_path)

        self.trajectory_buffer = {}
        self.task_aggregation = {}
        self.finished_episodes = []
        self.pending_persona_episodes = []
        self.pending_persona_snapshot_stats = self._empty_persona_snapshot_meta()
        self._runtime_path_uid_counter = defaultdict(int)
        self._agent_call_judge_step_uid_counter = defaultdict(int)
        self._runtime_fork_event_counter = defaultdict(int)
        self._allocated_runtime_path_ids = defaultdict(set)
        self._initial_runtime_path_ids = defaultdict(list)
        self._pending_child_runtime_path_ids = defaultdict(list)
        self._agent_call_judge_positive_path_budget_used = defaultdict(float)
        self._agent_call_judge_initial_weak_used = defaultdict(bool)
        self._agent_call_judge_conclude_positive_count = defaultdict(int)

        self.policy_losses = []
        self.rewards_history = []
        self.action_probs_history = []
        self.llm_action_probs_history = []
        self.reward_from_rm = []
        self.entropy_history = []

        self.end_action = torch.tensor(
            self.agent_graph.terminator_agent_index,
            device=self.device,
        )
        self.web_actions = torch.tensor(
            self.agent_graph.search_agent_indices,
            device=self.device,
        )
        self.end_action_idx = int(self.agent_graph.terminator_agent_index)
        self.web_actions_indices = [
            int(idx) for idx in self.agent_graph.search_agent_indices
        ]

        reward_factors = self.config["agent"]["reward_factors"]
        self.agent_reward_factor = [reward_factors["default"]] * self.actions_dim
        self.agent_reward_factor[self.end_action_idx] = reward_factors["terminator"]
        for web_idx in self.web_actions_indices:
            self.agent_reward_factor[web_idx] = reward_factors["web_search"]

        self.global_step = 0
        self.max_step_num = global_config.get("graph").get("max_step_num")
        self.llm_policy = LLMPolicy(self.agent_graph, self.action_graph)

        self.update_counter = 0
        self.policy_phase_counter = 0
        self.policy_update_count = 0
        self.aux_update_count = 0
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._agent_call_judge_raw_debug_lock = threading.Lock()
        self._agent_call_judge_raw_debug_counts = {}
        self._reset_agent_call_judge_raw_debug_file()
        self._agent_call_judge_reward_probe_lock = threading.Lock()
        self._agent_call_judge_eval_record_lock = threading.Lock()
        self._agent_call_judge_eval_record_seen = set()
        self.num_agent_call_judge_eval_record_written = 0
        self.num_agent_call_judge_eval_record_skipped = 0
        self.num_agent_call_judge_eval_record_duplicate_skipped = 0
        self.num_agent_call_judge_eval_record_write_error = 0
        self._agent_call_judge_pending_lock = threading.Lock()
        self._policy_runtime_state_lock = threading.Lock()
        self.policy_runtime_states = {}
        self.agent_call_judge_pending = defaultdict(list)
        self.agent_call_judge_pending_keys = defaultdict(set)
        self.agent_call_judge_step_refs = defaultdict(dict)
        self.agent_call_judge_task_stats = defaultdict(self._empty_agent_call_judge_task_stats)
        self.canonical_positive_monotonic_pending = defaultdict(list)
        self.canonical_positive_monotonic_submitted_uids = defaultdict(set)
        self.canonical_positive_monotonic_path_tails = {}
        self.sampling_finalize_counts = defaultdict(int)
        self.sampling_path_records = defaultdict(list)
        self.agent_call_judge_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.agent_call_judge_max_workers,
            thread_name_prefix="agent_call_judge",
        )
        self.canonical_positive_monotonic_builder_executor = None
        self.canonical_positive_monotonic_edge_executor = None
        self.canonical_positive_monotonic_delta_executor = None
        if self.canonical_positive_monotonic_online_enabled:
            self.canonical_positive_monotonic_builder_executor = (
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=(
                        self.canonical_positive_monotonic_builder_max_workers
                    ),
                    thread_name_prefix="canonical_state_builder",
                )
            )
            self.canonical_positive_monotonic_edge_executor = (
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=(
                        self.canonical_positive_monotonic_edge_max_workers
                    ),
                    thread_name_prefix="canonical_edge_judge",
                )
            )
            self.canonical_positive_monotonic_delta_executor = (
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=(
                        self.canonical_positive_monotonic_delta_max_workers
                    ),
                    thread_name_prefix="canonical_parallel_delta",
                )
            )
        self.canonical_positive_monotonic_online = None
        self.canonical_positive_monotonic_online_task_metrics = []
        self.canonical_positive_monotonic_online_gae_metrics = {}
        if self.canonical_positive_monotonic_online_enabled:
            api_config = global_config.get("api_keys") or {}
            api_key = str(
                os.environ.get("JUDGE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or api_config.get("openai_api_key")
                or ""
            )
            base_url = str(
                os.environ.get("JUDGE_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or api_config.get("openai_base_url")
                or ""
            )
            if self.canonical_positive_monotonic_online_run_judge and not api_key:
                raise RuntimeError(
                    "canonical_positive_monotonic online Judge requires "
                    "api_keys.openai_api_key"
                )
            self.canonical_positive_monotonic_online = (
                CanonicalPositiveMonotonicOnline(
                    model=self.canonical_positive_monotonic_online_model,
                    api_key=api_key,
                    base_url=base_url,
                    cache_root=self.canonical_positive_monotonic_online_cache_dir,
                    timeout=self.canonical_positive_monotonic_online_timeout_sec,
                    max_tokens=self.canonical_positive_monotonic_online_max_tokens,
                    builder_max_tokens=(
                        self.canonical_positive_monotonic_builder_max_tokens
                    ),
                    edge_max_tokens=(
                        self.canonical_positive_monotonic_edge_max_tokens
                    ),
                    delta_max_tokens=(
                        self.canonical_positive_monotonic_delta_max_tokens
                    ),
                    parallel_delta_enabled=(
                        self.canonical_positive_monotonic_parallel_delta_enabled
                    ),
                    parallel_delta_fallback_enabled=(
                        self.canonical_positive_monotonic_parallel_delta_fallback_enabled
                    ),
                    delta_primary_hard_timeout_sec=(
                        self.canonical_positive_monotonic_delta_primary_hard_timeout_sec
                    ),
                    delta_fallback_enabled=(
                        self.canonical_positive_monotonic_delta_fallback_enabled
                    ),
                    delta_fallback_model=(
                        self.canonical_positive_monotonic_delta_fallback_model
                    ),
                    delta_fallback_api_key=(
                        self.agent_call_judge_fallback_api_key or api_key
                    ),
                    delta_fallback_base_url=(
                        self.agent_call_judge_fallback_base_url or base_url
                    ),
                    delta_fallback_hard_timeout_sec=(
                        self.canonical_positive_monotonic_delta_fallback_hard_timeout_sec
                    ),
                    delta_request_max_workers=max(
                        self.canonical_positive_monotonic_delta_max_workers * 2,
                        20,
                    ),
                    max_retries=self.canonical_positive_monotonic_online_max_retries,
                    run_judge=self.canonical_positive_monotonic_online_run_judge,
                )
            )
            self._append_agent_call_judge_probe_payload(
                {
                    "record_type": "canonical_run_config",
                    "judge_model": self.canonical_positive_monotonic_online_model,
                    "judge_architecture": (
                        (
                            "parallel_delta_v1_local_reducer_builder_fallback"
                            if self.canonical_positive_monotonic_parallel_delta_fallback_enabled
                            else "parallel_delta_v1_local_reducer_no_online_fallback"
                        )
                        if self.canonical_positive_monotonic_parallel_delta_enabled
                        else "builder_v3a_plus_edge_v2"
                    ),
                    "delta_prompt_version": "canonical_parallel_delta_v1",
                    "builder_prompt_version": "canonical_state_builder_v3a",
                    "edge_prompt_version": "edge_gain_pairwise_v2",
                    "process_weight": self.agent_call_judge_reward_weight,
                    "positive_path_budget": (
                        CANONICAL_POSITIVE_MONOTONIC_PATH_BUDGET
                    ),
                    "negative_ppo_reward": False,
                    "global_realtime_judge": False,
                    "online_edge_shadow_enabled": (
                        self.canonical_positive_monotonic_online_edge_shadow_enabled
                    ),
                    "builder_max_tokens": (
                        self.canonical_positive_monotonic_builder_max_tokens
                    ),
                    "edge_max_tokens": (
                        self.canonical_positive_monotonic_edge_max_tokens
                    ),
                    "delta_max_tokens": (
                        self.canonical_positive_monotonic_delta_max_tokens
                    ),
                    "builder_max_workers": (
                        self.canonical_positive_monotonic_builder_max_workers
                    ),
                    "edge_max_workers": (
                        self.canonical_positive_monotonic_edge_max_workers
                    ),
                    "delta_max_workers": (
                        self.canonical_positive_monotonic_delta_max_workers
                    ),
                    "delta_primary_hard_timeout_seconds": (
                        self.canonical_positive_monotonic_delta_primary_hard_timeout_sec
                    ),
                    "delta_fallback_enabled": (
                        self.canonical_positive_monotonic_delta_fallback_enabled
                    ),
                    "delta_fallback_model": (
                        self.canonical_positive_monotonic_delta_fallback_model
                    ),
                    "delta_fallback_hard_timeout_seconds": (
                        self.canonical_positive_monotonic_delta_fallback_hard_timeout_sec
                    ),
                    "parallel_delta_enabled": (
                        self.canonical_positive_monotonic_parallel_delta_enabled
                    ),
                    "parallel_delta_fallback_enabled": (
                        self.canonical_positive_monotonic_parallel_delta_fallback_enabled
                    ),
                    "executor_mode": "all_edges_parallel_delta_pool",
                    "probe_path": self.agent_call_judge_reward_probe_path,
                }
            )

        atexit.register(self.save_model)
        atexit.register(self.shutdown_agent_call_judge_executor)

    def _load_config(self, training_config):
        self.device = self.config["device"]["type"]
        self.model_path = self.config["paths"]["model_path"]
        self.training = training_config["training"]
        self.loading = training_config["loading"]
        self.learning_rate = float(training_config["learning_rate"])
        self.value_learning_rate = float(
            training_config.get("value_learning_rate", self.learning_rate)
        )
        self.gamma = float(training_config["gamma"])
        self.gae_lambda = float(training_config.get("gae_lambda", 0.95))
        self.sample_size = int(training_config["sample_size"])
        self.lambda_kl_loss = float(training_config["lambda_kl_loss"])
        self.ppo_clip_eps = float(training_config.get("ppo_clip_eps", 0.2))
        self.ppo_epochs = int(training_config.get("ppo_epochs", 3))
        self.mini_batch_size = int(training_config.get("mini_batch_size", 64))
        self.entropy_coef = float(training_config.get("entropy_coef", 0.05))
        self.auxiliary_interval = int(training_config.get("auxiliary_interval", 8))
        self.auxiliary_epochs = int(training_config.get("auxiliary_epochs", 2))
        self.auxiliary_beta = float(training_config.get("auxiliary_beta", 1.0))

        self.enable_persona_optimization = bool(
            training_config.get("enable_persona_optimization", False)
        )
        self.personas_path = training_config.get(
            "personas_path",
            "personas/personas.jsonl",
        )
        self.role_cooldown_updates = max(
            int(training_config.get("role_cooldown_updates", 1)),
            0,
        )
        self.optimize_frequency = max(
            int(training_config.get("optimize_frequency", 8)),
            1,
        )

        self.enable_probe = bool(training_config.get("enable_probe", False))
        self.probe_print_rollout = bool(
            training_config.get("probe_print_rollout", False)
        )
        self.probe_print_policy_phase = bool(
            training_config.get("probe_print_policy_phase", True)
        )
        self.probe_print_aux_phase = bool(
            training_config.get("probe_print_aux_phase", True)
        )
        self.probe_print_termination = bool(
            training_config.get("probe_print_termination", True)
        )

        self.enable_agent_call_judge = bool(
            training_config.get("enable_agent_call_judge", True)
        )
        self.agent_call_judge_prompt_file = str(
            training_config.get(
                "agent_call_judge_prompt_file",
                "prompts/agent_call_judge_v2_outcome_general.txt",
            )
            or ""
        ).strip()
        self.agent_call_judge_prompt_template = self._load_agent_call_judge_prompt_template()
        self.agent_call_judge_model = str(
            training_config.get("agent_call_judge_model", "deepseek-v3.2")
        )
        self.agent_call_judge_api_key = str(
            training_config.get("agent_call_judge_api_key", "") or ""
        ).strip()
        self.agent_call_judge_base_url = str(
            training_config.get("agent_call_judge_base_url", "") or ""
        ).strip()
        self._agent_call_judge_client = None
        self.agent_call_judge_fallback_model = str(
            training_config.get("agent_call_judge_fallback_model", "gpt-4.1-mini")
        )
        self.agent_call_judge_fallback_api_key = str(
            training_config.get("agent_call_judge_fallback_api_key", "") or ""
        ).strip()
        self.agent_call_judge_fallback_base_url = str(
            training_config.get("agent_call_judge_fallback_base_url", "") or ""
        ).strip()
        self._agent_call_judge_fallback_client = None
        self.agent_call_judge_enable_fallback = bool(
            training_config.get("agent_call_judge_enable_fallback", True)
        )
        self.agent_call_judge_temperature = float(
            training_config.get("agent_call_judge_temperature", 0.0)
        )
        self.agent_call_judge_max_tokens = max(
            int(training_config.get("agent_call_judge_max_tokens", 200)),
            1,
        )
        self.agent_call_judge_budget_per_task = max(
            int(training_config.get("agent_call_judge_budget_per_task", 4)),
            0,
        )
        self.agent_call_judge_max_input_chars = max(
            int(training_config.get("agent_call_judge_max_input_chars", 1600)),
            400,
        )
        self.agent_call_judge_step_chars = max(
            int(training_config.get("agent_call_judge_step_chars", 400)),
            80,
        )
        self.agent_call_judge_apply_reward = bool(
            training_config.get("agent_call_judge_apply_reward", False)
        )
        self.agent_call_judge_max_workers = max(
            int(training_config.get("agent_call_judge_max_workers", 20)),
            1,
        )
        self.canonical_positive_monotonic_online_enabled = bool(
            training_config.get(
                "canonical_positive_monotonic_online_enabled",
                False,
            )
        )
        self.canonical_positive_monotonic_online_model = str(
            training_config.get(
                "canonical_positive_monotonic_online_model",
                "deepseek-v3.2",
            )
        )
        self.canonical_positive_monotonic_online_cache_dir = str(
            training_config.get(
                "canonical_positive_monotonic_online_cache_dir",
                "results/canonical_positive_monotonic_online/cache/ppo_online",
            )
        )
        self.canonical_positive_monotonic_online_timeout_sec = max(
            float(
                training_config.get(
                    "canonical_positive_monotonic_online_timeout_sec",
                    90.0,
                )
            ),
            1.0,
        )
        self.canonical_positive_monotonic_online_max_tokens = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_online_max_tokens",
                    1200,
                )
            ),
            1,
        )
        self.canonical_positive_monotonic_builder_max_tokens = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_builder_max_tokens",
                    self.canonical_positive_monotonic_online_max_tokens,
                )
            ),
            1,
        )
        self.canonical_positive_monotonic_edge_max_tokens = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_edge_max_tokens",
                    self.canonical_positive_monotonic_online_max_tokens,
                )
            ),
            1,
        )
        self.canonical_positive_monotonic_online_edge_shadow_enabled = bool(
            training_config.get(
                "canonical_positive_monotonic_online_edge_shadow_enabled",
                True,
            )
        )
        self.canonical_positive_monotonic_parallel_delta_enabled = bool(
            training_config.get(
                "canonical_positive_monotonic_parallel_delta_enabled",
                False,
            )
        )
        self.canonical_positive_monotonic_parallel_delta_fallback_enabled = bool(
            training_config.get(
                "canonical_positive_monotonic_parallel_delta_fallback_enabled",
                False,
            )
        )
        self.canonical_positive_monotonic_delta_max_tokens = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_delta_max_tokens",
                    448,
                )
            ),
            1,
        )
        self.canonical_positive_monotonic_delta_primary_hard_timeout_sec = max(
            float(
                training_config.get(
                    "canonical_positive_monotonic_delta_primary_hard_timeout_sec",
                    40.0,
                )
            ),
            0.01,
        )
        self.canonical_positive_monotonic_delta_fallback_enabled = bool(
            training_config.get(
                "canonical_positive_monotonic_delta_fallback_enabled",
                True,
            )
        )
        self.canonical_positive_monotonic_delta_fallback_model = str(
            training_config.get(
                "canonical_positive_monotonic_delta_fallback_model",
                self.agent_call_judge_fallback_model,
            )
            or ""
        ).strip()
        self.canonical_positive_monotonic_delta_fallback_hard_timeout_sec = max(
            float(
                training_config.get(
                    "canonical_positive_monotonic_delta_fallback_hard_timeout_sec",
                    30.0,
                )
            ),
            0.01,
        )
        self.canonical_positive_monotonic_online_max_retries = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_online_max_retries",
                    2,
                )
            ),
            0,
        )
        self.canonical_positive_monotonic_online_run_judge = bool(
            training_config.get(
                "canonical_positive_monotonic_online_run_judge",
                True,
            )
        )
        self.canonical_positive_monotonic_builder_max_workers = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_builder_max_workers",
                    min(self.agent_call_judge_max_workers, 4),
                )
            ),
            1,
        )
        self.canonical_positive_monotonic_edge_max_workers = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_edge_max_workers",
                    max(self.agent_call_judge_max_workers, 8),
                )
            ),
            1,
        )
        self.canonical_positive_monotonic_delta_max_workers = max(
            int(
                training_config.get(
                    "canonical_positive_monotonic_delta_max_workers",
                    max(self.agent_call_judge_max_workers, 20),
                )
            ),
            1,
        )
        self.agent_call_judge_collect_grace_sec = max(
            float(training_config.get("agent_call_judge_collect_grace_sec", 2.0)),
            0.0,
        )
        self.agent_call_judge_async_mode_raw = str(
            training_config.get("agent_call_judge_async_mode", "action")
        ).strip().lower()
        self.agent_call_judge_async_mode = self._resolve_agent_call_judge_async_mode(
            self.agent_call_judge_async_mode_raw
        )
        self.agent_call_judge_max_retries = max(
            int(training_config.get("agent_call_judge_max_retries", 0)),
            0,
        )
        self.agent_call_judge_retry_on_length = bool(
            training_config.get("agent_call_judge_retry_on_length", True)
        )
        self.agent_call_judge_retry_on_empty = bool(
            training_config.get("agent_call_judge_retry_on_empty", True)
        )
        self.agent_call_judge_retry_on_parse_error = bool(
            training_config.get("agent_call_judge_retry_on_parse_error", True)
        )
        self.agent_call_judge_retry_on_abort = bool(
            training_config.get("agent_call_judge_retry_on_abort", True)
        )
        self.agent_call_judge_retry_on_api_error = bool(
            training_config.get("agent_call_judge_retry_on_api_error", True)
        )
        # Agent-call Judge treats timeout as a terminal diagnostic result. Even
        # if a config opts in, timeout retries are disabled to avoid long-tail
        # judge futures escaping the worker deadline.
        self.agent_call_judge_retry_on_timeout = False
        self.agent_call_judge_retry_on_reasoning_leak = bool(
            training_config.get("agent_call_judge_retry_on_reasoning_leak", True)
        )
        self.agent_call_judge_retry_on_token_abnormal = bool(
            training_config.get("agent_call_judge_retry_on_token_abnormal", True)
        )
        self.agent_call_judge_retry_max_tokens = max(
            int(training_config.get("agent_call_judge_retry_max_tokens", 800)),
            1,
        )
        self.agent_call_judge_timeout_sec = max(
            float(training_config.get("agent_call_judge_timeout_sec", 10)),
            1.0,
        )
        self.agent_call_judge_fallback_timeout_sec = max(
            float(
                training_config.get(
                    "agent_call_judge_fallback_timeout_sec",
                    self.agent_call_judge_timeout_sec,
                )
            ),
            1.0,
        )
        self.agent_call_judge_dump_raw_debug = bool(
            training_config.get("agent_call_judge_dump_raw_debug", True)
        )
        self.agent_call_judge_raw_debug_path = str(
            training_config.get(
                "agent_call_judge_raw_debug_path",
                "agent_call_judge_raw_debug.jsonl",
            )
        )
        self.agent_call_judge_raw_debug_max_records_per_task = max(
            int(training_config.get("agent_call_judge_raw_debug_max_records_per_task", 20)),
            0,
        )
        self.agent_call_judge_raw_debug_content_chars = max(
            int(training_config.get("agent_call_judge_raw_debug_content_chars", 3000)),
            0,
        )
        self.agent_call_judge_raw_debug_prompt_chars = max(
            int(training_config.get("agent_call_judge_raw_debug_prompt_chars", 1200)),
            0,
        )
        self.agent_call_judge_eval_record_enabled = bool(
            training_config.get("agent_call_judge_eval_record_enabled", False)
        )
        self.agent_call_judge_eval_record_path = str(
            training_config.get(
                "agent_call_judge_eval_record_path",
                "logs/agent_call_judge_eval.jsonl",
            )
        )
        self.agent_call_judge_eval_record_max_records = max(
            int(training_config.get("agent_call_judge_eval_record_max_records", 0)),
            0,
        )
        self.agent_call_judge_eval_record_include_judge_result = bool(
            training_config.get("agent_call_judge_eval_record_include_judge_result", True)
        )
        self.agent_call_judge_eval_record_include_prompt = bool(
            training_config.get("agent_call_judge_eval_record_include_prompt", False)
        )
        self.agent_call_judge_eval_record_include_raw_output = bool(
            training_config.get("agent_call_judge_eval_record_include_raw_output", True)
        )
        self.agent_call_judge_eval_record_only_judged_steps = bool(
            training_config.get("agent_call_judge_eval_record_only_judged_steps", True)
        )
        self.agent_call_judge_selection_mode = str(
            training_config.get("agent_call_judge_selection_mode", "full")
        ).strip().lower()
        if self.agent_call_judge_selection_mode not in ("budget", "full", "none"):
            self.agent_call_judge_selection_mode = "full"
        self.agent_call_judge_execution_mode = str(
            training_config.get("agent_call_judge_execution_mode", "sync")
        ).strip().lower()
        self.agent_call_judge_input_price_per_1k = max(
            float(training_config.get("agent_call_judge_input_price_per_1k", 0.0008)),
            0.0,
        )
        self.agent_call_judge_output_price_per_1k = max(
            float(training_config.get("agent_call_judge_output_price_per_1k", 0.0016)),
            0.0,
        )
        self.agent_call_judge_reward_enabled = bool(
            training_config.get("agent_call_judge_reward_enabled", False)
        )
        self.agent_call_judge_reward_apply_to_ppo = bool(
            training_config.get("agent_call_judge_reward_apply_to_ppo", False)
        )
        self.agent_call_judge_reward_mapping_version = str(
            training_config.get("agent_call_judge_reward_mapping_version", "conservative_v1")
        )
        self.agent_call_judge_requested_candidate_name = str(
            training_config.get("agent_call_judge_requested_candidate_name", "") or ""
        )
        self.agent_call_judge_resolved_candidate_name = str(
            training_config.get("agent_call_judge_resolved_candidate_name", "") or ""
        )
        self.agent_call_judge_reward_weight = float(
            training_config.get("agent_call_judge_reward_weight", 0.02)
        )
        self.agent_call_judge_reward_no_good_bonus = bool(
            training_config.get("agent_call_judge_reward_no_good_bonus", True)
        )
        self.agent_call_judge_good_bonus = float(
            training_config.get("agent_call_judge_good_bonus", 0.0)
        )
        self.agent_call_judge_fallback_reward_scale = float(
            training_config.get("agent_call_judge_fallback_reward_scale", 1.0)
        )
        self.agent_call_judge_reward_clip_min = float(
            training_config.get("agent_call_judge_reward_clip_min", -0.08)
        )
        self.agent_call_judge_reward_clip_max = float(
            training_config.get("agent_call_judge_reward_clip_max", 0.02)
        )
        self.agent_call_judge_terminal_judge_reward_enabled = bool(
            training_config.get("agent_call_judge_terminal_judge_reward_enabled", False)
        )
        self.agent_call_judge_process_answer_producing_positive_raw = float(
            training_config.get(
                "agent_call_judge_process_answer_producing_positive_raw",
                0.01,
            )
        )
        self.agent_call_judge_process_verified_progress_positive_raw = float(
            training_config.get(
                "agent_call_judge_process_verified_progress_positive_raw",
                0.003,
            )
        )
        self.agent_call_judge_process_verified_reasoning_positive_raw = float(
            training_config.get(
                "agent_call_judge_process_verified_reasoning_positive_raw",
                self.agent_call_judge_process_verified_progress_positive_raw,
            )
        )
        self.agent_call_judge_process_verified_conclude_positive_raw = float(
            training_config.get(
                "agent_call_judge_process_verified_conclude_positive_raw",
                self.agent_call_judge_process_verified_progress_positive_raw,
            )
        )
        self.agent_call_judge_process_verified_summarize_positive_raw = float(
            training_config.get(
                "agent_call_judge_process_verified_summarize_positive_raw",
                self.agent_call_judge_process_verified_progress_positive_raw,
            )
        )
        self.agent_call_judge_process_verified_reasoning_strong_raw = float(
            training_config.get("agent_call_judge_process_verified_reasoning_strong_raw", 0.004)
        )
        self.agent_call_judge_process_verified_reasoning_weak_raw = float(
            training_config.get("agent_call_judge_process_verified_reasoning_weak_raw", 0.002)
        )
        self.agent_call_judge_process_verified_conclude_strong_raw = float(
            training_config.get("agent_call_judge_process_verified_conclude_strong_raw", 0.002)
        )
        self.agent_call_judge_process_verified_conclude_weak_raw = float(
            training_config.get("agent_call_judge_process_verified_conclude_weak_raw", 0.001)
        )
        self.agent_call_judge_process_verified_summarize_strong_raw = float(
            training_config.get("agent_call_judge_process_verified_summarize_strong_raw", 0.003)
        )
        self.agent_call_judge_process_verified_summarize_weak_raw = float(
            training_config.get("agent_call_judge_process_verified_summarize_weak_raw", 0.0015)
        )
        self.agent_call_judge_process_repair_positive_raw = float(
            training_config.get("agent_call_judge_process_repair_positive_raw", 0.0)
        )
        self.agent_call_judge_process_harmful_negative_raw = float(
            training_config.get("agent_call_judge_process_harmful_negative_raw", 0.0)
        )
        self.agent_call_judge_process_confidence_threshold = float(
            training_config.get("agent_call_judge_process_confidence_threshold", 0.95)
        )
        self.agent_call_judge_process_strong_confidence_threshold = float(
            training_config.get("agent_call_judge_process_strong_confidence_threshold", 0.98)
        )
        self.agent_call_judge_process_weak_confidence_threshold = float(
            training_config.get("agent_call_judge_process_weak_confidence_threshold", 0.97)
        )
        self.agent_call_judge_process_require_grounded = bool(
            training_config.get("agent_call_judge_process_require_grounded", True)
        )
        self.agent_call_judge_process_require_no_major_risk = bool(
            training_config.get("agent_call_judge_process_require_no_major_risk", True)
        )
        self.agent_call_judge_process_require_state_non_decrease = bool(
            training_config.get(
                "agent_call_judge_process_require_state_non_decrease",
                True,
            )
        )
        self.agent_call_judge_process_state_decrease_margin = float(
            training_config.get("agent_call_judge_process_state_decrease_margin", 0.02)
        )
        self.agent_call_judge_process_max_positive_step_idx = int(
            training_config.get("agent_call_judge_process_max_positive_step_idx", 3)
        )
        self.agent_call_judge_process_state_delta_strong_margin = float(
            training_config.get("agent_call_judge_process_state_delta_strong_margin", -0.02)
        )
        self.agent_call_judge_process_state_delta_weak_margin = float(
            training_config.get("agent_call_judge_process_state_delta_weak_margin", -0.05)
        )
        self.agent_call_judge_process_step_decay_start = int(
            training_config.get("agent_call_judge_process_step_decay_start", 4)
        )
        self.agent_call_judge_process_step4_multiplier = float(
            training_config.get("agent_call_judge_process_step4_multiplier", 0.5)
        )
        self.agent_call_judge_process_positive_path_budget_raw = float(
            training_config.get("agent_call_judge_process_positive_path_budget_raw", 0.012)
        )
        self.agent_call_judge_repaired_process = {
            key: training_config.get(
                key.removeprefix("agent_call_judge_repaired_"),
                training_config.get(key, default),
            )
            for key, default in DEFAULT_TRAINING_CONFIG.items()
            if key.startswith("agent_call_judge_repaired_")
        }
        repaired_effective_config = repaired_process_reward_config(
            {
                "agent_call_judge_requested_candidate_name": (
                    self.agent_call_judge_requested_candidate_name
                ),
                "agent_call_judge_resolved_candidate_name": (
                    self.agent_call_judge_resolved_candidate_name
                ),
                "agent_call_judge_reward_mapping_version": (
                    self.agent_call_judge_reward_mapping_version
                ),
                "agent_call_judge_reward_apply_to_ppo": (
                    self.agent_call_judge_reward_apply_to_ppo
                ),
                "agent_call_judge_reward_weight": self.agent_call_judge_reward_weight,
                **self.agent_call_judge_repaired_process,
            }
        )
        self.agent_call_judge_repaired_effective_config = repaired_effective_config
        mapping_config_json = json.dumps(
            repaired_effective_config,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        self.agent_call_judge_mapping_config_hash = hashlib.sha256(
            mapping_config_json.encode("utf-8")
        ).hexdigest()
        if (
            self.agent_call_judge_resolved_candidate_name
            == PROCESS_ONLY_REPAIRED_V2_HISTORICAL_SCALE_CANDIDATE
        ):
            assert abs(repaired_effective_config["global_reward_weight"] - 0.05) < 1e-12
            assert abs(repaired_effective_config["positive_scale"] - 0.75) < 1e-12
        self.agent_call_judge_process_initial_weak_enabled = bool(
            training_config.get("agent_call_judge_process_initial_weak_enabled", True)
        )
        self.agent_call_judge_process_initial_reasoning_weak_raw = float(
            training_config.get("agent_call_judge_process_initial_reasoning_weak_raw", 0.0015)
        )
        self.agent_call_judge_process_initial_summarize_weak_raw = float(
            training_config.get("agent_call_judge_process_initial_summarize_weak_raw", 0.001)
        )
        self.agent_call_judge_process_initial_conclude_weak_raw = float(
            training_config.get("agent_call_judge_process_initial_conclude_weak_raw", 0.0)
        )
        self.agent_call_judge_process_initial_confidence_threshold = float(
            training_config.get("agent_call_judge_process_initial_confidence_threshold", 0.95)
        )
        self.agent_call_judge_process_initial_step_scope = int(
            training_config.get("agent_call_judge_process_initial_step_scope", 0)
        )
        self.agent_call_judge_process_conclude_fallback_enabled = bool(
            training_config.get("agent_call_judge_process_conclude_fallback_enabled", True)
        )
        self.agent_call_judge_process_conclude_once_per_path = bool(
            training_config.get("agent_call_judge_process_conclude_once_per_path", True)
        )
        self.agent_call_judge_process_conclude_requires_no_prior_positive = bool(
            training_config.get(
                "agent_call_judge_process_conclude_requires_no_prior_positive",
                True,
            )
        )
        self.agent_call_judge_process_conclude_max_full_step_idx = int(
            training_config.get("agent_call_judge_process_conclude_max_full_step_idx", 2)
        )
        self.agent_call_judge_process_conclude_step3_multiplier = float(
            training_config.get("agent_call_judge_process_conclude_step3_multiplier", 0.5)
        )
        self.agent_call_judge_process_conclude_disable_after_step_idx = int(
            training_config.get("agent_call_judge_process_conclude_disable_after_step_idx", 4)
        )
        self.agent_call_judge_process_answer_actions = training_config.get(
            "agent_call_judge_process_answer_actions",
            [
                "python",
                "summarize",
            ],
        )
        self.agent_call_judge_process_planning_like_actions = training_config.get(
            "agent_call_judge_process_planning_like_actions",
            [
                "planning",
                "planner",
                "plan",
                "reflect",
                "modify",
                "question",
                "critique",
            ],
        )
        self.agent_call_judge_stop_quality_aware_confidence_threshold = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_confidence_threshold",
                0.65,
            )
        )
        self.agent_call_judge_stop_quality_aware_local_clip_min = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_local_clip_min",
                -0.070,
            )
        )
        self.agent_call_judge_stop_quality_aware_local_clip_max = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_local_clip_max",
                0.020,
            )
        )
        self.agent_call_judge_stop_quality_aware_early_bad_terminate_penalty_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_early_bad_terminate_penalty_raw",
                -0.050,
            )
        )
        self.agent_call_judge_stop_quality_aware_early_low_quality_conclude_penalty_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_early_low_quality_conclude_penalty_raw",
                -0.025,
            )
        )
        self.agent_call_judge_stop_quality_aware_high_quality_conclude_bonus_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_high_quality_conclude_bonus_raw",
                0.003,
            )
        )
        self.agent_call_judge_stop_quality_aware_high_quality_nonterminal_bonus_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_high_quality_nonterminal_bonus_raw",
                0.003,
            )
        )
        self.agent_call_judge_stop_quality_aware_late_low_quality_conclude_penalty_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_late_low_quality_conclude_penalty_raw",
                -0.004,
            )
        )
        self.agent_call_judge_stop_quality_aware_mid_bad_terminate_penalty_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_mid_bad_terminate_penalty_raw",
                -0.015,
            )
        )
        self.agent_call_judge_stop_quality_aware_mid_low_quality_conclude_penalty_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_mid_low_quality_conclude_penalty_raw",
                -0.010,
            )
        )
        self.agent_call_judge_stop_quality_aware_modify_planning_pos_scale = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_modify_planning_pos_scale",
                0.0,
            )
        )
        self.agent_call_judge_stop_quality_aware_nonterminal_bad_neg_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_nonterminal_bad_neg_raw",
                0.0,
            )
        )
        self.agent_call_judge_stop_quality_aware_no_prior_answer_terminate_penalty_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_no_prior_answer_terminate_penalty_raw",
                -0.004,
            )
        )
        self.agent_call_judge_stop_quality_aware_nonterminal_confidence_threshold = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_nonterminal_confidence_threshold",
                0.75,
            )
        )
        self.agent_call_judge_stop_quality_aware_nonterminal_max_bonus_step_idx = int(
            training_config.get(
                "agent_call_judge_stop_quality_aware_nonterminal_max_bonus_step_idx",
                3,
            )
        )
        self.agent_call_judge_stop_quality_aware_nonterminal_medium_pos_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_nonterminal_medium_pos_raw",
                0.0,
            )
        )
        self.agent_call_judge_stop_quality_aware_nonterminal_pos_scale = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_nonterminal_pos_scale",
                0.2,
            )
        )
        self.agent_call_judge_stop_quality_aware_uncertain_conclude_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_uncertain_conclude_raw",
                -0.001,
            )
        )
        self.agent_call_judge_stop_quality_aware_uncertain_late_terminate_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_uncertain_late_terminate_raw",
                -0.004,
            )
        )
        self.agent_call_judge_stop_quality_aware_valid_late_terminate_raw = float(
            training_config.get(
                "agent_call_judge_stop_quality_aware_valid_late_terminate_raw",
                0.0,
            )
        )
        self.agent_call_judge_gated_conflict_scale = float(
            training_config.get("agent_call_judge_gated_conflict_scale", 0.3)
        )
        self.agent_call_judge_gated_neutral_scale = float(
            training_config.get("agent_call_judge_gated_neutral_scale", 0.2)
        )
        self.agent_call_judge_gated_finalization_neg_scale = float(
            training_config.get("agent_call_judge_gated_finalization_neg_scale", 0.6)
        )
        self.agent_call_judge_gated_low_confidence_scale = float(
            training_config.get("agent_call_judge_gated_low_confidence_scale", 1.0)
        )
        self.agent_call_judge_reward_exclude_timeout = bool(
            training_config.get("agent_call_judge_reward_exclude_timeout", True)
        )
        self.agent_call_judge_reward_exclude_api_error = bool(
            training_config.get("agent_call_judge_reward_exclude_api_error", True)
        )
        self.agent_call_judge_reward_exclude_provider_wrong_content = bool(
            training_config.get(
                "agent_call_judge_reward_exclude_provider_wrong_content",
                True,
            )
        )
        self.agent_call_judge_reward_exclude_fallback_failed = bool(
            training_config.get("agent_call_judge_reward_exclude_fallback_failed", True)
        )
        self.agent_call_judge_reward_probe_enabled = bool(
            training_config.get("agent_call_judge_reward_probe_enabled", True)
        )
        self.agent_call_judge_reward_probe_path = str(
            training_config.get(
                "agent_call_judge_reward_probe_path",
                "logs/agent_call_judge_reward_probe.jsonl",
            )
        )
        self.agent_call_judge_path_process_adv_enabled = bool(
            training_config.get("agent_call_judge_path_process_adv_enabled", False)
        )
        self.agent_call_judge_path_process_adv_mode = str(
            training_config.get(
                "agent_call_judge_path_process_adv_mode",
                "sibling_centered_zscore",
            )
        )
        self.agent_call_judge_path_process_adv_weight = float(
            training_config.get("agent_call_judge_path_process_adv_weight", 0.05)
        )
        self.agent_call_judge_path_process_adv_score_norm = float(
            training_config.get("agent_call_judge_path_process_adv_score_norm", 0.01)
        )
        self.agent_call_judge_path_process_adv_clip = float(
            training_config.get("agent_call_judge_path_process_adv_clip", 1.0)
        )
        self.agent_call_judge_path_process_adv_apply_negative = bool(
            training_config.get("agent_call_judge_path_process_adv_apply_negative", True)
        )
        self.agent_call_judge_path_process_adv_min_sibling_paths = int(
            training_config.get("agent_call_judge_path_process_adv_min_sibling_paths", 2)
        )
        self.agent_call_judge_path_process_adv_eps = float(
            training_config.get("agent_call_judge_path_process_adv_eps", 1e-6)
        )
        self.agent_call_judge_path_process_adv_distribute_over_steps = bool(
            training_config.get(
                "agent_call_judge_path_process_adv_distribute_over_steps",
                True,
            )
        )
        self.agent_call_judge_path_process_adv_initial_reasoning_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_initial_reasoning_multiplier",
                0.0,
            )
        )
        self.agent_call_judge_path_process_adv_initial_summarize_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_initial_summarize_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_weak_reasoning_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_weak_reasoning_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_weak_summarize_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_weak_summarize_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_reasoning_strong_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_reasoning_strong_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_summarize_strong_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_summarize_strong_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_answer_high_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_answer_high_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_conclude_fallback_multiplier = float(
            training_config.get(
                "agent_call_judge_path_process_adv_conclude_fallback_multiplier",
                1.0,
            )
        )
        self.agent_call_judge_path_process_adv_outcome_gate_enabled = bool(
            training_config.get(
                "agent_call_judge_path_process_adv_outcome_gate_enabled",
                False,
            )
        )
        self.agent_call_judge_path_process_adv_require_positive_final_reward = bool(
            training_config.get(
                "agent_call_judge_path_process_adv_require_positive_final_reward",
                False,
            )
        )
        self.agent_call_judge_early_stop_prior_enabled = bool(
            training_config.get("agent_call_judge_early_stop_prior_enabled", False)
        )
        self.agent_call_judge_early_stop_prior_candidate_name = str(
            training_config.get("agent_call_judge_early_stop_prior_candidate_name", "")
            or ""
        )
        self.agent_call_judge_early_stop_prior_penalty = float(
            training_config.get("agent_call_judge_early_stop_prior_penalty", -0.03)
        )
        self.agent_call_judge_early_stop_prior_apply_step_idx = int(
            training_config.get("agent_call_judge_early_stop_prior_apply_step_idx", 0)
        )
        self.agent_call_judge_early_stop_prior_max_step_idx = int(
            training_config.get(
                "agent_call_judge_early_stop_prior_max_step_idx",
                self.agent_call_judge_early_stop_prior_apply_step_idx,
            )
        )
        self.agent_call_judge_early_stop_prior_only_len1_path = bool(
            training_config.get("agent_call_judge_early_stop_prior_only_len1_path", True)
        )
        self.agent_call_judge_early_stop_prior_max_path_len = int(
            training_config.get(
                "agent_call_judge_early_stop_prior_max_path_len",
                1 if self.agent_call_judge_early_stop_prior_only_len1_path else 2,
            )
        )
        self.agent_call_judge_early_stop_prior_require_no_answer_evidence = bool(
            training_config.get(
                "agent_call_judge_early_stop_prior_require_no_answer_evidence",
                True,
            )
        )
        self.agent_call_judge_early_stop_prior_require_no_process_evidence = bool(
            training_config.get(
                "agent_call_judge_early_stop_prior_require_no_process_evidence",
                True,
            )
        )
        self.agent_call_judge_early_stop_prior_apply_to_advantage = bool(
            training_config.get(
                "agent_call_judge_early_stop_prior_apply_to_advantage",
                True,
            )
        )
        self.agent_call_judge_early_stop_prior_apply_after_advantage_norm = bool(
            training_config.get(
                "agent_call_judge_early_stop_prior_apply_after_advantage_norm",
                True,
            )
        )
        self.agent_call_judge_early_stop_prior_apply_to_action = str(
            training_config.get(
                "agent_call_judge_early_stop_prior_apply_to_action",
                "terminate",
            )
        )
        self.agent_call_judge_early_stop_prior_hard_mask = bool(
            training_config.get(
                "agent_call_judge_early_stop_prior_hard_mask",
                False,
            )
        )
        self.agent_call_judge_success_onset_bonus_enabled = bool(
            training_config.get("agent_call_judge_success_onset_bonus_enabled", False)
        )
        self.agent_call_judge_success_onset_candidate_name = str(
            training_config.get("agent_call_judge_success_onset_candidate_name", "") or ""
        )
        self.agent_call_judge_success_onset_require_final_correct = bool(
            training_config.get("agent_call_judge_success_onset_require_final_correct", True)
        )
        self.agent_call_judge_success_onset_bonus = float(
            training_config.get("agent_call_judge_success_onset_bonus", 0.015)
        )
        self.agent_call_judge_success_onset_apply_after_advantage_norm = bool(
            training_config.get(
                "agent_call_judge_success_onset_apply_after_advantage_norm",
                True,
            )
        )
        self.agent_call_judge_success_onset_once_per_path = bool(
            training_config.get("agent_call_judge_success_onset_once_per_path", True)
        )
        self.agent_call_judge_success_onset_max_step_idx = int(
            training_config.get("agent_call_judge_success_onset_max_step_idx", 4)
        )
        self.agent_call_judge_success_onset_apply_negative = bool(
            training_config.get("agent_call_judge_success_onset_apply_negative", False)
        )
        self.agent_call_judge_success_onset_reasoning_multiplier = float(
            training_config.get("agent_call_judge_success_onset_reasoning_multiplier", 1.0)
        )
        self.agent_call_judge_success_onset_summarize_multiplier = float(
            training_config.get("agent_call_judge_success_onset_summarize_multiplier", 1.0)
        )
        self.agent_call_judge_success_onset_python_multiplier = float(
            training_config.get("agent_call_judge_success_onset_python_multiplier", 1.0)
        )
        self.agent_call_judge_success_onset_conclude_multiplier = float(
            training_config.get("agent_call_judge_success_onset_conclude_multiplier", 0.5)
        )
        self.agent_call_judge_success_onset_step0_conclude_rebalance_enabled = bool(
            training_config.get("agent_call_judge_success_onset_step0_conclude_rebalance_enabled", False)
        )
        self.agent_call_judge_success_onset_step0_conclude_multiplier = float(
            training_config.get("agent_call_judge_success_onset_step0_conclude_multiplier", 0.5)
        )
        self.agent_call_judge_success_onset_exclude_terminal = bool(
            training_config.get("agent_call_judge_success_onset_exclude_terminal", True)
        )
        self.agent_call_judge_success_onset_exclude_planning_like = bool(
            training_config.get(
                "agent_call_judge_success_onset_exclude_planning_like",
                True,
            )
        )
        self.agent_call_judge_success_support = {
            key: training_config.get(key, default)
            for key, default in DEFAULT_TRAINING_CONFIG.items()
            if key.startswith("agent_call_judge_success_support_")
        }
        self.agent_call_judge_mixed_core_residual = {
            key: training_config.get(key, default)
            for key, default in DEFAULT_TRAINING_CONFIG.items()
            if key.startswith("agent_call_judge_mixed_core_residual_")
        }
        self.agent_call_judge_preanswer_support = {
            key: training_config.get(key, default)
            for key, default in DEFAULT_TRAINING_CONFIG.items()
            if key.startswith("agent_call_judge_preanswer_support_")
        }
        self.agent_call_judge_reward_run_id = (
            datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            + f"-{os.getpid()}"
        )
        self._reset_agent_call_judge_reward_probe_file()
        self.main_model_input_price_per_1k = max(
            float(training_config.get("main_model_input_price_per_1k", 0.0016)),
            0.0,
        )
        self.main_model_output_price_per_1k = max(
            float(training_config.get("main_model_output_price_per_1k", 0.0064)),
            0.0,
        )
        self.process_card_instruction_chars_est = max(
            int(training_config.get("process_card_instruction_chars_est", 900)),
            0,
        )

        self.progress_deadband = max(
            float(training_config.get("progress_deadband", 0.03)),
            0.0,
        )
        self.positive_progress_reward_alpha = float(
            training_config.get("positive_progress_reward_alpha", 1.0)
        )
        self.negative_progress_penalty_alpha = float(
            training_config.get("negative_progress_penalty_alpha", 0.6)
        )
        self.best_bonus_alpha = float(training_config.get("best_bonus_alpha", 0.6))
        self.best_bonus_margin = max(
            float(training_config.get("best_bonus_margin", 0.02)),
            0.0,
        )
        self.progress_cost_beta = float(
            training_config.get("progress_cost_beta", 0.15)
        )

        self.relative_length_penalty_coef = float(
            training_config.get("relative_length_penalty_coef", 0.15)
        )
        self.path_return_weight = float(
            training_config.get("path_return_weight", 0.7)
        )
        self.terminal_score_weight = float(
            training_config.get("terminal_score_weight", 0.3)
        )
        self.process_gate_beta = float(training_config.get("process_gate_beta", 1.0))
        self.process_advantage_alpha = min(
            max(float(training_config.get("process_advantage_alpha", 0.2)), 0.0),
            0.5,
        )
        self.stagnation_penalty_coef = max(
            float(training_config.get("stagnation_penalty_coef", 0.005)),
            0.0,
        )
        self.stagnation_penalty_power = max(
            float(training_config.get("stagnation_penalty_power", 2.0)),
            1.0,
        )
        self.stagnation_penalty_cap = max(
            float(training_config.get("stagnation_penalty_cap", 0.03)),
            0.0,
        )
        self.stagnation_free_steps = max(
            int(training_config.get("stagnation_free_steps", 3)),
            0,
        )
        self.terminal_recent_k = max(
            int(training_config.get("terminal_recent_k", 2)),
            0,
        )
        self.terminal_recent_bonus_alpha = float(
            training_config.get("terminal_recent_bonus_alpha", 0.12)
        )
        self.terminal_recent_penalty_alpha = float(
            training_config.get("terminal_recent_penalty_alpha", 0.20)
        )
        self.terminal_recent_process_clip = max(
            float(training_config.get("terminal_recent_process_clip", 0.05)),
            0.0,
        )
        self.stop_quality_bonus = float(
            training_config.get("stop_quality_bonus", 0.75)
        )
        self.fail_progress_bonus = float(
            training_config.get("fail_progress_bonus", 0.3)
        )
        self.early_stop_penalty_coef = float(
            training_config.get("early_stop_penalty_coef", 0.27)
        )
        self.early_stop_penalty_cap = max(
            float(training_config.get("early_stop_penalty_cap", 0.25)),
            0.0,
        )
        self.quality_threshold = float(training_config.get("quality_threshold", -0.20))
        self.promise_quality_margin = max(
            float(training_config.get("promise_quality_margin", 0.03)),
            0.0,
        )
        self.promise_bonus_alpha = max(
            float(training_config.get("promise_bonus_alpha", 0.06)),
            0.0,
        )
        self.promise_bonus_cap = max(
            float(training_config.get("promise_bonus_cap", 0.04)),
            0.0,
        )
        self.consistency_bonus_alpha = max(
            float(training_config.get("consistency_bonus_alpha", 0.05)),
            0.0,
        )
        self.consistency_penalty_alpha = max(
            float(training_config.get("consistency_penalty_alpha", 0.06)),
            0.0,
        )
        self.consistency_deadband = max(
            float(training_config.get("consistency_deadband", 0.01)),
            0.0,
        )

        self.max_num_agents = self.config["agent"]["max_num_agents"]
        self.next_num_agents = self.config["agent"]["next_num_agents"]
        self.max_path = self.config["agent"]["max_path"]
        self.threshold = self.config["agent"]["threshold"]
        self.llm_prior = self.config["llm"]["prior"]
        self.llm_prior_redistribution = self.config["llm"]["prior_redistribution"]
        self.redistribution_weight = self.config["llm"]["redistribution_weight"]
        self.verified_progress_termination_mask_enabled = bool(
            training_config.get(
                "verified_progress_termination_mask_enabled", False
            )
        )
        self.verified_progress_requested_siblings = max(
            int(training_config.get("verified_progress_requested_siblings", 4)),
            1,
        )

    def _load_agent_call_judge_prompt_template(self):
        prompt_file = getattr(self, "agent_call_judge_prompt_file", "")
        if not prompt_file:
            return None
        if not os.path.exists(prompt_file):
            logger.warning(
                "Agent-call judge prompt file does not exist; using built-in prompt: %s",
                prompt_file,
            )
            return None
        try:
            with open(prompt_file, "r", encoding="utf-8") as f:
                return f.read()
        except OSError as exc:
            logger.warning(
                "Agent-call judge prompt file could not be read; using built-in prompt: %s",
                exc,
            )
            return None

    def _print_judge_process_reward_config(self):
        if self.canonical_positive_monotonic_online_enabled:
            if not online_candidate_contract_is_valid(
                self.agent_call_judge_requested_candidate_name,
                self.agent_call_judge_resolved_candidate_name,
                self.agent_call_judge_reward_mapping_version,
            ):
                raise RuntimeError(
                    "Canonical Positive Monotonic candidate resolution mismatch"
                )
            lines = [
                "=== CANONICAL POSITIVE MONOTONIC PPO CONFIG ===",
                (
                    "requested candidate: "
                    f"{self.agent_call_judge_requested_candidate_name}"
                ),
                (
                    "resolved candidate: "
                    f"{self.agent_call_judge_resolved_candidate_name}"
                ),
                f"mapping: {self.agent_call_judge_reward_mapping_version}",
                (
                    "Builder/Edge Judge model: "
                    f"{self.canonical_positive_monotonic_online_model}"
                ),
                (
                    "Judge pipeline: "
                    + (
                        "action_complete_all_edge_parallel_delta_local_reduce"
                        if self.canonical_positive_monotonic_parallel_delta_enabled
                        else "action_complete_state_chain_shadow_parallel"
                    )
                ),
                (
                    "Delta workers/max tokens: "
                    f"{self.canonical_positive_monotonic_delta_max_workers}"
                    f"/{self.canonical_positive_monotonic_delta_max_tokens}"
                ),
                (
                    "Delta deadline/fallback: "
                    f"{self.canonical_positive_monotonic_delta_primary_hard_timeout_sec}s"
                    f" -> {self.canonical_positive_monotonic_delta_fallback_model}"
                    f"/{self.canonical_positive_monotonic_delta_fallback_hard_timeout_sec}s"
                    + (
                        " ON"
                        if self.canonical_positive_monotonic_delta_fallback_enabled
                        else " OFF"
                    )
                ),
                (
                    "Builder/Edge workers: "
                    f"{self.canonical_positive_monotonic_builder_max_workers}"
                    f"/{self.canonical_positive_monotonic_edge_max_workers}"
                    " (separate pools)"
                ),
                (
                    "Builder/Edge max tokens: "
                    f"{self.canonical_positive_monotonic_builder_max_tokens}"
                    f"/{self.canonical_positive_monotonic_edge_max_tokens}"
                ),
                (
                    "Online Edge shadow: "
                    + (
                        "ON"
                        if self.canonical_positive_monotonic_online_edge_shadow_enabled
                        else "OFF (deferred offline)"
                    )
                ),
                (
                    "process weight: "
                    f"{self.agent_call_judge_reward_weight}"
                ),
                (
                    "path budget: "
                    f"{CANONICAL_POSITIVE_MONOTONIC_PATH_BUDGET}"
                ),
                "negative PPO reward: OFF",
                "Global realtime Judge: OFF",
                f"apply to PPO: {self.agent_call_judge_reward_apply_to_ppo}",
            ]
            print("\n".join(lines), flush=True)
            return
        cfg = self.agent_call_judge_repaired_effective_config
        positive_factor = cfg["positive_scale"] * cfg["global_reward_weight"]
        negative_factor = cfg["negative_scale"] * cfg["global_reward_weight"]
        lines = [
            "=== JUDGE PROCESS REWARD CONFIG ===",
            f"requested candidate: {self.agent_call_judge_requested_candidate_name}",
            f"resolved candidate: {self.agent_call_judge_resolved_candidate_name}",
            f"mapping version: {self.agent_call_judge_reward_mapping_version}",
            f"config hash: {self.agent_call_judge_mapping_config_hash}",
            f"process reward enabled: {self.agent_call_judge_reward_enabled}",
            f"positive scale: {cfg['positive_scale']}",
            f"negative scale: {cfg['negative_scale']}",
            f"global reward weight: {cfg['global_reward_weight']}",
            (
                "Strong reasoning effective max: "
                f"{cfg['strong_reasoning_reward'] * positive_factor:.12g}"
            ),
            (
                "Weak reasoning effective max: "
                f"{cfg['weak_reasoning_reward'] * positive_factor:.12g}"
            ),
            (
                "Strong summarize effective max: "
                f"{cfg['strong_summarize_reward'] * positive_factor:.12g}"
            ),
            (
                "Weak summarize effective max: "
                f"{cfg['weak_summarize_reward'] * positive_factor:.12g}"
            ),
            (
                "Moderate negative effective value: "
                f"{cfg['moderate_negative_reward'] * negative_factor:.12g}"
            ),
            (
                "Severe negative effective value: "
                f"{cfg['severe_negative_reward'] * negative_factor:.12g}"
            ),
            f"positive path budget: {cfg['positive_path_budget']}",
            f"negative path budget: {cfg['negative_path_budget']}",
            f"apply to PPO: {self.agent_call_judge_reward_apply_to_ppo}",
            "direct rewarded actions: reasoning, summarize",
            (
                "direct zero-reward actions: run_python, planning, repair, "
                "conclude, terminate"
            ),
        ]
        print("\n".join(lines), flush=True)

    def _reset_agent_call_judge_reward_probe_file(self):
        if not self.agent_call_judge_reward_probe_enabled:
            return
        try:
            output_dir = os.path.dirname(self.agent_call_judge_reward_probe_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with open(self.agent_call_judge_reward_probe_path, "w", encoding="utf-8"):
                pass
        except Exception as exc:
            logger.debug("Agent-call judge reward probe reset failed: %s", exc)

    def _append_agent_call_judge_probe_payload(self, payload):
        """Append one canonical or legacy-compatible diagnostic JSON record."""
        if (
            not self.agent_call_judge_reward_probe_enabled
            or not isinstance(payload, dict)
        ):
            return
        record = {
            "run_id": self.agent_call_judge_reward_run_id,
            "candidate_name": self.agent_call_judge_resolved_candidate_name,
            "requested_candidate_name": (
                self.agent_call_judge_requested_candidate_name
            ),
            "resolved_candidate_name": (
                self.agent_call_judge_resolved_candidate_name
            ),
            "mapping_version": self.agent_call_judge_reward_mapping_version,
            **payload,
        }
        try:
            output_path = self.agent_call_judge_reward_probe_path
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with self._agent_call_judge_reward_probe_lock:
                with open(output_path, "a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            default=str,
                        )
                        + "\n"
                    )
        except Exception as exc:
            logger.warning("Unified Judge probe write failed: %s", exc)

    def _agent_call_judge_reward_config(self):
        return {
            "agent_call_judge_requested_candidate_name": (
                self.agent_call_judge_requested_candidate_name
            ),
            "agent_call_judge_resolved_candidate_name": (
                self.agent_call_judge_resolved_candidate_name
            ),
            "agent_call_judge_mapping_config_hash": (
                self.agent_call_judge_mapping_config_hash
            ),
            "agent_call_judge_reward_enabled": self.agent_call_judge_reward_enabled,
            "agent_call_judge_reward_apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            "agent_call_judge_reward_mapping_version": self.agent_call_judge_reward_mapping_version,
            "agent_call_judge_reward_weight": self.agent_call_judge_reward_weight,
            "agent_call_judge_reward_no_good_bonus": self.agent_call_judge_reward_no_good_bonus,
            "agent_call_judge_good_bonus": self.agent_call_judge_good_bonus,
            "agent_call_judge_fallback_reward_scale": self.agent_call_judge_fallback_reward_scale,
            "agent_call_judge_reward_clip_min": self.agent_call_judge_reward_clip_min,
            "agent_call_judge_reward_clip_max": self.agent_call_judge_reward_clip_max,
            "agent_call_judge_terminal_judge_reward_enabled": self.agent_call_judge_terminal_judge_reward_enabled,
            "agent_call_judge_process_answer_producing_positive_raw": self.agent_call_judge_process_answer_producing_positive_raw,
            "agent_call_judge_process_verified_progress_positive_raw": self.agent_call_judge_process_verified_progress_positive_raw,
            "agent_call_judge_process_verified_reasoning_positive_raw": self.agent_call_judge_process_verified_reasoning_positive_raw,
            "agent_call_judge_process_verified_conclude_positive_raw": self.agent_call_judge_process_verified_conclude_positive_raw,
            "agent_call_judge_process_verified_summarize_positive_raw": self.agent_call_judge_process_verified_summarize_positive_raw,
            "agent_call_judge_process_verified_reasoning_strong_raw": self.agent_call_judge_process_verified_reasoning_strong_raw,
            "agent_call_judge_process_verified_reasoning_weak_raw": self.agent_call_judge_process_verified_reasoning_weak_raw,
            "agent_call_judge_process_verified_conclude_strong_raw": self.agent_call_judge_process_verified_conclude_strong_raw,
            "agent_call_judge_process_verified_conclude_weak_raw": self.agent_call_judge_process_verified_conclude_weak_raw,
            "agent_call_judge_process_verified_summarize_strong_raw": self.agent_call_judge_process_verified_summarize_strong_raw,
            "agent_call_judge_process_verified_summarize_weak_raw": self.agent_call_judge_process_verified_summarize_weak_raw,
            "agent_call_judge_process_repair_positive_raw": self.agent_call_judge_process_repair_positive_raw,
            "agent_call_judge_process_harmful_negative_raw": self.agent_call_judge_process_harmful_negative_raw,
            "agent_call_judge_process_confidence_threshold": self.agent_call_judge_process_confidence_threshold,
            "agent_call_judge_process_strong_confidence_threshold": self.agent_call_judge_process_strong_confidence_threshold,
            "agent_call_judge_process_weak_confidence_threshold": self.agent_call_judge_process_weak_confidence_threshold,
            "agent_call_judge_process_require_grounded": self.agent_call_judge_process_require_grounded,
            "agent_call_judge_process_require_no_major_risk": self.agent_call_judge_process_require_no_major_risk,
            "agent_call_judge_process_require_state_non_decrease": self.agent_call_judge_process_require_state_non_decrease,
            "agent_call_judge_process_state_decrease_margin": self.agent_call_judge_process_state_decrease_margin,
            "agent_call_judge_process_max_positive_step_idx": self.agent_call_judge_process_max_positive_step_idx,
            "agent_call_judge_process_state_delta_strong_margin": self.agent_call_judge_process_state_delta_strong_margin,
            "agent_call_judge_process_state_delta_weak_margin": self.agent_call_judge_process_state_delta_weak_margin,
            "agent_call_judge_process_step_decay_start": self.agent_call_judge_process_step_decay_start,
            "agent_call_judge_process_step4_multiplier": self.agent_call_judge_process_step4_multiplier,
            "agent_call_judge_process_positive_path_budget_raw": self.agent_call_judge_process_positive_path_budget_raw,
            **self.agent_call_judge_repaired_process,
            "agent_call_judge_process_initial_weak_enabled": self.agent_call_judge_process_initial_weak_enabled,
            "agent_call_judge_process_initial_reasoning_weak_raw": self.agent_call_judge_process_initial_reasoning_weak_raw,
            "agent_call_judge_process_initial_summarize_weak_raw": self.agent_call_judge_process_initial_summarize_weak_raw,
            "agent_call_judge_process_initial_conclude_weak_raw": self.agent_call_judge_process_initial_conclude_weak_raw,
            "agent_call_judge_process_initial_confidence_threshold": self.agent_call_judge_process_initial_confidence_threshold,
            "agent_call_judge_process_initial_step_scope": self.agent_call_judge_process_initial_step_scope,
            "agent_call_judge_process_conclude_fallback_enabled": self.agent_call_judge_process_conclude_fallback_enabled,
            "agent_call_judge_process_conclude_once_per_path": self.agent_call_judge_process_conclude_once_per_path,
            "agent_call_judge_process_conclude_requires_no_prior_positive": self.agent_call_judge_process_conclude_requires_no_prior_positive,
            "agent_call_judge_process_conclude_max_full_step_idx": self.agent_call_judge_process_conclude_max_full_step_idx,
            "agent_call_judge_process_conclude_step3_multiplier": self.agent_call_judge_process_conclude_step3_multiplier,
            "agent_call_judge_process_conclude_disable_after_step_idx": self.agent_call_judge_process_conclude_disable_after_step_idx,
            "agent_call_judge_process_answer_actions": self.agent_call_judge_process_answer_actions,
            "agent_call_judge_process_planning_like_actions": self.agent_call_judge_process_planning_like_actions,
            "agent_call_judge_stop_quality_aware_confidence_threshold": self.agent_call_judge_stop_quality_aware_confidence_threshold,
            "agent_call_judge_stop_quality_aware_local_clip_min": self.agent_call_judge_stop_quality_aware_local_clip_min,
            "agent_call_judge_stop_quality_aware_local_clip_max": self.agent_call_judge_stop_quality_aware_local_clip_max,
            "agent_call_judge_stop_quality_aware_early_bad_terminate_penalty_raw": self.agent_call_judge_stop_quality_aware_early_bad_terminate_penalty_raw,
            "agent_call_judge_stop_quality_aware_early_low_quality_conclude_penalty_raw": self.agent_call_judge_stop_quality_aware_early_low_quality_conclude_penalty_raw,
            "agent_call_judge_stop_quality_aware_high_quality_conclude_bonus_raw": self.agent_call_judge_stop_quality_aware_high_quality_conclude_bonus_raw,
            "agent_call_judge_stop_quality_aware_high_quality_nonterminal_bonus_raw": self.agent_call_judge_stop_quality_aware_high_quality_nonterminal_bonus_raw,
            "agent_call_judge_stop_quality_aware_late_low_quality_conclude_penalty_raw": self.agent_call_judge_stop_quality_aware_late_low_quality_conclude_penalty_raw,
            "agent_call_judge_stop_quality_aware_mid_bad_terminate_penalty_raw": self.agent_call_judge_stop_quality_aware_mid_bad_terminate_penalty_raw,
            "agent_call_judge_stop_quality_aware_mid_low_quality_conclude_penalty_raw": self.agent_call_judge_stop_quality_aware_mid_low_quality_conclude_penalty_raw,
            "agent_call_judge_stop_quality_aware_modify_planning_pos_scale": self.agent_call_judge_stop_quality_aware_modify_planning_pos_scale,
            "agent_call_judge_stop_quality_aware_no_prior_answer_terminate_penalty_raw": self.agent_call_judge_stop_quality_aware_no_prior_answer_terminate_penalty_raw,
            "agent_call_judge_stop_quality_aware_nonterminal_bad_neg_raw": self.agent_call_judge_stop_quality_aware_nonterminal_bad_neg_raw,
            "agent_call_judge_stop_quality_aware_nonterminal_confidence_threshold": self.agent_call_judge_stop_quality_aware_nonterminal_confidence_threshold,
            "agent_call_judge_stop_quality_aware_nonterminal_max_bonus_step_idx": self.agent_call_judge_stop_quality_aware_nonterminal_max_bonus_step_idx,
            "agent_call_judge_stop_quality_aware_nonterminal_medium_pos_raw": self.agent_call_judge_stop_quality_aware_nonterminal_medium_pos_raw,
            "agent_call_judge_stop_quality_aware_nonterminal_pos_scale": self.agent_call_judge_stop_quality_aware_nonterminal_pos_scale,
            "agent_call_judge_stop_quality_aware_uncertain_conclude_raw": self.agent_call_judge_stop_quality_aware_uncertain_conclude_raw,
            "agent_call_judge_stop_quality_aware_uncertain_late_terminate_raw": self.agent_call_judge_stop_quality_aware_uncertain_late_terminate_raw,
            "agent_call_judge_stop_quality_aware_valid_late_terminate_raw": self.agent_call_judge_stop_quality_aware_valid_late_terminate_raw,
            "agent_call_judge_gated_conflict_scale": self.agent_call_judge_gated_conflict_scale,
            "agent_call_judge_gated_neutral_scale": self.agent_call_judge_gated_neutral_scale,
            "agent_call_judge_gated_finalization_neg_scale": self.agent_call_judge_gated_finalization_neg_scale,
            "agent_call_judge_gated_low_confidence_scale": self.agent_call_judge_gated_low_confidence_scale,
            "agent_call_judge_reward_exclude_timeout": self.agent_call_judge_reward_exclude_timeout,
            "agent_call_judge_reward_exclude_api_error": self.agent_call_judge_reward_exclude_api_error,
            "agent_call_judge_reward_exclude_provider_wrong_content": self.agent_call_judge_reward_exclude_provider_wrong_content,
            "agent_call_judge_reward_exclude_fallback_failed": self.agent_call_judge_reward_exclude_fallback_failed,
            "agent_call_judge_path_process_adv_enabled": self.agent_call_judge_path_process_adv_enabled,
            "agent_call_judge_path_process_adv_mode": self.agent_call_judge_path_process_adv_mode,
            "agent_call_judge_path_process_adv_weight": self.agent_call_judge_path_process_adv_weight,
            "agent_call_judge_path_process_adv_score_norm": self.agent_call_judge_path_process_adv_score_norm,
            "agent_call_judge_path_process_adv_clip": self.agent_call_judge_path_process_adv_clip,
            "agent_call_judge_path_process_adv_apply_negative": self.agent_call_judge_path_process_adv_apply_negative,
            "agent_call_judge_path_process_adv_min_sibling_paths": self.agent_call_judge_path_process_adv_min_sibling_paths,
            "agent_call_judge_path_process_adv_eps": self.agent_call_judge_path_process_adv_eps,
            "agent_call_judge_path_process_adv_distribute_over_steps": self.agent_call_judge_path_process_adv_distribute_over_steps,
            "agent_call_judge_path_process_adv_initial_reasoning_multiplier": self.agent_call_judge_path_process_adv_initial_reasoning_multiplier,
            "agent_call_judge_path_process_adv_initial_summarize_multiplier": self.agent_call_judge_path_process_adv_initial_summarize_multiplier,
            "agent_call_judge_path_process_adv_weak_reasoning_multiplier": self.agent_call_judge_path_process_adv_weak_reasoning_multiplier,
            "agent_call_judge_path_process_adv_weak_summarize_multiplier": self.agent_call_judge_path_process_adv_weak_summarize_multiplier,
            "agent_call_judge_path_process_adv_reasoning_strong_multiplier": self.agent_call_judge_path_process_adv_reasoning_strong_multiplier,
            "agent_call_judge_path_process_adv_summarize_strong_multiplier": self.agent_call_judge_path_process_adv_summarize_strong_multiplier,
            "agent_call_judge_path_process_adv_answer_high_multiplier": self.agent_call_judge_path_process_adv_answer_high_multiplier,
            "agent_call_judge_path_process_adv_conclude_fallback_multiplier": self.agent_call_judge_path_process_adv_conclude_fallback_multiplier,
            "agent_call_judge_path_process_adv_outcome_gate_enabled": self.agent_call_judge_path_process_adv_outcome_gate_enabled,
            "agent_call_judge_path_process_adv_require_positive_final_reward": self.agent_call_judge_path_process_adv_require_positive_final_reward,
            "agent_call_judge_early_stop_prior_enabled": self.agent_call_judge_early_stop_prior_enabled,
            "agent_call_judge_early_stop_prior_candidate_name": self.agent_call_judge_early_stop_prior_candidate_name,
            "agent_call_judge_early_stop_prior_penalty": self.agent_call_judge_early_stop_prior_penalty,
            "agent_call_judge_early_stop_prior_apply_step_idx": self.agent_call_judge_early_stop_prior_apply_step_idx,
            "agent_call_judge_early_stop_prior_max_step_idx": self.agent_call_judge_early_stop_prior_max_step_idx,
            "agent_call_judge_early_stop_prior_only_len1_path": self.agent_call_judge_early_stop_prior_only_len1_path,
            "agent_call_judge_early_stop_prior_max_path_len": self.agent_call_judge_early_stop_prior_max_path_len,
            "agent_call_judge_early_stop_prior_require_no_answer_evidence": self.agent_call_judge_early_stop_prior_require_no_answer_evidence,
            "agent_call_judge_early_stop_prior_require_no_process_evidence": self.agent_call_judge_early_stop_prior_require_no_process_evidence,
            "agent_call_judge_early_stop_prior_apply_to_advantage": self.agent_call_judge_early_stop_prior_apply_to_advantage,
            "agent_call_judge_early_stop_prior_apply_after_advantage_norm": self.agent_call_judge_early_stop_prior_apply_after_advantage_norm,
            "agent_call_judge_early_stop_prior_apply_to_action": self.agent_call_judge_early_stop_prior_apply_to_action,
            "agent_call_judge_early_stop_prior_hard_mask": self.agent_call_judge_early_stop_prior_hard_mask,
            "agent_call_judge_success_onset_bonus_enabled": self.agent_call_judge_success_onset_bonus_enabled,
            "agent_call_judge_success_onset_candidate_name": self.agent_call_judge_success_onset_candidate_name,
            "agent_call_judge_success_onset_require_final_correct": self.agent_call_judge_success_onset_require_final_correct,
            "agent_call_judge_success_onset_bonus": self.agent_call_judge_success_onset_bonus,
            "agent_call_judge_success_onset_apply_after_advantage_norm": self.agent_call_judge_success_onset_apply_after_advantage_norm,
            "agent_call_judge_success_onset_once_per_path": self.agent_call_judge_success_onset_once_per_path,
            "agent_call_judge_success_onset_max_step_idx": self.agent_call_judge_success_onset_max_step_idx,
            "agent_call_judge_success_onset_apply_negative": self.agent_call_judge_success_onset_apply_negative,
            "agent_call_judge_success_onset_reasoning_multiplier": self.agent_call_judge_success_onset_reasoning_multiplier,
            "agent_call_judge_success_onset_summarize_multiplier": self.agent_call_judge_success_onset_summarize_multiplier,
            "agent_call_judge_success_onset_python_multiplier": self.agent_call_judge_success_onset_python_multiplier,
            "agent_call_judge_success_onset_conclude_multiplier": self.agent_call_judge_success_onset_conclude_multiplier,
            "agent_call_judge_success_onset_step0_conclude_rebalance_enabled": self.agent_call_judge_success_onset_step0_conclude_rebalance_enabled,
            "agent_call_judge_success_onset_step0_conclude_multiplier": self.agent_call_judge_success_onset_step0_conclude_multiplier,
            "agent_call_judge_success_onset_exclude_terminal": self.agent_call_judge_success_onset_exclude_terminal,
            "agent_call_judge_success_onset_exclude_planning_like": self.agent_call_judge_success_onset_exclude_planning_like,
            **self.agent_call_judge_success_support,
            **self.agent_call_judge_mixed_core_residual,
            **self.agent_call_judge_preanswer_support,
        }

    def _empty_agent_call_judge_task_stats(self):
        return {
            "eligible": 0,
            "submitted": 0,
            "skipped": 0,
            "duplicate_submit": 0,
            "eval_record_written": 0,
            "eval_record_skipped": 0,
            "eval_record_duplicate_skipped": 0,
            "eval_record_write_error": 0,
            "action_complete_submitted": 0,
            "action_complete_fallback_submit": 0,
            "step_ref_registered": 0,
            "result_propagated_refs": 0,
            "path_finalize_submit_wall_secs": [],
            "action_complete_submit_wall_secs": [],
            "canonicalize_wall_secs": [],
            "runtime_path_retag_wall_secs": [],
        }

    def _resolve_agent_call_judge_async_mode(self, raw_mode):
        raw_mode = str(raw_mode or "action_complete").strip().lower()
        # "action" is kept as a legacy config alias, but resolves to the new
        # strict per-completed-agent-step async mode in probes and summaries.
        aliases = {
            "action": "action_complete",
            "strict_action_complete": "action_complete",
        }
        resolved = aliases.get(raw_mode, raw_mode)
        if resolved not in ("none", "collect", "path_finalize", "action_complete"):
            return "action_complete"
        return resolved

    def _record_agent_call_judge_task_timing(self, task_id, name, value):
        try:
            value = self._to_float(value, 0.0)
            if value < 0:
                value = 0.0
            with self._agent_call_judge_pending_lock:
                stats = self.agent_call_judge_task_stats[task_id]
                stats.setdefault(name, []).append(value)
        except Exception as exc:
            logger.warning("Agent-call judge timing probe failed: %s", exc)

    def _summarize_timing_values(self, values):
        try:
            clean_values = [
                self._to_float(value, 0.0)
                for value in (values or [])
                if value is not None
            ]
            if not clean_values:
                return 0.0, 0.0, 0.0
            return (
                sum(clean_values),
                sum(clean_values) / len(clean_values),
                max(clean_values),
            )
        except Exception:
            return 0.0, 0.0, 0.0

    def shutdown_agent_call_judge_executor(self):
        canonical_runtime = getattr(
            self, "canonical_positive_monotonic_online", None
        )
        if canonical_runtime is not None and hasattr(
            canonical_runtime, "shutdown"
        ):
            try:
                canonical_runtime.shutdown()
            except Exception as exc:
                logger.warning("canonical Delta request shutdown failed: %s", exc)
        executors = [
            (
                "canonical Delta",
                getattr(
                    self,
                    "canonical_positive_monotonic_delta_executor",
                    None,
                ),
            ),
            (
                "canonical Builder",
                getattr(
                    self,
                    "canonical_positive_monotonic_builder_executor",
                    None,
                ),
            ),
            (
                "canonical Edge",
                getattr(
                    self,
                    "canonical_positive_monotonic_edge_executor",
                    None,
                ),
            ),
            (
                "agent-call/Edge",
                getattr(self, "agent_call_judge_executor", None),
            ),
        ]
        self.canonical_positive_monotonic_builder_executor = None
        self.canonical_positive_monotonic_edge_executor = None
        self.canonical_positive_monotonic_delta_executor = None
        self.agent_call_judge_executor = None
        for label, executor in executors:
            if executor is None:
                continue
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)
            except Exception as exc:
                logger.warning("%s executor shutdown failed: %s", label, exc)

    def _refresh_persona_embedding(self):
        try:
            personas_data = self._load_personas()
            self._refresh_persona_action_map(personas_data)
            persona_map = {}
            for persona in personas_data:
                role = persona.get("role") or persona.get("name") or "Unknown"
                desc = (
                    persona.get("description")
                    or persona.get("prompt")
                    or persona.get("role_prompt")
                    or ""
                )
                actions = persona.get("actions", [])
                if actions:
                    desc = f"{desc} Actions: {', '.join(actions)}".strip()
                persona_map[role] = f"Role: {role}. Capabilities: {desc}"

            role_texts = []
            for role_name in self.agent_role_list:
                text = persona_map.get(
                    role_name,
                    f"Role: {role_name}. No description available.",
                )
                role_texts.append(text)

            embeddings = []
            if role_texts and hasattr(self.state_representation, "encode_text_batch"):
                with torch.no_grad():
                    batch = self.state_representation.encode_text_batch(role_texts)
                if batch is not None:
                    embeddings = [row.unsqueeze(0).detach().cpu() for row in batch]
            else:
                for text in role_texts:
                    with torch.no_grad():
                        vec, _ = self.state_representation(
                            [{"role": "system", "content": text}]
                        )
                    embeddings.append(vec.detach().cpu())

            if embeddings:
                self.persona_embedding_matrix = torch.cat(embeddings, dim=0).to(
                    self.device
                )
            elif self.persona_embedding_matrix is None:
                self.persona_embedding_matrix = torch.zeros(
                    (len(self.agent_role_list), self.state_representation.dim),
                    device=self.device,
                )
        except Exception as exc:
            logger.error("Failed to refresh persona embedding: %s", exc)
            if self.persona_embedding_matrix is None:
                self.persona_embedding_matrix = torch.zeros(
                    (len(self.agent_role_list), self.state_representation.dim),
                    device=self.device,
                )

    def _load_personas(self):
        if self.persona_optimizer is not None:
            return self.persona_optimizer.load_personas()
        if not os.path.exists(self.personas_path):
            logger.warning("Persona file not found: %s", self.personas_path)
            return []

        personas_data = []
        try:
            with open(self.personas_path, "r", encoding="utf-8") as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    try:
                        personas_data.append(json.loads(line))
                    except json.decoder.JSONDecodeError as exc:
                        logger.warning(
                            "Skipping invalid persona JSON at %s:%s (%s)",
                            self.personas_path,
                            line_number,
                            exc,
                        )
        except OSError as exc:
            logger.error("Failed to read persona file %s: %s", self.personas_path, exc)
        return personas_data

    def _metadata_text(self, value):
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() in ("none", "null"):
            return None
        return text

    def _extract_action_name(self, value):
        if isinstance(value, dict):
            value = value.get("action")
        return self._metadata_text(value)

    def _normalize_action_list(self, actions):
        if actions is None:
            return []
        if isinstance(actions, str):
            action = self._metadata_text(actions)
            return [action] if action else []
        if not isinstance(actions, (list, tuple, set)):
            return []
        normalized = []
        for action in actions:
            action_name = self._metadata_text(action)
            if action_name:
                normalized.append(action_name)
        return normalized

    def _refresh_persona_action_map(self, personas_data):
        action_map = {}
        for persona in personas_data if isinstance(personas_data, list) else []:
            if not isinstance(persona, dict):
                continue
            role = self._metadata_text(persona.get("role") or persona.get("name"))
            if not role:
                continue
            action_map[role] = self._normalize_action_list(persona.get("actions"))
        self.persona_action_map = action_map
        return action_map

    def _get_runtime_agent_by_action_index(self, action_idx):
        try:
            index = int(action_idx)
        except (TypeError, ValueError):
            return None
        getter = getattr(self.agent_graph, "get_agent_from_index", None)
        return getter(index) if callable(getter) else None

    def _get_runtime_agent_by_role(self, role):
        role = self._metadata_text(role)
        if not role:
            return None
        getter = getattr(self.agent_graph, "get_agent_from_role", None)
        return getter(role) if callable(getter) else None

    def _get_agent_for_step(self, step, agent=None):
        if agent is not None:
            return agent
        if not isinstance(step, dict):
            return None
        runtime_agent = self._get_runtime_agent_by_action_index(step.get("action_index"))
        if runtime_agent is not None:
            return runtime_agent
        return self._get_runtime_agent_by_role(
            step.get("executed_agent_role") or step.get("action")
        )

    def _get_agent_actions(self, agent=None, role=None):
        actions = self._normalize_action_list(getattr(agent, "actions", None))
        if actions:
            return actions

        role = self._metadata_text(role or getattr(agent, "role", None))
        if role:
            cached_actions = getattr(self, "persona_action_map", {}).get(role)
            if cached_actions is not None:
                return list(cached_actions)

            runtime_agent = self._get_runtime_agent_by_role(role)
            actions = self._normalize_action_list(getattr(runtime_agent, "actions", None))
            if actions:
                return actions

            personas_data = self._load_personas()
            action_map = self._refresh_persona_action_map(personas_data)
            return list(action_map.get(role, []))
        return []

    def _known_action_names(self):
        known_actions = set(
            self._normalize_action_list(getattr(self.action_graph, "actions_collection", []))
        )
        for actions in getattr(self, "persona_action_map", {}).values():
            known_actions.update(self._normalize_action_list(actions))
        return known_actions

    def _looks_like_action_name(self, action_name):
        action_name = self._metadata_text(action_name)
        if not action_name:
            return False
        if action_name in set(self.agent_role_list):
            return False
        known_actions = self._known_action_names()
        return action_name in known_actions or "_" in action_name or action_name.islower()

    def _get_safe_executed_action_name(self, step, agent=None, workflow_action=None):
        step = step if isinstance(step, dict) else {}
        workflow_action_name = self._extract_action_name(workflow_action)
        current_action_name = self._extract_action_name(step.get("executed_action_name"))
        current_source = self._metadata_text(step.get("executed_action_name_source"))
        current_inferred = bool(step.get("executed_action_name_inferred", False))

        if current_action_name and not current_inferred:
            return current_action_name, "original", False

        resolved_agent = self._get_agent_for_step(step, agent=agent)
        role = (
            self._metadata_text(getattr(resolved_agent, "role", None))
            or self._metadata_text(step.get("executed_agent_role"))
            or self._metadata_text(step.get("action"))
        )
        agent_actions = self._get_agent_actions(resolved_agent, role=role)

        if workflow_action_name:
            if workflow_action_name in agent_actions:
                return workflow_action_name, "agent_actions", True
            return workflow_action_name, "workflow", True

        if current_action_name:
            return current_action_name, current_source or "original", current_inferred

        if agent_actions:
            runtime_action = self._extract_action_name(step.get("action"))
            if len(agent_actions) > 1 and runtime_action in agent_actions:
                return runtime_action, "agent_actions", True
            return agent_actions[0], "agent_actions", True

        step_action_name = self._extract_action_name(step.get("action"))
        if step_action_name and self._looks_like_action_name(step_action_name):
            return step_action_name, "fallback_action", True
        if step_action_name:
            return step_action_name, "fallback_action", True

        return "unknown_action", "unknown", True

    def _normalize_step_execution_metadata(self, step, agent=None, workflow_action=None):
        if not isinstance(step, dict):
            return step
        if "raw_executed_action_name" not in step:
            step["raw_executed_action_name"] = step.get("executed_action_name")
        action_name, source, inferred = self._get_safe_executed_action_name(
            step,
            agent=agent,
            workflow_action=workflow_action,
        )
        step["executed_action_name"] = action_name
        step["executed_action_name_source"] = source
        step["executed_action_name_inferred"] = bool(inferred)
        return step

    def get_state_vector_only(self, global_info):
        state_vec, rew, messages = self.get_state_representation(global_info)
        return state_vec.to(self.device), rew, messages

    def logarithmic_cost(self, step):
        scale = self.config["cost"]["scale"]
        growth_rate = self.config["cost"]["growth_rate"]
        normalized_step = (step + 1) / (self.max_step_num + 1)
        numerator = math.log(1 + growth_rate * normalized_step)
        denominator = math.log(1 + growth_rate)
        ratio = numerator / denominator
        step_cost = scale * (1 - ratio if self.config["cost"]["inverse"] else ratio)
        return torch.tensor(step_cost, device="cpu")

    def _to_float(self, value, default=0.0):
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return float(default)
            value = value.detach().cpu().item()
        try:
            value = float(value)
        except (TypeError, ValueError):
            return float(default)
        return float(value) if math.isfinite(value) else float(default)

    def _estimate_state_quality(self, reward_signal):
        raw_quality = self._to_float(reward_signal, default=0.0)
        return float(max(-1.0, min(1.0, math.tanh(raw_quality / 5.0))))

    def _get_quality_margin_components(self, state_quality):
        state_quality = self._to_float(state_quality, default=0.0)
        quality_margin = state_quality - self.quality_threshold
        return {
            "quality_margin": quality_margin,
            "positive_margin": max(quality_margin, 0.0),
            "negative_margin": max(-quality_margin, 0.0),
        }

    def _get_prev_state_quality(self, trajectory):
        if not trajectory:
            return 0.0
        return self._to_float(trajectory[-1].get("state_quality"), default=0.0)

    def _get_best_state_quality(self, trajectory):
        if not trajectory:
            return 0.0
        return max(
            self._to_float(step.get("state_quality"), default=0.0)
            for step in trajectory
        )

    def _get_no_improve_steps(self, trajectory):
        if not trajectory:
            return 0
        cached = trajectory[-1].get("no_improve_steps")
        if cached is not None:
            return max(int(self._to_float(cached, default=0.0)), 0)
        no_improve_steps = 0
        for step in trajectory:
            delta = step.get("delta", step.get("improvement", step.get("progress")))
            no_improve_steps = 0 if self._to_float(delta) > 0 else no_improve_steps + 1
        return no_improve_steps

    def _get_agent_factor_adjustment(self, action_idx, raw_step_cost):
        return 0.25 * raw_step_cost * self.agent_reward_factor[action_idx]

    def _get_two_step_consistency_summary(self, trajectory, current_improvement):
        current_improvement = self._to_float(current_improvement)
        prev_improvement = 0.0
        has_prev_step = bool(trajectory)
        if has_prev_step:
            prev_step = trajectory[-1] if isinstance(trajectory[-1], dict) else {}
            prev_improvement = self._to_float(
                prev_step.get("improvement", prev_step.get("delta", 0.0))
            )
        return {
            "prev_improvement": prev_improvement,
            "abs_prev_improvement": abs(prev_improvement),
            "abs_current_improvement": abs(current_improvement),
            "has_prev_step": has_prev_step,
            "is_consistent_positive": (
                has_prev_step
                and prev_improvement > self.consistency_deadband
                and current_improvement > self.consistency_deadband
            ),
            "is_consistent_negative": (
                has_prev_step
                and prev_improvement < -self.consistency_deadband
                and current_improvement < -self.consistency_deadband
            ),
        }

    def _get_promise_progress_logging_fields(self, data):
        data = data if isinstance(data, dict) else {}
        bool_keys = ("has_prev_step", "is_consistent_positive", "is_consistent_negative")
        float_keys = (
            "promise_excess",
            "effective_promise_excess",
            "promise_bonus",
            "prev_improvement",
            "consistency_bonus",
            "consistency_penalty",
        )
        result = {key: self._to_float(data.get(key), 0.0) for key in float_keys}
        result.update({key: bool(data.get(key, False)) for key in bool_keys})
        return result

    def _compose_step_reward(self, action_idx, step_idx, current_quality, trajectory):
        current_quality = self._to_float(current_quality, default=0.0)
        prev_quality = self._get_prev_state_quality(trajectory)
        best_quality_so_far = self._get_best_state_quality(trajectory)
        raw_step_cost = self.logarithmic_cost(step_idx).item()
        raw_delta = current_quality - prev_quality
        delta = 0.0 if abs(raw_delta) < self.progress_deadband else raw_delta
        positive_delta = max(delta, 0.0)
        negative_delta = max(-delta, 0.0)
        local_progress_reward = (
            self.positive_progress_reward_alpha * positive_delta
            - self.negative_progress_penalty_alpha * negative_delta
        )
        raw_best_bonus = current_quality - best_quality_so_far
        best_bonus = max(raw_best_bonus - self.best_bonus_margin, 0.0)
        best_bonus_reward = self.best_bonus_alpha * best_bonus
        promise_excess = current_quality - (
            self.quality_threshold + self.promise_quality_margin
        )
        effective_promise_excess = max(promise_excess, 0.0)
        promise_bonus = min(
            self.promise_bonus_alpha * effective_promise_excess,
            self.promise_bonus_cap,
        )

        consistency = self._get_two_step_consistency_summary(trajectory, delta)
        consistency_bonus = (
            self.consistency_bonus_alpha
            * min(
                consistency["abs_current_improvement"],
                consistency["abs_prev_improvement"],
            )
            if consistency["is_consistent_positive"]
            else 0.0
        )
        consistency_penalty = (
            self.consistency_penalty_alpha
            * min(
                consistency["abs_current_improvement"],
                consistency["abs_prev_improvement"],
            )
            if consistency["is_consistent_negative"]
            else 0.0
        )

        prior_no_improve_steps = self._get_no_improve_steps(trajectory)
        no_improve_steps = 0 if delta > 0.0 else prior_no_improve_steps + 1
        effective_stagnation_steps = max(
            no_improve_steps - self.stagnation_free_steps,
            0,
        )
        stagnation_penalty = min(
            self.stagnation_penalty_coef
            * (effective_stagnation_steps ** self.stagnation_penalty_power),
            self.stagnation_penalty_cap,
        )
        cost_penalty = self.progress_cost_beta * raw_step_cost
        agent_factor_adjustment = self._get_agent_factor_adjustment(
            action_idx,
            raw_step_cost,
        )
        local_process_signal = (
            local_progress_reward
            + best_bonus_reward
            + promise_bonus
            + consistency_bonus
            - consistency_penalty
            - stagnation_penalty
        )
        step_reward = (
            local_process_signal - cost_penalty + agent_factor_adjustment
        )

        result = {
            "state_quality": current_quality,
            "prev_state_quality": prev_quality,
            "best_state_quality_so_far": best_quality_so_far,
            "raw_delta": raw_delta,
            "delta": delta,
            "positive_delta": positive_delta,
            "negative_delta": negative_delta,
            "raw_best_bonus": raw_best_bonus,
            "best_bonus": best_bonus,
            "best_bonus_margin": self.best_bonus_margin,
            "best_bonus_reward": best_bonus_reward,
            "promise_excess": promise_excess,
            "effective_promise_excess": effective_promise_excess,
            "promise_bonus": promise_bonus,
            "local_progress_reward": local_progress_reward,
            "no_improve_steps": no_improve_steps,
            "effective_stagnation_steps": effective_stagnation_steps,
            "stagnation_free_steps": self.stagnation_free_steps,
            "stagnation_penalty_power": self.stagnation_penalty_power,
            "stagnation_penalty": stagnation_penalty,
            "raw_progress": raw_delta,
            "progress_deadband": self.progress_deadband,
            "raw_improvement": raw_delta,
            "improvement": delta,
            "positive_improvement": positive_delta,
            "negative_drop": negative_delta,
            "effective_negative_drop": negative_delta,
            "progress": delta,
            "progress_after_deadband": delta,
            "positive_progress": positive_delta,
            "negative_progress": negative_delta,
            "progress_reward": local_progress_reward,
            "cost_penalty": cost_penalty,
            "agent_factor_adjustment": agent_factor_adjustment,
            "local_process_signal": local_process_signal,
            "step_reward": step_reward,
            "raw_step_cost": raw_step_cost,
        }
        result.update(consistency)
        return result

    def _sigmoid_scalar(self, value):
        value = self._to_float(value)
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-min(value, 60.0)))
        exp_term = math.exp(min(-value, 60.0))
        return 1.0 / (1.0 + exp_term)

    def _get_local_process_signal(self, step_data):
        if not isinstance(step_data, dict):
            return 0.0
        if "local_process_signal" in step_data:
            return self._to_float(step_data.get("local_process_signal"))
        return (
            self._to_float(
                step_data.get("local_progress_reward", step_data.get("progress_reward"))
            )
            + self._to_float(step_data.get("best_bonus_reward"))
            + self._to_float(step_data.get("promise_bonus"))
            + self._to_float(step_data.get("consistency_bonus"))
            - self._to_float(step_data.get("consistency_penalty"))
            - self._to_float(step_data.get("stagnation_penalty"))
        )

    def _get_recent_process_summary(self, trajectory, recent_k):
        recent_k = max(int(self._to_float(recent_k)), 0)
        if not trajectory or recent_k <= 0:
            return {
                "recent_process_mean": 0.0,
                "recent_process_mean_clipped": 0.0,
                "recent_positive_process": 0.0,
                "recent_negative_process": 0.0,
            }
        recent_steps = trajectory[-recent_k:]
        process_values = [
            self._to_float(
                step.get("local_process_signal"),
                default=self._get_local_process_signal(step),
            )
            for step in recent_steps
        ]
        recent_process_mean = sum(process_values) / max(len(process_values), 1)
        clipped = max(
            -self.terminal_recent_process_clip,
            min(recent_process_mean, self.terminal_recent_process_clip),
        )
        return {
            "recent_process_mean": recent_process_mean,
            "recent_process_mean_clipped": clipped,
            "recent_positive_process": max(clipped, 0.0),
            "recent_negative_process": max(-clipped, 0.0),
        }

    def _build_process_signal_defaults(self, local_process_signal):
        gate = self._sigmoid_scalar(0.0)
        local_process_signal = self._to_float(local_process_signal)
        return {
            "path_score_raw": 0.0,
            "path_score_relative": 0.0,
            "confidence_gate": gate,
            "local_process_signal": local_process_signal,
            "calibrated_process_signal": gate * local_process_signal,
            "trajectory_advantage_raw": 0.0,
            "process_advantage_raw": gate * local_process_signal,
            "trajectory_advantage": 0.0,
            "process_advantage": 0.0,
            "final_advantage": 0.0,
        }

    def _ensure_process_signal_fields(self, step_data):
        if not isinstance(step_data, dict):
            return
        local_process_signal = self._get_local_process_signal(step_data)
        defaults = self._build_process_signal_defaults(local_process_signal)
        for key, value in defaults.items():
            step_data.setdefault(key, value)
        step_data["local_process_signal"] = local_process_signal
        step_data["calibrated_process_signal"] = self._to_float(
            step_data.get("calibrated_process_signal"),
            default=self._to_float(step_data.get("confidence_gate"), 0.5)
            * local_process_signal,
        )
        step_data["process_advantage_raw"] = self._to_float(
            step_data.get("process_advantage_raw"),
            default=step_data["calibrated_process_signal"],
        )

    def _compute_task_relative_path_scores(self, task_paths):
        scored_paths = []
        length_denominator = max(float(self.max_path), 1.0)
        for trajectory in task_paths:
            if not trajectory or not trajectory[-1].get("finalized", False):
                continue
            last_step = trajectory[-1]
            path_total_step_reward = sum(
                self._to_float(step.get("step_reward"), default=0.0)
                for step in trajectory
            )
            terminal_final_reward = self._to_float(
                last_step.get("final_reward_after_shaping", last_step.get("reward"))
            )
            normalized_path_length = len(trajectory) / length_denominator
            path_score_raw = (
                self.path_return_weight * path_total_step_reward
                + self.terminal_score_weight * terminal_final_reward
                - self.relative_length_penalty_coef * normalized_path_length
            )
            scored_paths.append(
                {
                    "trajectory": trajectory,
                    "task_id": trajectory[0].get("task_id", last_step.get("task_id")),
                    "path_id": trajectory[0].get("path_id", last_step.get("path_id")),
                    "path_length": len(trajectory),
                    "path_total_step_reward": path_total_step_reward,
                    "terminal_final_reward": terminal_final_reward,
                    "normalized_path_length": normalized_path_length,
                    "final_reward_after_shaping": terminal_final_reward,
                    "path_score_raw": path_score_raw,
                }
            )

        if not scored_paths:
            return []
        raw_scores = [info["path_score_raw"] for info in scored_paths]
        mean_score = sum(raw_scores) / len(raw_scores)
        std_score = math.sqrt(
            max(sum((score - mean_score) ** 2 for score in raw_scores) / len(raw_scores), 0.0)
        )
        for info in scored_paths:
            relative = (
                (info["path_score_raw"] - mean_score) / (std_score + 1e-8)
                if std_score > 1e-8
                else info["path_score_raw"] - mean_score
            )
            info["path_score_relative"] = relative
            info["confidence_gate"] = self._sigmoid_scalar(self.process_gate_beta * relative)
        return scored_paths

    def _calibrate_task_process_signals(self, task_hash, task_paths):
        for trajectory in task_paths:
            for step in trajectory:
                self._ensure_process_signal_fields(step)

        for info in self._compute_task_relative_path_scores(task_paths):
            self._print_probe("relative_path_score", **{k: v for k, v in info.items() if k != "trajectory"})
            for step in info["trajectory"]:
                local_process = self._get_local_process_signal(step)
                calibrated = info["confidence_gate"] * local_process
                step.update(
                    {
                        "path_score_raw": info["path_score_raw"],
                        "path_score_relative": info["path_score_relative"],
                        "path_total_step_reward": info["path_total_step_reward"],
                        "terminal_final_reward": info["terminal_final_reward"],
                        "normalized_path_length": info["normalized_path_length"],
                        "confidence_gate": info["confidence_gate"],
                        "local_process_signal": local_process,
                        "calibrated_process_signal": calibrated,
                        "process_advantage_raw": calibrated,
                    }
                )
                step.setdefault("trajectory_advantage_raw", 0.0)
                step.setdefault("trajectory_advantage", 0.0)
                step.setdefault("process_advantage", 0.0)
                step.setdefault("final_advantage", 0.0)
                self._print_probe(
                    "calibrated_process",
                    task_id=step.get("task_id", task_hash),
                    path_id=self._get_step_canonical_path_id(step, info["path_id"]),
                    canonical_path_id=step.get("canonical_path_id"),
                    original_path_id=step.get("original_path_id"),
                    step_idx=step.get("step_idx"),
                    local_process_signal=local_process,
                    confidence_gate=info["confidence_gate"],
                    calibrated_process_signal=calibrated,
                    path_score_relative=info["path_score_relative"],
                )

    def _compute_execution_cost_penalty(self, action_cost):
        action_cost = self._to_float(action_cost)
        if action_cost <= 0:
            return 0.0
        return self.progress_cost_beta * min(math.log1p(action_cost) / 20.0, 1.0)

    def _compose_terminal_reward(self, raw_reward, step_reward, state_quality, trajectory=None):
        raw_reward = self._to_float(raw_reward)
        step_reward = self._to_float(step_reward)
        state_quality = self._to_float(state_quality)
        margins = self._get_quality_margin_components(state_quality)
        quality_coef = self.stop_quality_bonus if raw_reward > 0 else self.fail_progress_bonus
        quality_bonus = quality_coef * margins["positive_margin"]
        raw_early_stop_penalty = self.early_stop_penalty_coef * margins["negative_margin"]
        early_stop_penalty = min(raw_early_stop_penalty, self.early_stop_penalty_cap)
        recent = self._get_recent_process_summary(trajectory, self.terminal_recent_k)
        process_stop_bonus = self.terminal_recent_bonus_alpha * recent["recent_positive_process"]
        process_stop_penalty = self.terminal_recent_penalty_alpha * recent["recent_negative_process"]
        final_reward = (
            raw_reward
            + step_reward
            + quality_bonus
            + process_stop_bonus
            - early_stop_penalty
            - process_stop_penalty
        )
        return {
            "raw_reward": raw_reward,
            "quality_margin": margins["quality_margin"],
            "positive_margin": margins["positive_margin"],
            "negative_margin": margins["negative_margin"],
            "quality_bonus": quality_bonus,
            "raw_early_stop_penalty": raw_early_stop_penalty,
            "early_stop_penalty": early_stop_penalty,
            "recent_process_mean": recent["recent_process_mean"],
            "recent_process_mean_clipped": recent["recent_process_mean_clipped"],
            "recent_positive_process": recent["recent_positive_process"],
            "recent_negative_process": recent["recent_negative_process"],
            "process_stop_bonus": process_stop_bonus,
            "process_stop_penalty": process_stop_penalty,
            "final_reward_after_shaping": final_reward,
            "is_low_quality_stop": margins["quality_margin"] < 0.0,
        }

    def _task_hash_from_task(self, task):
        task = task if isinstance(task, dict) else {}
        question = task.get("Question", "default_task")
        return hashlib.md5(str(question).encode("utf-8")).hexdigest()[:8]

    def _get_task_hash(self, global_info):
        return self._task_hash_from_task(getattr(global_info, "task", {}))

    def _make_buffer_key(self, task_hash, path_id):
        return f"{task_hash}_{str(path_id)}"

    def _get_buffer_key(self, global_info, path_id):
        return self._make_buffer_key(self._get_task_hash(global_info), path_id)

    def _path_id_to_str(self, path_id):
        return None if path_id is None else str(path_id)

    def _register_runtime_path_id(self, task_hash, runtime_path_id):
        runtime_path_id = str(runtime_path_id)
        self._allocated_runtime_path_ids[task_hash].add(runtime_path_id)
        try:
            numeric_id = int(runtime_path_id)
        except (TypeError, ValueError):
            return runtime_path_id
        if str(numeric_id) == runtime_path_id:
            self._runtime_path_uid_counter[task_hash] = max(
                int(self._runtime_path_uid_counter[task_hash]),
                numeric_id + 1,
            )
        return runtime_path_id

    def _allocate_runtime_path_id(self, task_hash):
        counter = int(self._runtime_path_uid_counter[task_hash])
        while True:
            runtime_path_id = str(counter)
            counter += 1
            self._runtime_path_uid_counter[task_hash] = counter
            key = self._make_buffer_key(task_hash, runtime_path_id)
            if (
                runtime_path_id not in self._allocated_runtime_path_ids[task_hash]
                and key not in self.trajectory_buffer
            ):
                return self._register_runtime_path_id(task_hash, runtime_path_id)

    def _next_runtime_fork_event_id(self, task_hash, parent_path_id):
        event_index = int(self._runtime_fork_event_counter[task_hash])
        self._runtime_fork_event_counter[task_hash] = event_index + 1
        return f"{task_hash}:{str(parent_path_id)}:{event_index}"

    def _next_agent_call_judge_step_uid(self, task_hash):
        event_index = int(self._agent_call_judge_step_uid_counter[task_hash])
        self._agent_call_judge_step_uid_counter[task_hash] = event_index + 1
        return f"{task_hash}:{event_index}"

    def _ensure_agent_call_judge_step_uid(
        self,
        step,
        task_hash,
        runtime_path_id=None,
        step_idx=None,
    ):
        if not isinstance(step, dict):
            return None
        step_uid = self._get_step_uid(step)
        if step_uid in (None, ""):
            step_uid = self._next_agent_call_judge_step_uid(task_hash)
        step["step_uid"] = str(step_uid)
        step["agent_call_judge_step_uid"] = str(step_uid)
        step.setdefault("agent_call_judge_origin_step_uid", str(step_uid))
        if runtime_path_id is not None:
            step.setdefault("runtime_path_id", str(runtime_path_id))
        if step_idx is not None:
            step.setdefault("step_idx", step_idx)
        return str(step_uid)

    def _set_step_runtime_path_metadata(
        self,
        step,
        runtime_path_id,
        *,
        original_path_id=None,
        lineage_path_id=None,
        parent_path_id=None,
    ):
        if not isinstance(step, dict):
            return step
        runtime_path_id = str(runtime_path_id)
        previous_path_id = self._path_id_to_str(step.get("path_id"))
        step["path_id"] = runtime_path_id
        step["runtime_path_id"] = runtime_path_id
        if original_path_id is not None:
            step["original_path_id"] = str(original_path_id)
        elif previous_path_id is not None and previous_path_id != runtime_path_id:
            step.setdefault("original_path_id", previous_path_id)
        if lineage_path_id is not None:
            step["lineage_path_id"] = str(lineage_path_id)
        if parent_path_id is not None:
            step["parent_path_id"] = str(parent_path_id)
        return step

    def _sync_global_runtime_path_metadata(
        self,
        global_info,
        runtime_path_id,
        *,
        original_path_id=None,
        lineage_path_id=None,
        parent_path_id=None,
    ):
        runtime_path_id = str(runtime_path_id)
        workflow = getattr(global_info, "workflow", None)
        for obj in (global_info, workflow):
            if obj is None:
                continue
            self._set_path_attr(obj, "path_id", runtime_path_id)
            self._set_path_attr(obj, "runtime_path_id", runtime_path_id)
            if original_path_id is not None:
                self._set_path_attr(obj, "original_path_id", str(original_path_id))
            if lineage_path_id is not None:
                self._set_path_attr(obj, "lineage_path_id", str(lineage_path_id))
            if parent_path_id is not None:
                self._set_path_attr(obj, "parent_path_id", str(parent_path_id))

    def _copy_trajectory_history_for_runtime_path(
        self,
        history,
        runtime_path_id,
        *,
        original_path_id=None,
        lineage_path_id=None,
        parent_path_id=None,
    ):
        copied = self._copy_trajectory_history(history)
        retagged = [
            self._set_step_runtime_path_metadata(
                step,
                runtime_path_id,
                original_path_id=original_path_id,
                lineage_path_id=lineage_path_id,
                parent_path_id=parent_path_id,
            )
            for step in copied
        ]
        return retagged

    def _store_new_trajectory_buffer(
        self,
        global_info,
        runtime_path_id,
        history,
        *,
        original_path_id=None,
        lineage_path_id=None,
        parent_path_id=None,
    ):
        task_hash = self._get_task_hash(global_info)
        runtime_path_id = self._register_runtime_path_id(task_hash, runtime_path_id)
        history = history if isinstance(history, list) else []
        while True:
            key = self._make_buffer_key(task_hash, runtime_path_id)
            if key not in self.trajectory_buffer:
                self.trajectory_buffer[key] = history
                return runtime_path_id, key, history
            logger.warning(
                "Runtime path buffer key collision for %s. Allocating a new runtime path id.",
                key,
            )
            runtime_path_id = self._allocate_runtime_path_id(task_hash)
            history = self._copy_trajectory_history_for_runtime_path(
                history,
                runtime_path_id,
                original_path_id=original_path_id,
                lineage_path_id=lineage_path_id,
                parent_path_id=parent_path_id,
            )

    def get_initial_runtime_path_id(self, task, index, default=None):
        task_hash = self._task_hash_from_task(task)
        path_ids = self._initial_runtime_path_ids.get(task_hash, [])
        try:
            return str(path_ids[int(index)])
        except (TypeError, ValueError, IndexError):
            return str(default if default is not None else index)

    def consume_fork_runtime_path_id(self, global_info, parent_path_id, branch_index):
        task_hash = self._get_task_hash(global_info)
        parent_path_id = str(parent_path_id)
        fork_event_id = self._path_id_to_str(
            getattr(global_info, "runtime_fork_event_id", None)
        )
        pending_key = (task_hash, parent_path_id, fork_event_id)
        with self._lock:
            records = self._pending_child_runtime_path_ids.get(pending_key, [])
            for record_index, record in enumerate(records):
                if str(record.get("branch_index")) != str(branch_index):
                    continue
                record = records.pop(record_index)
                if not records:
                    self._pending_child_runtime_path_ids.pop(pending_key, None)
                return (
                    str(record.get("runtime_path_id")),
                    self._path_id_to_str(record.get("lineage_path_id")),
                )
        lineage_parent_path_id = (
            self._path_id_to_str(getattr(global_info, "lineage_path_id", None))
            or self._path_id_to_str(getattr(global_info, "original_path_id", None))
            or parent_path_id
        )
        fallback_lineage_path_id = f"{lineage_parent_path_id}_{branch_index}"
        with self._lock:
            fallback_runtime_path_id = self._allocate_runtime_path_id(task_hash)
        logger.warning(
            "Missing pending runtime path id for task=%s parent=%s branch=%s event=%s. "
            "Falling back to a newly allocated runtime path id.",
            task_hash,
            parent_path_id,
            branch_index,
            fork_event_id,
        )
        return fallback_runtime_path_id, fallback_lineage_path_id

    def discard_unconsumed_fork_runtime_path_ids(self, global_info, parent_path_id):
        task_hash = self._get_task_hash(global_info)
        parent_path_id = str(parent_path_id)
        fork_event_id = self._path_id_to_str(
            getattr(global_info, "runtime_fork_event_id", None)
        )
        pending_key = (task_hash, parent_path_id, fork_event_id)
        with self._lock:
            records = self._pending_child_runtime_path_ids.pop(pending_key, [])
            for record in records:
                runtime_path_id = record.get("runtime_path_id")
                if runtime_path_id is None:
                    continue
                self.trajectory_buffer.pop(
                    self._make_buffer_key(task_hash, runtime_path_id),
                    None,
                )
                with self._policy_runtime_state_lock:
                    self.policy_runtime_states.pop(
                        self._policy_runtime_state_key(
                            task_hash, runtime_path_id
                        ),
                        None,
                    )

    def _set_path_attr(self, obj, attr, value, failures=None):
        if obj is None:
            return False
        try:
            setattr(obj, attr, value)
            return True
        except Exception as exc:
            if failures is not None:
                failures.append(
                    {
                        "object_type": type(obj).__name__,
                        "attr": attr,
                        "error": str(exc),
                    }
                )
            return False

    def _trajectory_steps(self, path):
        if isinstance(path, list):
            return path
        if isinstance(path, dict):
            for key in ("trajectory", "steps", "path"):
                steps = path.get(key)
                if isinstance(steps, list):
                    return steps
        return []

    def _first_step_path_id(self, steps):
        for step in steps or []:
            if isinstance(step, dict) and step.get("path_id") is not None:
                return str(step.get("path_id"))
        return None

    def _last_step_path_id(self, steps):
        for step in reversed(steps or []):
            if isinstance(step, dict) and step.get("path_id") is not None:
                return str(step.get("path_id"))
        return None

    def _append_step_data(self, unique_key, step_data):
        if unique_key not in self.trajectory_buffer:
            logger.warning("Creating missing trajectory buffer for key %s.", unique_key)
            self.trajectory_buffer[unique_key] = []
        self.trajectory_buffer[unique_key].append(step_data)

    def _probe_to_serializable(self, value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            return self._probe_to_serializable(value.item()) if value.numel() == 1 else value.tolist()
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return int(value)
        if isinstance(value, float):
            return float(value) if math.isfinite(value) else None
        if value is None or isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return [self._probe_to_serializable(item) for item in value]
        if isinstance(value, dict):
            return {
                str(key): self._probe_to_serializable(item)
                for key, item in value.items()
            }
        return str(value)

    def _print_probe(self, probe_type, **kwargs):
        if not self.enable_probe:
            return
        reward_direction_enabled = bool(
            self.probe_print_rollout
            or (
                self.probe_print_termination
                and (kwargs.get("done") or kwargs.get("is_terminator"))
            )
        )
        calibrated_process_enabled = bool(
            self.probe_print_rollout
            or (
                self.probe_print_termination
                and (kwargs.get("done") or kwargs.get("is_terminator"))
            )
        )
        switches = {
            "policy_uncertainty": self.probe_print_rollout,
            "critic_quality": self.probe_print_policy_phase,
            "ppo_dynamics": self.probe_print_policy_phase,
            "auxiliary_effect": self.probe_print_aux_phase,
            "termination_behavior": self.probe_print_termination,
            "reward_direction": reward_direction_enabled,
            "relative_path_score": self.probe_print_termination,
            "calibrated_process": calibrated_process_enabled,
            "final_advantage": self.probe_print_policy_phase,
            "process_card": self.probe_print_termination,
            "finalize_task_call": self.probe_print_termination,
            "duplicate_finalize_path": self.probe_print_termination,
            "sampling_integrity_summary": self.probe_print_termination,
            "sampling_path_integrity": self.probe_print_termination,
            "agent_call_judge_submit": self.probe_print_termination,
            "agent_call_judge_duplicate_submit": self.probe_print_termination,
            "agent_call_judge": self.probe_print_termination,
            "agent_call_judge_result": self.probe_print_termination,
            "agent_call_judge_cost_summary": self.probe_print_termination,
        }
        if probe_type in switches and not switches[probe_type]:
            return
        payload = {
            "probe_type": probe_type,
            "global_step": getattr(self, "global_step", 0),
            "update_step": getattr(self, "update_counter", 0),
            "policy_update_count": getattr(self, "policy_update_count", 0),
            "aux_update_count": getattr(self, "aux_update_count", 0),
        }
        for key, value in kwargs.items():
            serialized = self._probe_to_serializable(value)
            if serialized is not None:
                payload[key] = serialized
        print(f"[PROBE] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}")
        if self.canonical_positive_monotonic_online_enabled:
            self._append_agent_call_judge_probe_payload(
                {
                    "record_type": "runtime_probe",
                    **payload,
                }
            )

    def _safe_normalize_probs(self, action_probs):
        if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
            logger.warning("Action probs contain NaN or Inf. Replacing with uniform.")
            action_probs = torch.nan_to_num(action_probs, nan=1e-8, posinf=1e8, neginf=1e-8)
        action_probs = torch.clamp(action_probs, min=1e-8)
        if action_probs.dim() == 1:
            prob_sum = action_probs.sum()
            return action_probs / prob_sum if prob_sum > 0 else torch.ones_like(action_probs) / action_probs.shape[-1]
        prob_sum = action_probs.sum(dim=-1, keepdim=True)
        zero_mask = prob_sum <= 0
        prob_sum = torch.where(zero_mask, torch.ones_like(prob_sum), prob_sum)
        normalized = action_probs / prob_sum
        if zero_mask.any():
            normalized = torch.where(
                zero_mask.expand_as(normalized),
                torch.ones_like(normalized) / normalized.shape[-1],
                normalized,
            )
        return normalized

    def _copy_trajectory_history(self, history):
        return [step.copy() for step in history]

    def _forward_policy_value(
        self, state_vec, prior_action_probs=None, action_mask=None
    ):
        persona_matrix = self.persona_embedding_matrix
        actor_probs = self.policy_network.get_actor_probs(
            state_vec,
            persona_matrix.unsqueeze(0),
        )
        actor_probs = self._safe_normalize_probs(actor_probs)
        actor_probs = apply_action_mask(actor_probs, action_mask)
        behavior_probs = actor_probs
        prior_probs = None
        if prior_action_probs is not None:
            prior_probs = prior_action_probs.to(actor_probs.device)
            if prior_probs.dim() == 1:
                prior_probs = prior_probs.unsqueeze(0)
            prior_probs = self._safe_normalize_probs(prior_probs)
            prior_probs = apply_action_mask(prior_probs, action_mask)
        if self.llm_prior_redistribution and prior_probs is not None:
            behavior_probs = (
                (1 - self.redistribution_weight) * actor_probs
                + self.redistribution_weight * prior_probs
            )
        behavior_probs = self._safe_normalize_probs(behavior_probs)
        behavior_entropy = -(behavior_probs * torch.log(behavior_probs + 1e-10)).sum(dim=-1)
        return {
            "persona_matrix": persona_matrix,
            "actor_probs": actor_probs,
            "behavior_probs": behavior_probs,
            "actor_dist": torch.distributions.Categorical(actor_probs),
            "behavior_dist": torch.distributions.Categorical(behavior_probs),
            "entropy": behavior_entropy.squeeze(0),
            "value_pred": self.value_network(state_vec).squeeze(-1).squeeze(0),
            "prior_probs": prior_probs,
            "action_mask": (
                torch.as_tensor(action_mask, dtype=torch.bool).detach().cpu()
                if action_mask is not None
                else torch.ones(self.actions_dim, dtype=torch.bool)
            ),
        }

    def _build_step_data(
        self,
        *,
        task_hash,
        path_id,
        step_idx,
        action_idx,
        actor_prob,
        behavior_prob,
        old_log_prob,
        entropy,
        state_cpu,
        persona_cpu,
        state_identifier,
        reward_model,
        reward_components,
        value_pred,
        messages,
        prior_prob=None,
        done=False,
        runtime_path_id=None,
        original_path_id=None,
        lineage_path_id=None,
        parent_path_id=None,
        action_mask=None,
        policy_runtime_readiness_before_action=None,
    ):
        runtime_path_id = str(runtime_path_id if runtime_path_id is not None else path_id)
        margins = self._get_quality_margin_components(reward_components["state_quality"])
        step_data = {
            "task_id": task_hash,
            "path_id": runtime_path_id,
            "runtime_path_id": runtime_path_id,
            "step_idx": step_idx,
            "prob": float(behavior_prob),
            "behavior_prob": float(behavior_prob),
            "actor_prob": float(actor_prob),
            "log_prob": float(old_log_prob),
            "old_log_prob": float(old_log_prob),
            "state_tensor": state_cpu,
            "persona_tensor": persona_cpu,
            "action_index": int(action_idx),
            "entropy": float(entropy),
            "state_identifier": state_identifier,
            "action": self.agent_role_list[int(action_idx)],
            "reward": reward_components["step_reward"],
            "reward_model": self._to_float(reward_model),
            "quality_margin": margins["quality_margin"],
            "positive_margin": margins["positive_margin"],
            "negative_margin": margins["negative_margin"],
            "quality_bonus": 0.0,
            "raw_early_stop_penalty": 0.0,
            "early_stop_penalty": 0.0,
            "step_reward": reward_components["step_reward"],
            "final_reward_after_shaping": reward_components["step_reward"],
            "value_pred": self._to_float(value_pred),
            "done": bool(done),
            "prior_prob": prior_prob,
            "context_text": messages,
            "action_mask": (
                torch.as_tensor(action_mask, dtype=torch.bool).detach().cpu()
                if action_mask is not None
                else torch.ones(self.actions_dim, dtype=torch.bool)
            ),
            "policy_runtime_readiness_before_action": copy.deepcopy(
                policy_runtime_readiness_before_action
                if isinstance(
                    policy_runtime_readiness_before_action, dict
                )
                else {}
            ),
        }
        if original_path_id is not None:
            step_data["original_path_id"] = str(original_path_id)
        if lineage_path_id is not None:
            step_data["lineage_path_id"] = str(lineage_path_id)
        if parent_path_id is not None:
            step_data["parent_path_id"] = str(parent_path_id)
        step_data.update(reward_components)
        step_data.update(self._get_promise_progress_logging_fields(reward_components))
        step_data.update(
            self._build_process_signal_defaults(reward_components["local_process_signal"])
        )
        self._normalize_step_execution_metadata(
            step_data,
            agent=self._get_runtime_agent_by_action_index(action_idx),
        )
        self._ensure_agent_call_judge_step_uid(
            step_data,
            task_hash,
            runtime_path_id=runtime_path_id,
            step_idx=step_idx,
        )
        return step_data

    def _emit_rollout_probes(self, step_data):
        self._print_probe(
            "policy_uncertainty",
            task_id=step_data.get("task_id"),
            path_id=self._get_step_canonical_path_id(step_data),
            canonical_path_id=step_data.get("canonical_path_id"),
            original_path_id=step_data.get("original_path_id"),
            path_id_source="canonical"
            if step_data.get("canonical_path_id") is not None
            else "original",
            step_idx=step_data.get("step_idx"),
            action_index=step_data.get("action_index"),
            actor_prob=step_data.get("actor_prob"),
            behavior_prob=step_data.get("behavior_prob"),
            old_log_prob=step_data.get("old_log_prob"),
            entropy=step_data.get("entropy"),
            done=step_data.get("done"),
            is_terminator=step_data.get("action_index") == self.end_action_idx,
            reward_model=step_data.get("reward_model"),
        )
        probe_keys = (
            "state_quality",
            "prev_state_quality",
            "best_state_quality_so_far",
            "raw_delta",
            "delta",
            "positive_delta",
            "negative_delta",
            "raw_best_bonus",
            "best_bonus",
            "best_bonus_reward",
            "local_progress_reward",
            "progress",
            "progress_reward",
            "cost_penalty",
            "agent_factor_adjustment",
            "quality_margin",
            "positive_margin",
            "negative_margin",
            "quality_bonus",
            "early_stop_penalty",
            "recent_process_mean",
            "process_stop_bonus",
            "process_stop_penalty",
            "raw_reward",
            "step_reward",
            "final_reward_after_shaping",
            "is_low_quality_stop",
            "done",
        )
        self._print_probe(
            "reward_direction",
            task_id=step_data.get("task_id"),
            path_id=self._get_step_canonical_path_id(step_data),
            canonical_path_id=step_data.get("canonical_path_id"),
            original_path_id=step_data.get("original_path_id"),
            path_id_source="canonical"
            if step_data.get("canonical_path_id") is not None
            else "original",
            step_idx=step_data.get("step_idx"),
            action_index=step_data.get("action_index"),
            is_terminator=step_data.get("action_index") == self.end_action_idx,
            **{key: step_data.get(key) for key in probe_keys},
            **self._get_promise_progress_logging_fields(step_data),
        )

    def _policy_runtime_state_key(self, task_hash, runtime_path_id):
        return (str(task_hash), str(runtime_path_id))

    def _get_policy_runtime_state(self, global_info):
        task_hash = self._get_task_hash(global_info)
        runtime_path_id = (
            self._path_id_to_str(getattr(global_info, "runtime_path_id", None))
            or self._path_id_to_str(getattr(global_info, "path_id", None))
        )
        key = self._policy_runtime_state_key(task_hash, runtime_path_id)
        with self._policy_runtime_state_lock:
            state = self.policy_runtime_states.get(key)
        return (
            copy.deepcopy(state)
            if isinstance(state, dict)
            else initial_policy_runtime_state(
                getattr(global_info, "task", {})
            )
        )

    def _ensure_policy_runtime_state(
        self, task_hash, runtime_path_id, task
    ):
        key = self._policy_runtime_state_key(task_hash, runtime_path_id)
        with self._policy_runtime_state_lock:
            state = self.policy_runtime_states.setdefault(
                key, initial_policy_runtime_state(task)
            )
            return copy.deepcopy(state)

    def _inherit_policy_runtime_state(
        self,
        task_hash,
        parent_runtime_path_id,
        child_runtime_path_id,
        task,
    ):
        parent_key = self._policy_runtime_state_key(
            task_hash, parent_runtime_path_id
        )
        child_key = self._policy_runtime_state_key(
            task_hash, child_runtime_path_id
        )
        with self._policy_runtime_state_lock:
            parent = self.policy_runtime_states.get(parent_key)
            self.policy_runtime_states[child_key] = copy.deepcopy(
                parent
                if isinstance(parent, dict)
                else initial_policy_runtime_state(task)
            )

    def _update_policy_runtime_state_action_complete(
        self,
        *,
        task_hash,
        runtime_path_id,
        task,
        step,
    ):
        key = self._policy_runtime_state_key(task_hash, runtime_path_id)
        with self._policy_runtime_state_lock:
            before = self.policy_runtime_states.get(key)
            after = update_policy_runtime_state(before, step, task)
            self.policy_runtime_states[key] = after
        readiness = policy_runtime_readiness(after)
        step["policy_runtime_state_after"] = copy.deepcopy(after)
        step["policy_runtime_readiness_after"] = copy.deepcopy(readiness)
        step["policy_runtime_can_terminate_after"] = can_terminate(after)
        self._print_probe(
            "policy_runtime_state_update",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            path_id=str(runtime_path_id),
            step_idx=step.get("step_idx"),
            step_uid=self._get_step_uid(step),
            action=step.get("executed_action_name"),
            **readiness,
        )
        return after

    def _state_valid_action_mask(
        self,
        global_info,
        *,
        forced_termination=False,
        return_readiness=False,
    ):
        mask = torch.ones(self.actions_dim, dtype=torch.bool)
        state = self._get_policy_runtime_state(global_info)
        readiness = policy_runtime_readiness(state)
        if (
            not forced_termination
            and self.verified_progress_termination_mask_enabled
            and not can_terminate(state)
        ):
            mask[self.end_action_idx] = False
        readiness = {
            **readiness,
            "forced_termination_override": bool(forced_termination),
            "termination_mask_enabled": bool(
                self.verified_progress_termination_mask_enabled
            ),
            "mask_allows_terminate": bool(mask[self.end_action_idx].item()),
        }
        self._print_probe(
            "policy_runtime_readiness",
            task_id=self._get_task_hash(global_info),
            runtime_path_id=(
                self._path_id_to_str(
                    getattr(global_info, "runtime_path_id", None)
                )
                or self._path_id_to_str(
                    getattr(global_info, "path_id", None)
                )
            ),
            **readiness,
        )
        return (mask, readiness) if return_readiness else mask

    def _run_rollout_policy(
        self,
        global_info,
        prior_action_probs=None,
        *,
        forced_termination=False,
    ):
        action_mask, runtime_readiness = self._state_valid_action_mask(
            global_info,
            forced_termination=forced_termination,
            return_readiness=True,
        )
        with torch.no_grad():
            with self._inference_lock:
                state_vec, rew, messages = self.get_state_vector_only(global_info)
                state_cpu = state_vec.detach().cpu()
                rew_val = rew.detach().cpu().item() if isinstance(rew, torch.Tensor) else rew
                outputs = self._forward_policy_value(
                    state_vec, prior_action_probs, action_mask=action_mask
                )
                outputs[
                    "policy_runtime_readiness_before_action"
                ] = copy.deepcopy(runtime_readiness)
                persona_cpu = outputs["persona_matrix"].detach().cpu().clone()
                torch.cuda.empty_cache()
        return state_cpu, rew_val, messages, persona_cpu, outputs

    def init_forward(self, global_info):
        print("\033[1;33mInit Policy Forward\033[0m")
        task_hash = self._get_task_hash(global_info)
        state_cpu, rew_val, messages, persona_cpu, outputs = self._run_rollout_policy(global_info)
        behavior_probs = outputs["behavior_probs"]
        agent_indices = self.select_agents_by_threshold(behavior_probs).T.squeeze(1)

        with self._lock:
            initial_runtime_path_ids = []
            self.action_probs_history.append(behavior_probs.cpu().T.squeeze(1))
            self.reward_from_rm.append(self._to_float(rew_val))
            self.entropy_history.append(outputs["entropy"].item())
            for i, agent_idx in enumerate(agent_indices):
                action_idx = int(agent_idx.item())
                lineage_path_id = str(i)
                runtime_path_id = self._allocate_runtime_path_id(task_hash)
                runtime_path_id, key, _ = self._store_new_trajectory_buffer(
                    global_info,
                    runtime_path_id,
                    [],
                    original_path_id=lineage_path_id,
                    lineage_path_id=lineage_path_id,
                )
                self._ensure_policy_runtime_state(
                    task_hash,
                    runtime_path_id,
                    getattr(global_info, "task", {}),
                )
                old_log_prob = outputs["behavior_dist"].log_prob(
                    torch.tensor([action_idx], device=self.device)
                ).detach().cpu().item()
                reward_components = self._compose_step_reward(
                    action_idx=action_idx,
                    step_idx=0,
                    current_quality=self._estimate_state_quality(rew_val),
                    trajectory=[],
                )
                step_data = self._build_step_data(
                    task_hash=task_hash,
                    path_id=runtime_path_id,
                    step_idx=0,
                    action_idx=action_idx,
                    actor_prob=outputs["actor_probs"][0, action_idx].item(),
                    behavior_prob=behavior_probs[0, action_idx].item(),
                    old_log_prob=old_log_prob,
                    entropy=outputs["entropy"].item(),
                    state_cpu=state_cpu,
                    persona_cpu=persona_cpu,
                    state_identifier=global_info.workflow.state,
                    reward_model=rew_val,
                    reward_components=reward_components,
                    value_pred=outputs["value_pred"].detach().cpu().item(),
                    messages=messages,
                    runtime_path_id=runtime_path_id,
                    original_path_id=lineage_path_id,
                    lineage_path_id=lineage_path_id,
                    action_mask=outputs["action_mask"],
                    policy_runtime_readiness_before_action=outputs.get(
                        "policy_runtime_readiness_before_action"
                    ),
                )
                self._append_step_data(key, step_data)
                initial_runtime_path_ids.append(runtime_path_id)
                self.global_step += 1
                self._emit_rollout_probes(step_data)
            self._initial_runtime_path_ids[task_hash] = initial_runtime_path_ids
        return agent_indices

    def iter_forward(self, global_info):
        print("\033[1;33mFollowing Policy Forward\033[0m")
        task_hash = self._get_task_hash(global_info)
        prior_probs = self.llm_policy.forward_prior(global_info) if self.llm_prior else None
        state_cpu, rew_val, messages, persona_cpu, outputs = self._run_rollout_policy(
            global_info,
            prior_probs,
        )
        behavior_probs = outputs["behavior_probs"]
        agent_indices = self.select_agents_by_threshold(behavior_probs).T.squeeze(1)
        runtime_path_retag_wall_secs = []
        postprocess_start = time.monotonic()
        policy_forward_timing_debug = bool(self.probe_print_rollout)

        with self._lock:
            parent_runtime_path_id = (
                self._path_id_to_str(getattr(global_info, "runtime_path_id", None))
                or self._path_id_to_str(global_info.path_id)
            )
            lineage_parent_path_id = (
                self._path_id_to_str(getattr(global_info, "lineage_path_id", None))
                or self._path_id_to_str(getattr(global_info, "original_path_id", None))
                or parent_runtime_path_id
            )
            parent_parent_path_id = self._path_id_to_str(
                getattr(global_info, "parent_path_id", None)
            )
            self._register_runtime_path_id(task_hash, parent_runtime_path_id)
            self._sync_global_runtime_path_metadata(
                global_info,
                parent_runtime_path_id,
                original_path_id=lineage_parent_path_id,
                lineage_path_id=lineage_parent_path_id,
                parent_path_id=parent_parent_path_id,
            )
            parent_key = self._get_buffer_key(global_info, parent_runtime_path_id)
            base_history = self._copy_trajectory_history(
                self.trajectory_buffer.get(parent_key, [])
            )
            if parent_key not in self.trajectory_buffer:
                logger.warning("Parent key %s not found.", parent_key)
            base_history_len = len(base_history)
            task_buffer_prefix = f"{task_hash}_"
            task_buffer_count = sum(
                1 for key in self.trajectory_buffer if str(key).startswith(task_buffer_prefix)
            )
            pending_judge_count = len(self.agent_call_judge_pending.get(task_hash, []))
            if policy_forward_timing_debug:
                print(
                    "[Policy Forward Timing] postprocess_start "
                    f"selected={len(agent_indices)} base_history={base_history_len} "
                    f"task_buffers={task_buffer_count} "
                    f"pending_judges={pending_judge_count} "
                    f"parent_path={parent_runtime_path_id}"
                )
            self.action_probs_history.append(behavior_probs.cpu().T.squeeze(1))
            self.entropy_history.append(outputs["entropy"].item())
            self.reward_from_rm.append(self._to_float(rew_val))
            fork_event_id = None
            pending_fork_key = None
            if len(agent_indices) > 1:
                fork_event_id = self._next_runtime_fork_event_id(
                    task_hash,
                    parent_runtime_path_id,
                )
                self._set_path_attr(global_info, "runtime_fork_event_id", fork_event_id)
                workflow = getattr(global_info, "workflow", None)
                self._set_path_attr(workflow, "runtime_fork_event_id", fork_event_id)
                pending_fork_key = (
                    task_hash,
                    parent_runtime_path_id,
                    fork_event_id,
                )
                self._pending_child_runtime_path_ids[pending_fork_key] = []

            for i, agent_idx in enumerate(agent_indices):
                branch_start = time.monotonic()
                action_idx = int(agent_idx.item())
                old_log_prob = outputs["behavior_dist"].log_prob(
                    torch.tensor([action_idx], device=self.device)
                ).detach().cpu().item()
                prior_prob = None
                if outputs["prior_probs"] is not None:
                    prior_prob = outputs["prior_probs"][0, action_idx].detach().cpu().item()
                if i == 0:
                    target_path_id = parent_runtime_path_id
                    target_lineage_path_id = lineage_parent_path_id
                    target_parent_path_id = parent_parent_path_id
                else:
                    target_path_id = self._allocate_runtime_path_id(task_hash)
                    target_lineage_path_id = f"{lineage_parent_path_id}_{i}"
                    target_parent_path_id = parent_runtime_path_id
                    self._inherit_policy_runtime_state(
                        task_hash,
                        parent_runtime_path_id,
                        target_path_id,
                        getattr(global_info, "task", {}),
                    )
                reward_components = self._compose_step_reward(
                    action_idx=action_idx,
                    step_idx=len(base_history),
                    current_quality=self._estimate_state_quality(rew_val),
                    trajectory=base_history,
                )
                step_data = self._build_step_data(
                    task_hash=task_hash,
                    path_id=target_path_id,
                    step_idx=len(base_history),
                    action_idx=action_idx,
                    actor_prob=outputs["actor_probs"][0, action_idx].item(),
                    behavior_prob=behavior_probs[0, action_idx].item(),
                    old_log_prob=old_log_prob,
                    entropy=outputs["entropy"].item(),
                    state_cpu=state_cpu,
                    persona_cpu=persona_cpu,
                    state_identifier=global_info.workflow.state,
                    reward_model=rew_val,
                    reward_components=reward_components,
                    value_pred=outputs["value_pred"].detach().cpu().item(),
                    messages=messages,
                    prior_prob=prior_prob,
                    runtime_path_id=target_path_id,
                    original_path_id=target_lineage_path_id,
                    lineage_path_id=target_lineage_path_id,
                    parent_path_id=target_parent_path_id,
                    action_mask=outputs["action_mask"],
                    policy_runtime_readiness_before_action=outputs.get(
                        "policy_runtime_readiness_before_action"
                    ),
                )
                if i == 0:
                    self._append_step_data(parent_key, step_data)
                else:
                    retag_start = time.monotonic()
                    if policy_forward_timing_debug:
                        print(
                            "[Policy Forward Timing] branch_retag_start "
                            f"branch={i} base_history={base_history_len} "
                            f"target_path={target_path_id}"
                        )
                    new_history = self._copy_trajectory_history_for_runtime_path(
                        base_history,
                        target_path_id,
                        original_path_id=target_lineage_path_id,
                        lineage_path_id=target_lineage_path_id,
                        parent_path_id=parent_runtime_path_id,
                    )
                    runtime_path_retag_wall_secs.append(time.monotonic() - retag_start)
                    if policy_forward_timing_debug:
                        print(
                            "[Policy Forward Timing] branch_retag_done "
                            f"branch={i} elapsed={runtime_path_retag_wall_secs[-1]:.3f}s"
                        )
                    new_history.append(step_data)
                    store_start = time.monotonic()
                    target_path_id, new_key, new_history = self._store_new_trajectory_buffer(
                        global_info,
                        target_path_id,
                        new_history,
                        original_path_id=target_lineage_path_id,
                        lineage_path_id=target_lineage_path_id,
                        parent_path_id=parent_runtime_path_id,
                    )
                    self._inherit_canonical_positive_monotonic_path_tail(
                        task_hash,
                        parent_runtime_path_id,
                        target_path_id,
                    )
                    if policy_forward_timing_debug:
                        print(
                            "[Policy Forward Timing] branch_store_done "
                            f"branch={i} elapsed={time.monotonic() - store_start:.3f}s"
                        )
                    if new_history:
                        step_data = new_history[-1]
                    if pending_fork_key is not None:
                        self._pending_child_runtime_path_ids[pending_fork_key].append(
                            {
                                "branch_index": i,
                                "runtime_path_id": target_path_id,
                                "lineage_path_id": target_lineage_path_id,
                                "buffer_key": new_key,
                            }
                        )
                self.global_step += 1
                self._emit_rollout_probes(step_data)
                if policy_forward_timing_debug:
                    print(
                        "[Policy Forward Timing] branch_done "
                        f"branch={i} action={action_idx} "
                        f"elapsed={time.monotonic() - branch_start:.3f}s"
                    )
            if policy_forward_timing_debug:
                print(
                    "[Policy Forward Timing] postprocess_done "
                    f"elapsed={time.monotonic() - postprocess_start:.3f}s"
                )
        for wall_sec in runtime_path_retag_wall_secs:
            self._record_agent_call_judge_task_timing(
                task_hash,
                "runtime_path_retag_wall_secs",
                wall_sec,
            )
        return agent_indices

    def forward(self, global_info):
        agent_indices = (
            self.init_forward(global_info)
            if str(global_info.path_id) == "-1"
            else self.iter_forward(global_info)
        )
        print("Agent Indices: {}".format(agent_indices))
        return [self.agent_hash_list[i] for i in agent_indices]

    def _terminal_update_fields(self, step, transition, global_info, terminal_components, natural):
        step.update(
            {
                "reward": terminal_components["final_reward_after_shaping"],
                "raw_reward": terminal_components["raw_reward"],
                "total_tokens": global_info.total_tokens,
                "total_cost": global_info.total_cost,
                "finalized": True,
                "metrics": transition.get("metrics", {}),
                "done": True,
                "is_natural_terminate": bool(natural),
                "termination_mode": "natural" if natural else "forced",
            }
        )
        step.update(terminal_components)
        step.update(self._get_promise_progress_logging_fields(step))
        self._ensure_process_signal_fields(step)
        self._normalize_step_execution_metadata(step)

    def _get_step_process_card(self, step):
        card = step.get("process_card") if isinstance(step, dict) else {}
        return card if isinstance(card, dict) else {}

    def _format_process_card_for_judge(self, step):
        card = self._get_step_process_card(step)
        if not card:
            return "No valid process card."
        return json.dumps(card, ensure_ascii=False)

    def _get_agent_role_contract(self, step):
        if not isinstance(step, dict):
            return "Classify whether the output helps downstream collaboration."
        role_text = " ".join(
            str(step.get(key) or "")
            for key in ("executed_agent_role", "executed_action_name", "action")
        ).lower()
        contracts = [
            (
                ("planner",),
                "Planner: Good output decomposes the task, identifies key constraints, and proposes next steps. It should not prematurely claim final completion unless it explicitly establishes a complete answer with sufficient evidence.",
            ),
            (
                ("reasoner", "reason"),
                "Solver: Good output advances concrete analysis based on prior state and produces a useful intermediate conclusion or candidate answer. It should not merely repeat prior text or ignore existing constraints.",
            ),
            (
                ("critic", "critique"),
                "Critic: Good output inspects existing work, identifies concrete errors, risks, or confirms no major issue. It should not simply restart solving from scratch or give vague approval.",
            ),
            (
                ("reflect", "reflection"),
                "Reflect: Good output diagnoses process-level issues, failure causes, uncertainty, or next-step guidance. It should not provide generic encouragement or pretend the whole task is solved without evidence.",
            ),
            (
                ("question",),
                "Question: Good output asks a useful sub-question that directly helps solve the main task and provides a short answer or check direction. It should not ask irrelevant or overly broad questions.",
            ),
            (
                ("summarizer", "summary", "summarize"),
                "Summarizer: Good output compresses existing evidence into a reusable intermediate conclusion. It should not invent new assumptions or omit key constraints.",
            ),
            (
                ("concluder", "conclude", "final"),
                "Concluder: Good output synthesizes prior evidence into a final candidate answer. It may support termination only if the prior evidence is sufficient and consistent.",
            ),
            (
                ("modifier", "modify", "revise"),
                "Modifier: Good output identifies specific errors or gaps and provides corrections grounded in previous work. It should not merely rewrite or change the answer without evidence.",
            ),
            (
                ("terminator", "terminate", "stop"),
                "Terminator: Good output supports stopping only when the whole task has enough evidence for a final answer. The key criterion is termination safety, not fluency.",
            ),
            (
                ("tool", "search", "file", "python"),
                "Tool/Search/File/Python agents: If classified, evaluate them closer to tool-call reward: whether the call was necessary, whether the action/parameter/result was useful, and whether the result can be used by later steps. If no process_card exists, classification can be skipped.",
            ),
        ]
        for keys, contract in contracts:
            if any(key in role_text for key in keys):
                return contract
        return "Unknown role: Classify whether the output helps downstream collaboration."

    def _get_task_text_for_agent_call_judge(self, task, limit=None):
        limit = self.agent_call_judge_max_input_chars if limit is None else max(int(limit), 0)
        if isinstance(task, dict):
            text = (
                task.get("Question")
                or task.get("question")
                or task.get("prompt")
                or task.get("task")
                or ""
            )
            if not text:
                try:
                    text = json.dumps(task, ensure_ascii=False)
                except (TypeError, ValueError):
                    text = str(task)
        else:
            text = "" if task is None else str(task)
        text = re.sub(r"\s+", " ", str(text)).strip()
        return text if len(text) <= limit else text[: max(limit - 3, 0)].rstrip() + "..."

    def _truncate_agent_call_judge_text(self, text, limit):
        text = re.sub(r"\s+", " ", str(text or "")).strip()
        limit = max(int(limit), 0)
        if len(text) <= limit:
            return text
        return text[: max(limit - 3, 0)].rstrip() + "..."

    def _estimate_tokens_from_text(self, text):
        return max(1, int(math.ceil(len(str(text or "")) / 4.0)))

    def _estimate_cost_from_tokens(self, prompt_tokens, completion_tokens, input_price, output_price):
        return (
            self._to_float(prompt_tokens, 0.0) / 1000.0 * input_price
            + self._to_float(completion_tokens, 0.0) / 1000.0 * output_price
        )

    def _get_agent_call_judge_usage(self, response):
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
        total_tokens = getattr(usage, "total_tokens", None) if usage is not None else None
        if prompt_tokens is None or completion_tokens is None:
            return None, None, None
        prompt_tokens = int(self._to_float(prompt_tokens, 0.0))
        completion_tokens = int(self._to_float(completion_tokens, 0.0))
        if prompt_tokens <= 0 or completion_tokens < 0:
            return None, None, None
        total_tokens = int(self._to_float(total_tokens, prompt_tokens + completion_tokens))
        if total_tokens <= 0:
            total_tokens = prompt_tokens + completion_tokens
        return prompt_tokens, completion_tokens, total_tokens

    def _get_agent_call_judge_response_attr(self, value, name, default=None):
        if value is None:
            return default
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    def _get_agent_call_judge_reasoning_tokens(self, response):
        usage = getattr(response, "usage", None)
        details = self._get_agent_call_judge_response_attr(
            usage,
            "completion_tokens_details",
        )
        reasoning_tokens = self._get_agent_call_judge_response_attr(
            details,
            "reasoning_tokens",
        )
        if reasoning_tokens is None:
            details = self._get_agent_call_judge_response_attr(
                usage,
                "output_tokens_details",
            )
            reasoning_tokens = self._get_agent_call_judge_response_attr(
                details,
                "reasoning_tokens",
            )
        if reasoning_tokens is None:
            return None
        return int(self._to_float(reasoning_tokens, 0.0))

    def _requires_non_reasoning_options(self, model_name=None):
        """Whether a provider needs extra flags for deterministic JSON output."""
        return False

    def _prepare_agent_call_judge_request_kwargs(self, request_kwargs, model_name=None):
        return prepare_agent_call_judge_request_kwargs(request_kwargs, model_name)

    def _get_agent_call_judge_client_for_attempt(self, timeout_sec, model_name=None):
        timeout_sec = max(self._to_float(timeout_sec, self.agent_call_judge_timeout_sec), 0.1)
        base_client = self._get_agent_call_judge_base_client(model_name=model_name)
        if not hasattr(base_client, "with_options"):
            return base_client, {"timeout": timeout_sec}
        try:
            return base_client.with_options(
                timeout=timeout_sec,
                max_retries=0,
            ), {}
        except TypeError as exc:
            logger.warning(
                "Agent-call judge SDK does not accept max_retries=0; falling back to timeout-only client: %s",
                exc,
            )
            try:
                return base_client.with_options(timeout=timeout_sec), {}
            except TypeError as fallback_exc:
                logger.warning(
                    "Agent-call judge SDK does not accept with_options(timeout=...); passing timeout per request: %s",
                    fallback_exc,
                )
                return base_client, {"timeout": timeout_sec}

    def _get_agent_call_judge_base_client(self, model_name=None):
        model_name = str(model_name or self.agent_call_judge_model)
        is_fallback_model = bool(
            model_name == str(self.agent_call_judge_fallback_model)
            and model_name != str(self.agent_call_judge_model)
        )
        api_key_config = (
            self.agent_call_judge_fallback_api_key
            if is_fallback_model
            else self.agent_call_judge_api_key
        )
        base_url_config = (
            self.agent_call_judge_fallback_base_url
            if is_fallback_model
            else self.agent_call_judge_base_url
        )
        client_attr = (
            "_agent_call_judge_fallback_client"
            if is_fallback_model
            else "_agent_call_judge_client"
        )
        client = getattr(self, client_attr, None)
        if client is None:
            from openai import OpenAI

            api_key = (
                api_key_config
                or os.environ.get("JUDGE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or global_config.get("api_keys", {}).get("openai_api_key")
            )
            base_url = (
                base_url_config
                or os.environ.get("JUDGE_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or global_config.get("api_keys", {}).get("openai_base_url")
            )
            client = OpenAI(api_key=api_key, base_url=base_url)
            setattr(self, client_attr, client)
        return client

    def _safe_ratio(self, numerator, denominator):
        denominator = self._to_float(denominator, 0.0)
        if denominator <= 0.0:
            return None
        return self._to_float(numerator, 0.0) / denominator

    def _build_agent_call_judge_prompt(self, task, trajectory, step):
        prompt_path_length = None
        prompt_is_final_step = None
        if isinstance(step, dict):
            prompt_path_length = step.get("agent_call_judge_prefix_length")
            prompt_is_final_step = self._to_nullable_bool(
                step.get("agent_call_judge_is_actual_final_step")
            )
        return build_agent_call_judge_prompt(
            task,
            trajectory,
            step,
            prompt_template=self.agent_call_judge_prompt_template,
            max_input_chars=self.agent_call_judge_max_input_chars,
            step_chars=self.agent_call_judge_step_chars,
            include_guardrails=False,
            path_length=prompt_path_length,
            is_final_step=prompt_is_final_step,
        )

    def _normalize_agent_call_judge_bool(self, value, default=False):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "yes", "1"):
                return True
            if lowered in ("false", "no", "0"):
                return False
        return default

    def _normalize_agent_call_judge_termination_safe(self, value):
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("null", "none", "n/a", "na", ""):
                return None
            if lowered in ("true", "yes", "1"):
                return True
            if lowered in ("false", "no", "0"):
                return False
        return None

    def _normalize_agent_call_judge_issue_type(self, value, parsed):
        allowed = {
            "none",
            "role_mismatch",
            "ungrounded",
            "no_contribution",
            "weak_contribution",
            "unnecessary_call",
            "unsafe_termination",
            "premature_termination",
            "format_error",
            "unclear",
        }
        issue_type = str(value or "").strip().lower()
        if issue_type in allowed:
            return issue_type
        verdict = str(parsed.get("verdict", "neutral")).strip().lower()
        role_aligned = self._normalize_agent_call_judge_bool(
            parsed.get("role_aligned"),
            False,
        )
        evidence_grounded = self._normalize_agent_call_judge_bool(
            parsed.get("evidence_grounded"),
            False,
        )
        new_contribution = str(parsed.get("new_contribution", "weak")).strip().lower()
        termination_safe = self._normalize_agent_call_judge_termination_safe(
            parsed.get("termination_safe")
        )
        if verdict == "good":
            return "none"
        if not role_aligned:
            return "role_mismatch"
        if not evidence_grounded:
            return "ungrounded"
        if new_contribution == "none":
            return "no_contribution"
        if termination_safe is False:
            return "unsafe_termination"
        return "unclear"

    def _parse_agent_call_judge_response(self, raw_content):
        return parse_agent_call_judge_response(raw_content)

    def _looks_like_json_object_text(self, text):
        text = str(text or "").lstrip()
        return bool(text.startswith("{"))

    def _is_agent_call_judge_provider_wrong_content(self, raw_content, response_format):
        return is_provider_wrong_content(raw_content, response_format)

    def _is_agent_call_judge_tool_like_step(self, step):
        if not isinstance(step, dict):
            return False
        text = " ".join(
            str(step.get(key) or "")
            for key in ("action", "executed_agent_role", "executed_action_name")
        ).lower()
        return any(
            marker in text
            for marker in (
                "tool",
                "search",
                "file",
                "python",
                "arxiv",
                "bing",
                "website",
                "web",
            )
        )

    def _mark_agent_call_judge_skipped(self, step, reason):
        if not isinstance(step, dict):
            return
        step["agent_call_judge_selected"] = False
        step["agent_call_judge_source"] = "skipped"
        step["agent_call_judge_skip_reason"] = reason

    def _is_agent_call_judge_forced_terminate_step(self, step):
        if not isinstance(step, dict):
            return False
        return str(step.get("executed_action_name") or "").strip().lower() == "forced_terminate"

    def _has_valid_agent_call_judge_process_card(self, step):
        return bool(isinstance(step, dict) and isinstance(step.get("process_card"), dict) and step.get("process_card"))

    def _is_judgeable_real_agent_call_step(self, step):
        return self._agent_call_judge_skip_reason(step) is None

    def _agent_call_judge_skip_reason(self, step):
        if not isinstance(step, dict):
            return "invalid_step"
        if self._is_agent_call_judge_forced_terminate_step(step):
            return "forced_terminate"
        if self._is_agent_call_judge_tool_like_step(step):
            return "tool_step"
        has_card = self._has_valid_agent_call_judge_process_card(step)
        has_output = bool(step.get("agent_output_text") or step.get("raw_agent_output_text"))
        if not bool(step.get("process_card_parse_ok", False) or has_card or has_output):
            return "missing_process_card"
        if not bool(has_output or has_card):
            return "no_cleaned_response"
        return None

    def _get_step_uid(self, step):
        if not isinstance(step, dict):
            return None
        for key in (
            "agent_call_judge_origin_step_uid",
            "step_uid",
            "agent_call_judge_step_uid",
            "uid",
        ):
            value = step.get(key)
            if value not in (None, ""):
                return str(value)
        return None

    def _get_step_canonical_path_id(self, step, fallback_path_id=None):
        if isinstance(step, dict):
            value = step.get("canonical_path_id")
            if value is not None:
                return str(value)
            value = step.get("path_id")
            if value is not None:
                return str(value)
        return str(fallback_path_id) if fallback_path_id is not None else "unknown_path"

    def _get_step_original_path_id(self, step):
        if not isinstance(step, dict):
            return None
        value = step.get("original_path_id")
        return str(value) if value is not None else None

    def _get_step_runtime_path_id(self, step, fallback_path_id=None):
        if isinstance(step, dict):
            for key in ("runtime_path_id", "path_id"):
                value = step.get(key)
                if value is not None:
                    return str(value)
        return str(fallback_path_id) if fallback_path_id is not None else "unknown_path"

    def _get_step_lineage_path_id(self, step):
        if not isinstance(step, dict):
            return None
        value = step.get("lineage_path_id")
        return str(value) if value is not None else None

    def _safe_agent_call_judge_key_component(self, value):
        text = str(value or "unknown_action").strip() or "unknown_action"
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)

    def _make_agent_call_judge_key(
        self,
        task_id,
        path_id,
        step_idx,
        executed_action_name,
        step_uid=None,
    ):
        canonical_path_id = str(path_id if path_id is not None else "unknown_path")
        if step_uid not in (None, ""):
            return f"{task_id}:{canonical_path_id}:{step_uid}"
        step_idx = step_idx if step_idx is not None else "unknown_step"
        action_name = str(executed_action_name or "unknown_action")
        return f"{task_id}:{canonical_path_id}:{step_idx}:{action_name}"

    def _make_agent_call_judge_key_for_step(self, task_id, step, fallback_path_id=None):
        if isinstance(step, dict):
            self._normalize_step_execution_metadata(step)
        canonical_path_id = self._get_step_canonical_path_id(step, fallback_path_id)
        return self._make_agent_call_judge_key(
            task_id,
            canonical_path_id,
            step.get("step_idx") if isinstance(step, dict) else None,
            step.get("executed_action_name") if isinstance(step, dict) else None,
            step_uid=self._get_step_uid(step),
        )

    def _make_agent_call_judge_runtime_key_for_step(
        self,
        task_id,
        step,
        fallback_runtime_path_id=None,
    ):
        if isinstance(step, dict):
            self._normalize_step_execution_metadata(step)
        runtime_path_id = self._get_step_runtime_path_id(step, fallback_runtime_path_id)
        step_uid = self._get_step_uid(step)
        if step_uid not in (None, ""):
            return f"{task_id}:runtime:{runtime_path_id}:{step_uid}"
        step_idx = (
            step.get("step_idx")
            if isinstance(step, dict) and step.get("step_idx") is not None
            else "unknown_step"
        )
        action_name = self._safe_agent_call_judge_key_component(
            step.get("executed_action_name") if isinstance(step, dict) else None
        )
        return f"{task_id}:runtime:{runtime_path_id}:{step_idx}:{action_name}"

    def _make_agent_call_judge_action_complete_key_for_step(
        self,
        task_id,
        step,
        fallback_runtime_path_id=None,
    ):
        if isinstance(step, dict):
            self._normalize_step_execution_metadata(step)
        step_uid = self._get_step_uid(step)
        if step_uid not in (None, ""):
            return f"{task_id}:step:{step_uid}"
        runtime_path_id = self._get_step_runtime_path_id(step, fallback_runtime_path_id)
        step_idx = (
            step.get("step_idx")
            if isinstance(step, dict) and step.get("step_idx") is not None
            else "unknown_step"
        )
        action_name = self._safe_agent_call_judge_key_component(
            step.get("executed_action_name") if isinstance(step, dict) else None
        )
        return f"{task_id}:runtime:{runtime_path_id}:{step_idx}:{action_name}"

    def _make_original_agent_call_judge_key_for_step(self, task_id, step):
        if not isinstance(step, dict):
            return None
        self._normalize_step_execution_metadata(step)
        original_path_id = self._get_step_original_path_id(step)
        if original_path_id is None:
            return None
        return self._make_agent_call_judge_key(
            task_id,
            original_path_id,
            step.get("step_idx"),
            step.get("executed_action_name"),
            step_uid=self._get_step_uid(step),
        )

    def _snapshot_agent_call_judge_inputs(self, trajectory, step):
        step_snapshot = dict(step) if isinstance(step, dict) else {}
        trajectory_snapshot = []
        replaced = False
        for item in trajectory if isinstance(trajectory, list) else []:
            if isinstance(item, dict):
                if item is step:
                    trajectory_snapshot.append(step_snapshot)
                    replaced = True
                else:
                    trajectory_snapshot.append(dict(item))
            else:
                trajectory_snapshot.append(item)
        if not replaced:
            trajectory_snapshot.append(step_snapshot)
        return trajectory_snapshot, step_snapshot

    def _register_agent_call_judge_step_ref(
        self,
        task_id,
        judge_key,
        step,
        trajectory=None,
    ):
        if not task_id or not judge_key or not isinstance(step, dict):
            return False
        with self._agent_call_judge_pending_lock:
            refs = self.agent_call_judge_step_refs[task_id].setdefault(judge_key, [])
            step_id = id(step)
            if any(ref.get("step_id") == step_id for ref in refs if isinstance(ref, dict)):
                return False
            refs.append(
                {
                    "step_ref": step,
                    "trajectory_ref": trajectory,
                    "step_id": step_id,
                }
            )
            stats = self.agent_call_judge_task_stats[task_id]
            stats["step_ref_registered"] = stats.get("step_ref_registered", 0) + 1
        return True

    def _register_agent_call_judge_final_step_refs(self, task_id, trajectories):
        registered = 0
        for trajectory in trajectories if isinstance(trajectories, list) else []:
            for step in self._trajectory_steps(trajectory):
                if not isinstance(step, dict):
                    continue
                judge_key = step.get("agent_call_judge_key")
                if judge_key in (None, ""):
                    continue
                if self._register_agent_call_judge_step_ref(
                    task_id,
                    str(judge_key),
                    step,
                    trajectory,
                ):
                    registered += 1
        return registered

    def _get_agent_call_judge_step_refs(self, task_id, judge_key):
        if not task_id or not judge_key:
            return []
        with self._agent_call_judge_pending_lock:
            refs = list(self.agent_call_judge_step_refs.get(task_id, {}).get(judge_key, []))
        return refs

    def _get_agent_call_judge_task_stats(self, task_id):
        with self._agent_call_judge_pending_lock:
            return self.agent_call_judge_task_stats[task_id]

    def _json_safe_agent_call_judge_eval_value(self, value):
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return self._json_safe_agent_call_judge_eval_value(value.detach().cpu().item())
            return value.detach().cpu().tolist()
        if isinstance(value, dict):
            return {
                str(key): self._json_safe_agent_call_judge_eval_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._json_safe_agent_call_judge_eval_value(item) for item in value]
        if isinstance(value, (str, int, bool)) or value is None:
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        try:
            json.dumps(value)
            return value
        except (TypeError, ValueError):
            return str(value)

    def _agent_call_judge_eval_digest(self, payload):
        safe_payload = self._json_safe_agent_call_judge_eval_value(payload)
        text = json.dumps(
            safe_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _agent_call_judge_eval_record_counter_snapshot(self):
        with self._agent_call_judge_eval_record_lock:
            return {
                "written": self.num_agent_call_judge_eval_record_written,
                "skipped": self.num_agent_call_judge_eval_record_skipped,
                "duplicate_skipped": self.num_agent_call_judge_eval_record_duplicate_skipped,
                "write_error": self.num_agent_call_judge_eval_record_write_error,
            }

    def _bump_agent_call_judge_eval_record_counter(self, task_id, counter_name):
        attr_name = f"num_agent_call_judge_eval_record_{counter_name}"
        with self._agent_call_judge_eval_record_lock:
            setattr(self, attr_name, int(getattr(self, attr_name, 0)) + 1)
        if task_id:
            with self._agent_call_judge_pending_lock:
                stats = self.agent_call_judge_task_stats[task_id]
                stats[f"eval_record_{counter_name}"] = (
                    stats.get(f"eval_record_{counter_name}", 0) + 1
                )

    def _make_agent_call_judge_eval_id(self, task_id, step):
        step = step if isinstance(step, dict) else {}
        canonical_path_id = self._get_step_canonical_path_id(step)
        runtime_path_id = self._get_step_runtime_path_id(step)
        step_uid = self._get_step_uid(step)
        executed_action_name = step.get("executed_action_name")
        return ":".join(
            str(value if value not in (None, "") else "none")
            for value in (
                task_id,
                canonical_path_id,
                runtime_path_id,
                step.get("step_idx"),
                executed_action_name,
                step_uid,
            )
        )

    def _build_agent_call_judge_eval_online_result(
        self,
        result,
        *,
        judge_future_total_sec=None,
    ):
        if not isinstance(result, dict):
            return None
        return {
            "source": result.get("source"),
            "verdict": result.get("verdict"),
            "issue_type": result.get("issue_type"),
            "new_contribution": result.get("new_contribution"),
            "termination_safe": result.get("termination_safe"),
            "error_type": result.get("error_type"),
            "fallback_used": bool(result.get("fallback_used", False)),
            "fallback_reason": result.get("fallback_reason"),
            "fallback_success": bool(result.get("fallback_success", False)),
            "latency_sec": result.get("latency_sec"),
            "judge_future_total_sec": judge_future_total_sec,
            "usage_prompt_tokens": result.get("prompt_tokens_api"),
            "usage_completion_tokens": result.get("completion_tokens_api"),
            "usage_total_tokens": result.get("total_tokens_api"),
        }

    def _build_agent_call_judge_eval_record(
        self,
        task_hash,
        task,
        trajectory,
        step,
        *,
        result=None,
        skip_reason=None,
        judge_future_total_sec=None,
    ):
        step = step if isinstance(step, dict) else {}
        trajectory = trajectory if isinstance(trajectory, list) else []
        self._normalize_step_execution_metadata(step)
        task_id = step.get("task_id", task_hash)
        task_text = self._get_task_text_for_agent_call_judge(task, limit=4000)
        task_digest = hashlib.sha256(str(task_text or "").encode("utf-8")).hexdigest()
        prompt_text = None
        if skip_reason is None:
            prompt_text = self._build_agent_call_judge_prompt(task, trajectory, step)
        process_card = self._get_step_process_card(step)
        agent_output_text = self._truncate_agent_call_judge_text(
            step.get("agent_output_text") or step.get("raw_agent_output_text") or "",
            self.agent_call_judge_step_chars,
        )
        path_length = len(trajectory)
        prefix_length = self._to_nullable_float(step.get("agent_call_judge_prefix_length"))
        if prefix_length is None:
            step_idx_value = self._to_nullable_float(step.get("step_idx"))
            prefix_length = int(step_idx_value) + 1 if step_idx_value is not None else path_length
        prefix_length = max(int(prefix_length or 0), 0)
        explicit_is_final_step = self._to_nullable_bool(
            step.get("agent_call_judge_is_actual_final_step")
        )
        is_final_step = (
            explicit_is_final_step
            if explicit_is_final_step is not None
            else bool(trajectory and step is trajectory[-1])
        )
        cleaned_step_data = (
            step.get("cleaned_step_data")
            or step.get("step_data")
            or step.get("agent_output_text")
        )
        eval_id = self._make_agent_call_judge_eval_id(task_id, step)
        payload_core = {
            "task_text": task_text,
            "task_digest": task_digest,
            "role_contract": self._get_agent_role_contract(step),
            "process_card": process_card,
            "agent_output_text": agent_output_text,
            "executed_action_name": step.get("executed_action_name"),
            "agent_call_judge_verdict": step.get("agent_call_judge_verdict"),
            "agent_call_judge_new_contribution": step.get("agent_call_judge_new_contribution"),
            "agent_call_judge_evidence_grounded": step.get("agent_call_judge_evidence_grounded"),
            "agent_call_judge_issue_type": step.get("agent_call_judge_issue_type"),
            "agent_call_judge_error_risk": step.get("agent_call_judge_error_risk"),
            "agent_call_judge_confidence": step.get("agent_call_judge_confidence"),
            "step_idx": step.get("step_idx"),
            "path_length": path_length,
            "prefix_length": prefix_length,
            "is_final_step": is_final_step,
            "judge_prompt_text": prompt_text,
        }
        metrics = step.get("metrics") if isinstance(step.get("metrics"), dict) else {}
        record = {
            "record_type": "agent_call_judge_eval_sample",
            "schema_version": "agent_call_judge_eval_v1",
            "created_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "eval_id": eval_id,
            "payload_hash": self._agent_call_judge_eval_digest(payload_core),
            "task_id": task_id,
            "task_hash": task_hash,
            "runtime_path_id": step.get("runtime_path_id"),
            "canonical_path_id": step.get("canonical_path_id"),
            "original_path_id": step.get("original_path_id"),
            "lineage_path_id": step.get("lineage_path_id"),
            "step_uid": self._get_step_uid(step),
            "step_idx": step.get("step_idx"),
            "path_length": path_length,
            "prefix_length": prefix_length,
            "is_final_step": is_final_step,
            "policy_action": step.get("action"),
            "executed_agent_role": step.get("executed_agent_role"),
            "executed_action_name": step.get("executed_action_name"),
            "role_contract": self._get_agent_role_contract(step),
            "task_text": task_text,
            "task_digest": task_digest,
            "process_card": process_card,
            "process_card_parse_ok": bool(step.get("process_card_parse_ok", False)),
            "process_card_raw": step.get("process_card_raw_text"),
            "agent_output_text": agent_output_text,
            "cleaned_step_data": cleaned_step_data,
            "previous_compact_context": step.get("previous_compact_context")
            or step.get("compact_context"),
            "candidate_answer": step.get("candidate_answer"),
            "final_answer": step.get("final_answer"),
            "task_correct": step.get("task_correct", metrics.get("correct")),
            "judge_model": self.agent_call_judge_model,
            "judge_fallback_model": self.agent_call_judge_fallback_model,
            "judge_prompt_version": "v1",
            "judge_schema_version": "v1",
            "skip_reason": skip_reason,
        }
        if self.agent_call_judge_eval_record_include_raw_output:
            record["raw_agent_output_text"] = step.get("raw_agent_output_text")
            record["raw_step_data"] = step.get("raw_step_data")
        if self.agent_call_judge_eval_record_include_judge_result:
            record["online_judge_result"] = self._build_agent_call_judge_eval_online_result(
                result,
                judge_future_total_sec=judge_future_total_sec,
            )
        if self.agent_call_judge_eval_record_include_prompt and prompt_text is not None:
            record["judge_prompt_text"] = prompt_text
            record["judge_prompt_hash"] = hashlib.sha256(
                prompt_text.encode("utf-8")
            ).hexdigest()
        return self._json_safe_agent_call_judge_eval_value(record)

    def _record_agent_call_judge_eval_sample(
        self,
        task_hash,
        task,
        trajectory,
        step,
        *,
        result=None,
        skip_reason=None,
        judge_future_total_sec=None,
    ):
        if not self.agent_call_judge_eval_record_enabled:
            return False
        if skip_reason is not None and self.agent_call_judge_eval_record_only_judged_steps:
            self._bump_agent_call_judge_eval_record_counter(task_hash, "skipped")
            return False
        try:
            record = self._build_agent_call_judge_eval_record(
                task_hash,
                task,
                trajectory,
                step,
                result=result,
                skip_reason=skip_reason,
                judge_future_total_sec=judge_future_total_sec,
            )
            eval_id = record.get("eval_id")
            with self._agent_call_judge_eval_record_lock:
                if eval_id in self._agent_call_judge_eval_record_seen:
                    self.num_agent_call_judge_eval_record_duplicate_skipped += 1
                    duplicate = True
                else:
                    duplicate = False
                if not duplicate:
                    max_records = self.agent_call_judge_eval_record_max_records
                    if (
                        max_records > 0
                        and self.num_agent_call_judge_eval_record_written >= max_records
                    ):
                        self.num_agent_call_judge_eval_record_skipped += 1
                        max_reached = True
                    else:
                        max_reached = False
                if duplicate or max_reached:
                    pass
                else:
                    output_path = self.agent_call_judge_eval_record_path
                    output_dir = os.path.dirname(output_path)
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                    with open(output_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    self._agent_call_judge_eval_record_seen.add(eval_id)
                    self.num_agent_call_judge_eval_record_written += 1
            if duplicate:
                with self._agent_call_judge_pending_lock:
                    stats = self.agent_call_judge_task_stats[task_hash]
                    stats["eval_record_duplicate_skipped"] = (
                        stats.get("eval_record_duplicate_skipped", 0) + 1
                    )
                return False
            if max_reached:
                if isinstance(step, dict):
                    step["agent_call_judge_eval_record_skip_reason"] = "max_records_reached"
                with self._agent_call_judge_pending_lock:
                    stats = self.agent_call_judge_task_stats[task_hash]
                    stats["eval_record_skipped"] = stats.get("eval_record_skipped", 0) + 1
                return False
            with self._agent_call_judge_pending_lock:
                stats = self.agent_call_judge_task_stats[task_hash]
                stats["eval_record_written"] = stats.get("eval_record_written", 0) + 1
            return True
        except Exception as exc:
            logger.warning("Agent-call judge eval record write failed: %s", exc)
            self._bump_agent_call_judge_eval_record_counter(task_hash, "write_error")
            return False

    def _record_agent_call_judge_eval_skipped_steps(self, task_hash, task, trajectories):
        if (
            not self.agent_call_judge_eval_record_enabled
            or self.agent_call_judge_eval_record_only_judged_steps
        ):
            return
        for trajectory in trajectories if isinstance(trajectories, list) else []:
            for step in self._trajectory_steps(trajectory):
                skip_reason = self._agent_call_judge_skip_reason(step)
                if skip_reason is None:
                    continue
                self._mark_agent_call_judge_skipped(step, skip_reason)
                self._record_agent_call_judge_eval_sample(
                    task_hash,
                    task,
                    trajectory,
                    step,
                    skip_reason=skip_reason,
                )

    def _pop_agent_call_judge_task_stats(self, task_id):
        with self._agent_call_judge_pending_lock:
            return dict(
                self.agent_call_judge_task_stats.pop(
                    task_id,
                    self._empty_agent_call_judge_task_stats(),
                )
            )

    def _cleanup_agent_call_judge_task_state(self, task_hash):
        with self._agent_call_judge_pending_lock:
            self.agent_call_judge_pending.pop(task_hash, None)
            self.agent_call_judge_pending_keys.pop(task_hash, None)
            self.agent_call_judge_step_refs.pop(task_hash, None)
            self.agent_call_judge_task_stats.pop(task_hash, None)

    def _is_agent_call_judge_path_finalize_mode(self):
        return self.agent_call_judge_async_mode == "path_finalize"

    def _is_agent_call_judge_action_complete_mode(self):
        return self.agent_call_judge_async_mode == "action_complete"

    def _agent_call_judge_worker(
        self,
        task,
        trajectory_snapshot,
        step_snapshot,
        task_id,
        judge_key,
        async_mode,
        submit_time=None,
    ):
        worker_start_time = time.monotonic()
        result = self._evaluate_agent_call_with_judge(
            task,
            trajectory_snapshot,
            step_snapshot,
            task_id,
        )
        result = result if isinstance(result, dict) else self._default_agent_call_judge_result("error")
        result["judge_key"] = judge_key
        result["async_mode"] = async_mode
        result["worker_start_time"] = worker_start_time
        if submit_time is not None:
            result["judge_queue_wait_sec"] = max(
                worker_start_time - self._to_float(submit_time, worker_start_time),
                0.0,
            )
        result["complete_time"] = time.monotonic()
        return result

    def _resolve_agent_call_judge_submit_stage(self, records, summary_extra=None, async_mode=None):
        stages = []
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            pending_item = record.get("pending_item")
            if not isinstance(pending_item, dict):
                continue
            submit_stage = pending_item.get("submit_stage")
            if submit_stage not in (None, ""):
                stages.append(str(submit_stage))
        unique_stages = sorted(set(stages))
        if len(unique_stages) == 1:
            return unique_stages[0]
        if len(unique_stages) > 1:
            return "mixed"
        summary_extra = summary_extra if isinstance(summary_extra, dict) else {}
        submit_stage = summary_extra.get("agent_call_judge_submit_stage")
        if submit_stage not in (None, ""):
            return str(submit_stage)
        return "unknown"

    def _print_agent_call_judge_duplicate_submit_probe(
        self,
        *,
        task_id,
        path_id,
        canonical_path_id,
        original_path_id,
        step_idx,
        step_uid,
        judge_key,
        step,
        duplicate_reason,
        existing_step_submitted,
        key_in_pending,
        original_key_in_pending,
        step_has_judge_key,
        old_judge_key,
        new_judge_key,
        diagnostic_original_judge_key,
        runtime_path_id=None,
        lineage_path_id=None,
        submit_stage="path_finalize",
    ):
        try:
            self._print_probe(
                "agent_call_judge_duplicate_submit",
                task_id=task_id,
                path_id=str(path_id) if path_id is not None else None,
                canonical_path_id=str(canonical_path_id) if canonical_path_id is not None else None,
                runtime_path_id=runtime_path_id,
                original_path_id=original_path_id,
                lineage_path_id=lineage_path_id,
                step_idx=step_idx,
                step_uid=step_uid,
                judge_key=judge_key,
                action=step.get("action") if isinstance(step, dict) else None,
                executed_agent_role=step.get("executed_agent_role") if isinstance(step, dict) else None,
                executed_action_name=step.get("executed_action_name") if isinstance(step, dict) else None,
                agent_call_judge_async_mode=self.agent_call_judge_async_mode,
                submit_stage=submit_stage,
                agent_call_judge_submit_stage=submit_stage,
                duplicate_reason=duplicate_reason,
                existing_step_submitted=existing_step_submitted,
                key_in_pending=key_in_pending,
                original_key_in_pending=original_key_in_pending,
                step_has_judge_key=step_has_judge_key,
                old_judge_key=old_judge_key,
                new_judge_key=new_judge_key,
                diagnostic_original_judge_key=diagnostic_original_judge_key,
                would_collide_if_original_path_id_used=bool(original_key_in_pending),
            )
        except Exception as exc:
            logger.warning("Agent-call judge duplicate submit probe failed: %s", exc)

    def _submit_agent_call_judge_async(self, task, trajectory, step, task_id, path_id, step_idx):
        if (
            not self.enable_agent_call_judge
            or self.agent_call_judge_async_mode != "action"
            or not isinstance(step, dict)
        ):
            return False

        stats = self._get_agent_call_judge_task_stats(task_id)
        step.setdefault("task_id", task_id)
        canonical_path_id = self._get_step_canonical_path_id(step, path_id)
        original_path_id = self._get_step_original_path_id(step)
        step["path_id"] = canonical_path_id
        step["canonical_path_id"] = canonical_path_id
        step.setdefault("step_idx", step_idx)
        self._attach_agent_call_judge_reward_state(step, trajectory, step_idx)
        self._normalize_step_execution_metadata(step)
        skip_reason = self._agent_call_judge_skip_reason(step)
        if skip_reason is not None:
            self._mark_agent_call_judge_skipped(step, skip_reason)
            with self._agent_call_judge_pending_lock:
                stats["skipped"] = stats.get("skipped", 0) + 1
            return False

        executed_action_name = step.get("executed_action_name")
        step_uid = self._get_step_uid(step)
        judge_key = self._make_agent_call_judge_key(
            task_id,
            canonical_path_id,
            step_idx,
            executed_action_name,
            step_uid=step_uid,
        )
        diagnostic_original_judge_key = self._make_original_agent_call_judge_key_for_step(
            task_id,
            step,
        )
        old_judge_key = step.get("agent_call_judge_key")
        step_has_judge_key = old_judge_key is not None
        step["agent_call_judge_key"] = judge_key

        with self._agent_call_judge_pending_lock:
            stats["eligible"] = stats.get("eligible", 0) + 1
            existing_step_submitted = step.get("agent_call_judge_submitted") is True
            key_in_pending = judge_key in self.agent_call_judge_pending_keys[task_id]
            original_key_in_pending = bool(
                diagnostic_original_judge_key
                and any(
                    item.get("diagnostic_original_judge_key") == diagnostic_original_judge_key
                    for item in self.agent_call_judge_pending.get(task_id, [])
                )
            )
            if step.get("agent_call_judge_submitted") is True:
                stats["duplicate_submit"] = stats.get("duplicate_submit", 0) + 1
                duplicate_reason = (
                    "judge_key_conflict"
                    if step_has_judge_key and old_judge_key != judge_key
                    else "step_already_submitted"
                )
                self._print_agent_call_judge_duplicate_submit_probe(
                    task_id=task_id,
                    path_id=canonical_path_id,
                    canonical_path_id=canonical_path_id,
                    original_path_id=original_path_id,
                    step_idx=step_idx,
                    step_uid=step_uid,
                    judge_key=judge_key,
                    step=step,
                    duplicate_reason=duplicate_reason,
                    existing_step_submitted=existing_step_submitted,
                    key_in_pending=key_in_pending,
                    original_key_in_pending=original_key_in_pending,
                    step_has_judge_key=step_has_judge_key,
                    old_judge_key=old_judge_key,
                    new_judge_key=judge_key,
                    diagnostic_original_judge_key=diagnostic_original_judge_key,
                    submit_stage="action",
                )
                return False
            if key_in_pending:
                stats["duplicate_submit"] = stats.get("duplicate_submit", 0) + 1
                step["agent_call_judge_submitted"] = True
                duplicate_reason = (
                    "judge_key_conflict"
                    if step_has_judge_key and old_judge_key != judge_key
                    else "judge_key_already_pending"
                )
                self._print_agent_call_judge_duplicate_submit_probe(
                    task_id=task_id,
                    path_id=canonical_path_id,
                    canonical_path_id=canonical_path_id,
                    original_path_id=original_path_id,
                    step_idx=step_idx,
                    step_uid=step_uid,
                    judge_key=judge_key,
                    step=step,
                    duplicate_reason=duplicate_reason,
                    existing_step_submitted=existing_step_submitted,
                    key_in_pending=key_in_pending,
                    original_key_in_pending=original_key_in_pending,
                    step_has_judge_key=step_has_judge_key,
                    old_judge_key=old_judge_key,
                    new_judge_key=judge_key,
                    diagnostic_original_judge_key=diagnostic_original_judge_key,
                    submit_stage="action",
                )
                return False

            executor = getattr(self, "agent_call_judge_executor", None)
            if executor is None:
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False

            trajectory_snapshot, step_snapshot = self._snapshot_agent_call_judge_inputs(
                trajectory,
                step,
            )
            submit_time = time.monotonic()
            try:
                future = executor.submit(
                    self._agent_call_judge_worker,
                    task,
                    trajectory_snapshot,
                    step_snapshot,
                    task_id,
                    judge_key,
                    self.agent_call_judge_async_mode,
                    submit_time,
                )
            except Exception as exc:
                logger.warning("Agent-call judge submit failed: %s", exc)
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False
            pending_item = {
                "task_id": task_id,
                "path_id": canonical_path_id,
                "canonical_path_id": canonical_path_id,
                "original_path_id": original_path_id,
                "step_idx": step_idx,
                "step_uid": step_uid,
                "judge_key": judge_key,
                "diagnostic_original_judge_key": diagnostic_original_judge_key,
                "future": future,
                "step_ref": step,
                "trajectory_ref": trajectory,
                "eval_trajectory_snapshot": trajectory_snapshot,
                "eval_step_snapshot": step_snapshot,
                "submit_time": submit_time,
                "submit_stage": "action",
                "action": step.get("action"),
                "executed_agent_role": step.get("executed_agent_role"),
                "executed_action_name": executed_action_name,
            }
            self.agent_call_judge_pending[task_id].append(pending_item)
            self.agent_call_judge_pending_keys[task_id].add(judge_key)
            stats["submitted"] = stats.get("submitted", 0) + 1

        step["agent_call_judge_selected"] = True
        step["agent_call_judge_submitted"] = True
        self._print_probe(
            "agent_call_judge_submit",
            task_id=task_id,
            path_id=canonical_path_id,
            canonical_path_id=canonical_path_id,
            original_path_id=original_path_id,
            step_idx=step_idx,
            step_uid=step_uid,
            judge_key=judge_key,
            action=step.get("action"),
            executed_agent_role=step.get("executed_agent_role"),
            executed_action_name=executed_action_name,
            async_mode=self.agent_call_judge_async_mode,
            agent_call_judge_async_mode=self.agent_call_judge_async_mode,
            submit_stage="action",
            agent_call_judge_submit_stage="action",
            submit_time=submit_time,
        )
        return True

    def _submit_agent_call_judge_action_complete_async(
        self,
        task,
        trajectory,
        step,
        task_id,
        runtime_path_id,
        step_idx,
        *,
        submit_stage="action_complete",
    ):
        if (
            not self.enable_agent_call_judge
            or not self._is_agent_call_judge_action_complete_mode()
            or not isinstance(step, dict)
        ):
            return False

        stats = self._get_agent_call_judge_task_stats(task_id)
        step.setdefault("task_id", task_id)
        runtime_path_id = self._get_step_runtime_path_id(step, runtime_path_id)
        original_path_id = self._get_step_original_path_id(step)
        lineage_path_id = self._get_step_lineage_path_id(step)
        step.setdefault("runtime_path_id", runtime_path_id)
        step.setdefault("step_idx", step_idx)
        self._attach_agent_call_judge_reward_state(step, trajectory, step_idx)
        step_uid = self._ensure_agent_call_judge_step_uid(
            step,
            task_id,
            runtime_path_id=runtime_path_id,
            step_idx=step_idx,
        )
        self._normalize_step_execution_metadata(step)
        prefix_length = int(self._to_float(step_idx, self._to_float(step.get("step_idx"), 0))) + 1
        terminal_action = str(step.get("executed_action_name") or "").strip().lower()
        is_actual_final_step = bool(
            step.get("done")
            or step.get("finalized")
            or terminal_action in {"terminate", "final"}
        )
        step["agent_call_judge_prefix_length"] = max(prefix_length, 1)
        step["agent_call_judge_is_actual_final_step"] = is_actual_final_step
        if is_actual_final_step:
            step["agent_call_judge_final_path_length"] = max(
                len(self._trajectory_steps(trajectory)),
                step["agent_call_judge_prefix_length"],
            )
        skip_reason = self._agent_call_judge_skip_reason(step)
        if skip_reason is not None:
            self._mark_agent_call_judge_skipped(step, skip_reason)
            with self._agent_call_judge_pending_lock:
                stats["skipped"] = stats.get("skipped", 0) + 1
            return False

        executed_action_name = step.get("executed_action_name")
        judge_key = self._make_agent_call_judge_action_complete_key_for_step(
            task_id,
            step,
            runtime_path_id,
        )
        diagnostic_original_judge_key = self._make_original_agent_call_judge_key_for_step(
            task_id,
            step,
        )
        old_judge_key = step.get("agent_call_judge_key")
        step_has_judge_key = old_judge_key is not None

        with self._agent_call_judge_pending_lock:
            stats["eligible"] = stats.get("eligible", 0) + 1
            if (
                self.agent_call_judge_selection_mode != "full"
                and self.agent_call_judge_budget_per_task > 0
                and stats.get("submitted", 0) >= self.agent_call_judge_budget_per_task
            ):
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False

            existing_step_submitted = step.get("agent_call_judge_submitted") is True
            key_in_pending = judge_key in self.agent_call_judge_pending_keys[task_id]
            same_step_uid_submitted = bool(
                step_uid
                and any(
                    item.get("step_uid") == step_uid
                    for item in self.agent_call_judge_pending.get(task_id, [])
                )
            )
            original_key_in_pending = bool(
                diagnostic_original_judge_key
                and any(
                    item.get("diagnostic_original_judge_key") == diagnostic_original_judge_key
                    for item in self.agent_call_judge_pending.get(task_id, [])
                )
            )
            if old_judge_key is not None and old_judge_key != judge_key:
                stats["duplicate_submit"] = stats.get("duplicate_submit", 0) + 1
                refs = self.agent_call_judge_step_refs[task_id].setdefault(old_judge_key, [])
                if not any(ref.get("step_id") == id(step) for ref in refs if isinstance(ref, dict)):
                    refs.append(
                        {
                            "step_ref": step,
                            "trajectory_ref": trajectory,
                            "step_id": id(step),
                        }
                    )
                    stats["step_ref_registered"] = stats.get("step_ref_registered", 0) + 1
                self._print_agent_call_judge_duplicate_submit_probe(
                    task_id=task_id,
                    path_id=runtime_path_id,
                    canonical_path_id=step.get("canonical_path_id"),
                    runtime_path_id=runtime_path_id,
                    original_path_id=original_path_id,
                    lineage_path_id=lineage_path_id,
                    step_idx=step_idx,
                    step_uid=step_uid,
                    judge_key=judge_key,
                    step=step,
                    duplicate_reason="judge_key_conflict",
                    existing_step_submitted=existing_step_submitted,
                    key_in_pending=key_in_pending,
                    original_key_in_pending=original_key_in_pending,
                    step_has_judge_key=step_has_judge_key,
                    old_judge_key=old_judge_key,
                    new_judge_key=judge_key,
                    diagnostic_original_judge_key=diagnostic_original_judge_key,
                    submit_stage=submit_stage,
                )
                return False
            if existing_step_submitted or key_in_pending or same_step_uid_submitted:
                stats["duplicate_submit"] = stats.get("duplicate_submit", 0) + 1
                step["agent_call_judge_key"] = old_judge_key or judge_key
                step["agent_call_judge_submitted"] = True
                refs = self.agent_call_judge_step_refs[task_id].setdefault(
                    step["agent_call_judge_key"],
                    [],
                )
                if not any(ref.get("step_id") == id(step) for ref in refs if isinstance(ref, dict)):
                    refs.append(
                        {
                            "step_ref": step,
                            "trajectory_ref": trajectory,
                            "step_id": id(step),
                        }
                    )
                    stats["step_ref_registered"] = stats.get("step_ref_registered", 0) + 1
                duplicate_reason = (
                    "step_already_submitted"
                    if existing_step_submitted
                    else ("same_step_uid_already_pending" if same_step_uid_submitted else "judge_key_already_pending")
                )
                self._print_agent_call_judge_duplicate_submit_probe(
                    task_id=task_id,
                    path_id=runtime_path_id,
                    canonical_path_id=step.get("canonical_path_id"),
                    runtime_path_id=runtime_path_id,
                    original_path_id=original_path_id,
                    lineage_path_id=lineage_path_id,
                    step_idx=step_idx,
                    step_uid=step_uid,
                    judge_key=judge_key,
                    step=step,
                    duplicate_reason=duplicate_reason,
                    existing_step_submitted=existing_step_submitted,
                    key_in_pending=key_in_pending,
                    original_key_in_pending=original_key_in_pending,
                    step_has_judge_key=step_has_judge_key,
                    old_judge_key=old_judge_key,
                    new_judge_key=judge_key,
                    diagnostic_original_judge_key=diagnostic_original_judge_key,
                    submit_stage=submit_stage,
                )
                return False

            executor = getattr(self, "agent_call_judge_executor", None)
            if executor is None:
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False

            step["agent_call_judge_key"] = judge_key
            step["agent_call_judge_selected"] = True
            step["agent_call_judge_submitted"] = True
            pending_item = {
                "task_id": task_id,
                "path_id": runtime_path_id,
                "runtime_path_id": runtime_path_id,
                "canonical_path_id": step.get("canonical_path_id"),
                "original_path_id": original_path_id,
                "lineage_path_id": lineage_path_id,
                "step_idx": step_idx,
                "step_uid": step_uid,
                "judge_key": judge_key,
                "diagnostic_original_judge_key": diagnostic_original_judge_key,
                "future": None,
                "step_ref": step,
                "trajectory_ref": trajectory,
                "eval_trajectory_snapshot": None,
                "eval_step_snapshot": None,
                "submit_time": None,
                "submit_stage": submit_stage,
                "action": step.get("action"),
                "executed_agent_role": step.get("executed_agent_role"),
                "executed_action_name": executed_action_name,
            }
            self.agent_call_judge_pending[task_id].append(pending_item)
            self.agent_call_judge_pending_keys[task_id].add(judge_key)
            stats["submitted"] = stats.get("submitted", 0) + 1
            if submit_stage == "action_complete":
                stats["action_complete_submitted"] = stats.get("action_complete_submitted", 0) + 1
            elif submit_stage == "action_complete_fallback_path_finalize":
                stats["action_complete_fallback_submit"] = (
                    stats.get("action_complete_fallback_submit", 0) + 1
                )
        self._register_agent_call_judge_step_ref(task_id, judge_key, step, trajectory)

        trajectory_snapshot, step_snapshot = self._snapshot_agent_call_judge_inputs(
            trajectory,
            step,
        )
        pending_item["eval_trajectory_snapshot"] = trajectory_snapshot
        pending_item["eval_step_snapshot"] = step_snapshot
        submit_time = time.monotonic()
        try:
            future = executor.submit(
                self._agent_call_judge_worker,
                task,
                trajectory_snapshot,
                step_snapshot,
                task_id,
                judge_key,
                self.agent_call_judge_async_mode,
                submit_time,
            )
        except Exception as exc:
            logger.warning("Agent-call judge submit failed: %s", exc)
            with self._agent_call_judge_pending_lock:
                if pending_item in self.agent_call_judge_pending.get(task_id, []):
                    self.agent_call_judge_pending[task_id].remove(pending_item)
                self.agent_call_judge_pending_keys[task_id].discard(judge_key)
                stats = self.agent_call_judge_task_stats[task_id]
                stats["submitted"] = max(stats.get("submitted", 1) - 1, 0)
                stats["skipped"] = stats.get("skipped", 0) + 1
            step["agent_call_judge_submitted"] = False
            return False

        with self._agent_call_judge_pending_lock:
            pending_item["future"] = future
            pending_item["submit_time"] = submit_time

        self._print_probe(
            "agent_call_judge_submit",
            task_id=task_id,
            path_id=runtime_path_id,
            runtime_path_id=runtime_path_id,
            canonical_path_id=step.get("canonical_path_id"),
            original_path_id=original_path_id,
            lineage_path_id=lineage_path_id,
            step_idx=step_idx,
            step_uid=step_uid,
            judge_key=judge_key,
            action=step.get("action"),
            executed_agent_role=step.get("executed_agent_role"),
            executed_action_name=executed_action_name,
            async_mode=self.agent_call_judge_async_mode,
            agent_call_judge_async_mode=self.agent_call_judge_async_mode,
            async_mode_raw=self.agent_call_judge_async_mode_raw,
            async_mode_resolved=self.agent_call_judge_async_mode,
            agent_call_judge_async_mode_raw=self.agent_call_judge_async_mode_raw,
            agent_call_judge_async_mode_resolved=self.agent_call_judge_async_mode,
            submit_stage=submit_stage,
            agent_call_judge_submit_stage=submit_stage,
            submit_time=submit_time,
        )
        return True

    def _submit_agent_call_judge_path_finalize_async(
        self,
        task,
        trajectory,
        step,
        task_id,
        runtime_path_id,
        step_idx,
    ):
        if (
            not self.enable_agent_call_judge
            or not self._is_agent_call_judge_path_finalize_mode()
            or not isinstance(step, dict)
        ):
            return False

        stats = self._get_agent_call_judge_task_stats(task_id)
        step.setdefault("task_id", task_id)
        runtime_path_id = self._get_step_runtime_path_id(step, runtime_path_id)
        original_path_id = self._get_step_original_path_id(step)
        lineage_path_id = self._get_step_lineage_path_id(step)
        step.setdefault("runtime_path_id", runtime_path_id)
        step.setdefault("step_idx", step_idx)
        self._attach_agent_call_judge_reward_state(step, trajectory, step_idx)
        self._normalize_step_execution_metadata(step)
        skip_reason = self._agent_call_judge_skip_reason(step)
        if skip_reason is not None:
            self._mark_agent_call_judge_skipped(step, skip_reason)
            with self._agent_call_judge_pending_lock:
                stats["skipped"] = stats.get("skipped", 0) + 1
            return False

        executed_action_name = step.get("executed_action_name")
        step_uid = self._get_step_uid(step)
        judge_key = self._make_agent_call_judge_runtime_key_for_step(
            task_id,
            step,
            runtime_path_id,
        )
        diagnostic_original_judge_key = self._make_original_agent_call_judge_key_for_step(
            task_id,
            step,
        )
        old_judge_key = step.get("agent_call_judge_key")
        step_has_judge_key = old_judge_key is not None

        with self._agent_call_judge_pending_lock:
            stats["eligible"] = stats.get("eligible", 0) + 1
            if (
                self.agent_call_judge_selection_mode != "full"
                and self.agent_call_judge_budget_per_task > 0
                and stats.get("submitted", 0) >= self.agent_call_judge_budget_per_task
            ):
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False

            existing_step_submitted = step.get("agent_call_judge_submitted") is True
            key_in_pending = judge_key in self.agent_call_judge_pending_keys[task_id]
            original_key_in_pending = bool(
                diagnostic_original_judge_key
                and any(
                    item.get("diagnostic_original_judge_key") == diagnostic_original_judge_key
                    for item in self.agent_call_judge_pending.get(task_id, [])
                )
            )
            if old_judge_key is not None and old_judge_key != judge_key:
                stats["duplicate_submit"] = stats.get("duplicate_submit", 0) + 1
                self._print_agent_call_judge_duplicate_submit_probe(
                    task_id=task_id,
                    path_id=runtime_path_id,
                    canonical_path_id=None,
                    runtime_path_id=runtime_path_id,
                    original_path_id=original_path_id,
                    lineage_path_id=lineage_path_id,
                    step_idx=step_idx,
                    step_uid=step_uid,
                    judge_key=judge_key,
                    step=step,
                    duplicate_reason="judge_key_conflict",
                    existing_step_submitted=existing_step_submitted,
                    key_in_pending=key_in_pending,
                    original_key_in_pending=original_key_in_pending,
                    step_has_judge_key=step_has_judge_key,
                    old_judge_key=old_judge_key,
                    new_judge_key=judge_key,
                    diagnostic_original_judge_key=diagnostic_original_judge_key,
                    submit_stage="path_finalize",
                )
                return False
            if existing_step_submitted or key_in_pending:
                stats["duplicate_submit"] = stats.get("duplicate_submit", 0) + 1
                if key_in_pending:
                    step["agent_call_judge_submitted"] = True
                duplicate_reason = (
                    "step_already_submitted"
                    if existing_step_submitted
                    else "judge_key_already_pending"
                )
                self._print_agent_call_judge_duplicate_submit_probe(
                    task_id=task_id,
                    path_id=runtime_path_id,
                    canonical_path_id=None,
                    runtime_path_id=runtime_path_id,
                    original_path_id=original_path_id,
                    lineage_path_id=lineage_path_id,
                    step_idx=step_idx,
                    step_uid=step_uid,
                    judge_key=judge_key,
                    step=step,
                    duplicate_reason=duplicate_reason,
                    existing_step_submitted=existing_step_submitted,
                    key_in_pending=key_in_pending,
                    original_key_in_pending=original_key_in_pending,
                    step_has_judge_key=step_has_judge_key,
                    old_judge_key=old_judge_key,
                    new_judge_key=judge_key,
                    diagnostic_original_judge_key=diagnostic_original_judge_key,
                    submit_stage="path_finalize",
                )
                return False

            executor = getattr(self, "agent_call_judge_executor", None)
            if executor is None:
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False

            trajectory_snapshot, step_snapshot = self._snapshot_agent_call_judge_inputs(
                trajectory,
                step,
            )
            submit_time = time.monotonic()
            try:
                future = executor.submit(
                    self._agent_call_judge_worker,
                    task,
                    trajectory_snapshot,
                    step_snapshot,
                    task_id,
                    judge_key,
                    self.agent_call_judge_async_mode,
                    submit_time,
                )
            except Exception as exc:
                logger.warning("Agent-call judge submit failed: %s", exc)
                stats["skipped"] = stats.get("skipped", 0) + 1
                return False

            step["agent_call_judge_key"] = judge_key
            pending_item = {
                "task_id": task_id,
                "path_id": runtime_path_id,
                "runtime_path_id": runtime_path_id,
                "canonical_path_id": None,
                "original_path_id": original_path_id,
                "lineage_path_id": lineage_path_id,
                "step_idx": step_idx,
                "step_uid": step_uid,
                "judge_key": judge_key,
                "diagnostic_original_judge_key": diagnostic_original_judge_key,
                "future": future,
                "step_ref": step,
                "trajectory_ref": trajectory,
                "eval_trajectory_snapshot": trajectory_snapshot,
                "eval_step_snapshot": step_snapshot,
                "submit_time": submit_time,
                "submit_stage": "path_finalize",
                "action": step.get("action"),
                "executed_agent_role": step.get("executed_agent_role"),
                "executed_action_name": executed_action_name,
            }
            self.agent_call_judge_pending[task_id].append(pending_item)
            self.agent_call_judge_pending_keys[task_id].add(judge_key)
            stats["submitted"] = stats.get("submitted", 0) + 1

        step["agent_call_judge_selected"] = True
        step["agent_call_judge_submitted"] = True
        self._print_probe(
            "agent_call_judge_submit",
            task_id=task_id,
            path_id=runtime_path_id,
            runtime_path_id=runtime_path_id,
            canonical_path_id=None,
            original_path_id=original_path_id,
            lineage_path_id=lineage_path_id,
            step_idx=step_idx,
            step_uid=step_uid,
            judge_key=judge_key,
            action=step.get("action"),
            executed_agent_role=step.get("executed_agent_role"),
            executed_action_name=executed_action_name,
            async_mode=self.agent_call_judge_async_mode,
            agent_call_judge_async_mode=self.agent_call_judge_async_mode,
            async_mode_raw=self.agent_call_judge_async_mode_raw,
            async_mode_resolved=self.agent_call_judge_async_mode,
            agent_call_judge_async_mode_raw=self.agent_call_judge_async_mode_raw,
            agent_call_judge_async_mode_resolved=self.agent_call_judge_async_mode,
            submit_stage="path_finalize",
            agent_call_judge_submit_stage="path_finalize",
            submit_time=submit_time,
        )
        return True

    def _default_agent_call_judge_result(
        self,
        source,
        reason="",
        prompt_chars=0,
        completion_chars=0,
        latency_sec=0.0,
        error_type=None,
        request_max_tokens=None,
        retry_count=0,
        retry_max_tokens=None,
        model_name=None,
    ):
        model_name = str(model_name or self.agent_call_judge_model)
        prompt_tokens_char = self._estimate_tokens_from_text(" " * int(prompt_chars or 0))
        completion_tokens_char = (
            self._estimate_tokens_from_text(" " * int(completion_chars or 0))
            if completion_chars
            else 0
        )
        cost_char = self._estimate_cost_from_tokens(
            prompt_tokens_char,
            completion_tokens_char,
            self.agent_call_judge_input_price_per_1k,
            self.agent_call_judge_output_price_per_1k,
        )
        resolved_error_type = (
            error_type if error_type is not None else (source if source in ("error", "timeout") else None)
        )
        return {
            "source": source,
            "model": model_name,
            "verdict": "neutral",
            "model_verdict": "neutral",
            "derived_verdict": "neutral",
            "necessary": False,
            "role_aligned": False,
            "evidence_grounded": False,
            "new_contribution": "weak",
            "termination_safe": None,
            "reason": self._truncate_agent_call_judge_text(reason, 80),
            "prompt_chars": int(prompt_chars or 0),
            "completion_chars": int(completion_chars or 0),
            "prompt_tokens_api": None,
            "completion_tokens_api": None,
            "total_tokens_api": None,
            "cost_api_est": None,
            "prompt_tokens_char_est": prompt_tokens_char,
            "completion_tokens_char_est": completion_tokens_char,
            "total_tokens_char_est": prompt_tokens_char + completion_tokens_char,
            "cost_char_est": cost_char,
            "latency_sec": self._to_float(latency_sec, 0.0),
            "api_wall_sec": self._to_float(latency_sec, 0.0),
            "timeout_sec": self.agent_call_judge_timeout_sec,
            "timeout_violation": False,
            "enable_thinking": False if self._requires_non_reasoning_options(model_name) else None,
            "reasoning_effort": "none" if self._requires_non_reasoning_options(model_name) else None,
            "agent_call_judge_reasoning_effort": "none"
            if self._requires_non_reasoning_options(model_name)
            else None,
            "response_format": "json_object",
            "reasoning_tokens": None,
            "finish_reason": None,
            "content_len": int(completion_chars or 0),
            "warning_type": None,
            "request_max_tokens": int(
                request_max_tokens
                if request_max_tokens is not None
                else self.agent_call_judge_max_tokens
            ),
            "retry_count": int(retry_count or 0),
            "retry_max_tokens": int(
                retry_max_tokens
                if retry_max_tokens is not None
                else self._get_agent_call_judge_retry_max_tokens()
            ),
            "error_type": resolved_error_type,
            "issue_type": resolved_error_type or ("judge_error" if source == "error" else source),
            "attempt_error_types": [resolved_error_type]
            if resolved_error_type in (
                "length_truncated",
                "empty_content",
                "json_parse_error",
                "abort",
                "api_error",
                "timeout",
                "timeout_deadline_exceeded",
                "reasoning_leak",
                "token_abnormal",
                "provider_wrong_content",
                "schema_error",
            )
            else [],
            "reward": 0.0,
        }

    def _estimate_process_card_cost_for_step(self, step):
        if not isinstance(step, dict):
            return None, None
        if self._is_agent_call_judge_forced_terminate_step(step):
            return None, "synthetic"
        if not bool(step.get("process_card_parse_ok", False)):
            return None, "fallback"
        card = self._get_step_process_card(step)
        if not card:
            return None, "fallback"
        raw_text = step.get("process_card_raw_text")
        if not raw_text:
            raw_text = json.dumps(card, ensure_ascii=False)
        input_tokens = self._estimate_tokens_from_text(
            " " * self.process_card_instruction_chars_est
        )
        output_tokens = self._estimate_tokens_from_text(raw_text)
        cost = self._estimate_cost_from_tokens(
            input_tokens,
            output_tokens,
            self.main_model_input_price_per_1k,
            self.main_model_output_price_per_1k,
        )
        fields = {
            "process_card_instruction_chars_est": self.process_card_instruction_chars_est,
            "process_card_input_tokens_est": input_tokens,
            "process_card_output_tokens_est": output_tokens,
            "process_card_total_tokens_est": input_tokens + output_tokens,
            "process_card_cost_est": cost,
        }
        step.update(fields)
        return fields, None

    def _estimate_process_card_cost_summary(self, trajectories):
        summary = {
            "process_card_steps": 0,
            "synthetic_process_card_steps": 0,
            "fallback_process_card_steps": 0,
            "process_card_input_tokens_est": 0,
            "process_card_output_tokens_est": 0,
            "process_card_total_tokens_est": 0,
            "process_card_cost_est": 0.0,
        }
        for trajectory in trajectories or []:
            if not isinstance(trajectory, list):
                continue
            for step in trajectory:
                fields, skipped_reason = self._estimate_process_card_cost_for_step(step)
                if not fields:
                    if skipped_reason == "synthetic":
                        summary["synthetic_process_card_steps"] += 1
                    elif skipped_reason == "fallback":
                        summary["fallback_process_card_steps"] += 1
                    continue
                summary["process_card_steps"] += 1
                summary["process_card_input_tokens_est"] += fields["process_card_input_tokens_est"]
                summary["process_card_output_tokens_est"] += fields["process_card_output_tokens_est"]
                summary["process_card_total_tokens_est"] += fields["process_card_total_tokens_est"]
                summary["process_card_cost_est"] += fields["process_card_cost_est"]
        return summary

    def _select_agent_call_judge_steps(self, trajectories):
        if not self.enable_agent_call_judge:
            return []
        mode = self.agent_call_judge_selection_mode
        if mode == "none":
            return []
        valid_trajectories = [
            trajectory for trajectory in (trajectories or []) if isinstance(trajectory, list) and trajectory
        ]
        for trajectory in valid_trajectories:
            for step in trajectory:
                skip_reason = self._agent_call_judge_skip_reason(step)
                if skip_reason is not None:
                    self._mark_agent_call_judge_skipped(step, skip_reason)
        if mode == "full":
            return [
                (trajectory, step)
                for trajectory in valid_trajectories
                for step in trajectory
                if self._is_judgeable_real_agent_call_step(step)
            ]
        if self.agent_call_judge_budget_per_task <= 0:
            return []

        selected = []
        seen = set()
        budget = self.agent_call_judge_budget_per_task

        def add_candidate(trajectory, step):
            if len(selected) >= budget or not isinstance(step, dict):
                return
            if not self._is_judgeable_real_agent_call_step(step):
                return
            key = (
                id(step),
                self._get_step_canonical_path_id(step),
                step.get("step_idx"),
            )
            if key in seen:
                return
            seen.add(key)
            selected.append((trajectory, step))

        def step_delta(step):
            return self._to_float(
                step.get("delta", step.get("improvement", step.get("progress", 0.0))),
                default=0.0,
            )

        def budget_score(trajectory, step):
            final_raw_reward = self._to_float(
                trajectory[-1].get("raw_reward", trajectory[-1].get("reward", 0.0)),
                default=0.0,
            )
            delta = step_delta(step)
            card = self._get_step_process_card(step)
            contribution = str(card.get("new_contribution") or "").lower()
            remaining_risk = str(card.get("remaining_risk") or "").lower()
            score = 1.0 if bool(step.get("process_card_parse_ok", False)) else 0.0
            if final_raw_reward <= 0.0:
                score += max(-delta, 0.0) * 4.0
                if contribution in ("none", "weak") or "risk" in remaining_risk:
                    score += 0.5
            else:
                score += max(delta, 0.0) * 4.0
                if contribution == "good" or bool(card.get("ready_to_terminate") == "yes"):
                    score += 0.5
            return score

        for trajectory in valid_trajectories:
            candidates = [
                step for step in trajectory if self._is_judgeable_real_agent_call_step(step)
            ]
            if not candidates:
                continue
            preferred = candidates[-1]
            if self._is_agent_call_judge_forced_terminate_step(trajectory[-1]):
                preferred = candidates[-1]
            elif len(candidates) > 1:
                preferred = max(candidates, key=lambda item: budget_score(trajectory, item))
            add_candidate(trajectory, preferred)

        ranked_steps = []
        for trajectory in valid_trajectories:
            for step in trajectory:
                if not self._is_judgeable_real_agent_call_step(step):
                    continue
                ranked_steps.append((budget_score(trajectory, step), trajectory, step))
        for _, trajectory, step in sorted(ranked_steps, key=lambda item: item[0], reverse=True):
            add_candidate(trajectory, step)
            if len(selected) >= budget:
                break
        return selected

    def _get_agent_call_judge_retry_max_tokens(self):
        return max(
            int(self.agent_call_judge_retry_max_tokens),
            int(self.agent_call_judge_max_tokens),
        )

    def _get_agent_call_judge_retry_request_max_tokens(self, error_type):
        if error_type == "length_truncated":
            return self._get_agent_call_judge_retry_max_tokens()
        return int(self.agent_call_judge_max_tokens)

    def _is_agent_call_judge_timeout_exception(self, exc):
        exc_text = str(exc or "").lower()
        exc_name = exc.__class__.__name__.lower() if exc is not None else ""
        return "timeout" in exc_name or "timeout" in exc_text or "timed out" in exc_text

    def _is_agent_call_judge_retryable_error(self, error_type):
        if error_type in ("timeout", "api_timeout", "request_timeout", "timeout_deadline_exceeded"):
            return False
        if error_type == "length_truncated":
            return self.agent_call_judge_retry_on_length
        if error_type == "empty_content":
            return self.agent_call_judge_retry_on_empty
        if error_type == "json_parse_error":
            return self.agent_call_judge_retry_on_parse_error
        if error_type == "abort":
            return self.agent_call_judge_retry_on_abort
        if error_type == "api_error":
            return self.agent_call_judge_retry_on_api_error
        if error_type == "reasoning_leak":
            return self.agent_call_judge_retry_on_reasoning_leak
        if error_type == "token_abnormal":
            return self.agent_call_judge_retry_on_token_abnormal
        return False

    def _is_agent_call_judge_fallback_error(self, error_type):
        return bool(error_type)

    def _is_agent_call_judge_fallback_available(self, primary_model=None, fallback_model=None):
        primary_model = str(primary_model or self.agent_call_judge_model)
        fallback_model = str(fallback_model or self.agent_call_judge_fallback_model)
        return bool(
            self.agent_call_judge_enable_fallback
            and fallback_model
            and fallback_model != primary_model
        )

    def _get_agent_call_judge_worker_timeout_budget_sec(self):
        budget = self._to_float(self.agent_call_judge_timeout_sec, 0.0)
        if self._is_agent_call_judge_fallback_available():
            budget += self._to_float(self.agent_call_judge_fallback_timeout_sec, 0.0)
        return max(budget, 0.1)

    def _get_agent_call_judge_collect_wait_timeout_sec(self):
        return (
            self._get_agent_call_judge_worker_timeout_budget_sec()
            + self._to_float(self.agent_call_judge_collect_grace_sec, 0.0)
        )

    def _get_agent_call_judge_pending_collect_wait_timeout_sec(self, pending_items):
        now = time.monotonic()
        worker_budget = self._get_agent_call_judge_worker_timeout_budget_sec()
        remaining = 0.0
        for item in pending_items or []:
            submit_time = self._to_float(item.get("submit_time"), now)
            elapsed = max(now - submit_time, 0.0)
            remaining = max(remaining, max(worker_budget - elapsed, 0.0))
        return max(remaining + self._to_float(self.agent_call_judge_collect_grace_sec, 0.0), 0.0)

    def _attach_agent_call_judge_fallback_metadata(
        self,
        result,
        *,
        primary_model=None,
        fallback_model=None,
        fallback_used=False,
        fallback_reason=None,
        fallback_success=False,
    ):
        if not isinstance(result, dict):
            return result
        primary_model = str(primary_model or self.agent_call_judge_model)
        fallback_model = str(fallback_model or self.agent_call_judge_fallback_model)
        result["primary_model"] = primary_model
        result["fallback_model"] = fallback_model
        result["fallback_used"] = bool(fallback_used)
        result["fallback_reason"] = fallback_reason
        result["fallback_success"] = bool(fallback_success)
        result["reward"] = 0.0
        result["agent_call_judge_excluded_from_reward"] = True
        if result.get("source") != "llm":
            result["agent_call_judge_missing_reason"] = result.get("error_type")
        return result

    def _agent_call_judge_error_reason(self, error_type):
        return {
            "length_truncated": "Judge response hit max_tokens or finish_reason=length.",
            "empty_content": "Empty judge response.",
            "json_parse_error": "JSON parse failed.",
            "abort": "Judge response aborted.",
            "api_error": "Judge API error.",
            "timeout": "Judge request timed out.",
            "timeout_deadline_exceeded": "Judge worker deadline was exhausted before request.",
            "reasoning_leak": "Judge leaked reasoning tokens.",
            "token_abnormal": "Judge token usage was abnormal.",
            "provider_wrong_content": "Judge provider returned unrelated non-JSON content.",
            "schema_error": "Judge JSON did not match the expected schema.",
        }.get(error_type, "Judge error.")

    def _agent_call_judge_error_issue_type(self, error_type):
        if error_type in (
            "length_truncated",
            "empty_content",
            "json_parse_error",
            "abort",
            "api_error",
            "timeout",
            "timeout_deadline_exceeded",
            "reasoning_leak",
            "token_abnormal",
            "provider_wrong_content",
            "schema_error",
        ):
            return error_type
        return "judge_error"

    def _truncate_agent_call_judge_debug_value(self, value, limit):
        limit = max(int(limit or 0), 0)
        if value is None:
            return None
        if not isinstance(value, str):
            try:
                value = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                value = repr(value)
        if len(value) <= limit:
            return value
        return value[: max(limit - 3, 0)] + "..."

    def _agent_call_judge_response_to_dict(self, response):
        if response is None:
            return {}
        try:
            if hasattr(response, "model_dump"):
                dumped = response.model_dump()
                return dumped if isinstance(dumped, dict) else {"dump": dumped}
        except Exception:
            pass
        try:
            if hasattr(response, "dict"):
                dumped = response.dict()
                return dumped if isinstance(dumped, dict) else {"dump": dumped}
        except Exception:
            pass
        fields = {"response_type": repr(type(response))}
        for name in ("id", "model", "created", "object", "choices", "usage"):
            try:
                value = getattr(response, name, None)
                if value is not None:
                    fields[name] = value
            except Exception:
                continue
        return fields

    def _get_agent_call_judge_debug_attr(self, value, *path):
        current = value
        for name in path:
            if current is None:
                return None
            if isinstance(current, dict):
                current = current.get(name)
            elif isinstance(current, (list, tuple)) and isinstance(name, int):
                current = current[name] if 0 <= name < len(current) else None
            else:
                current = getattr(current, name, None)
        return current

    def _extract_agent_call_judge_reasoning_content(self, response, message=None):
        for value in (
            self._get_agent_call_judge_debug_attr(message, "reasoning_content"),
            self._get_agent_call_judge_debug_attr(message, "reasoning"),
            self._get_agent_call_judge_debug_attr(response, "choices", 0, "message", "reasoning_content"),
            self._get_agent_call_judge_debug_attr(response, "choices", 0, "message", "reasoning"),
        ):
            if value:
                return value
        response_dict = self._agent_call_judge_response_to_dict(response)
        for path in (
            ("choices", 0, "message", "reasoning_content"),
            ("choices", 0, "message", "reasoning"),
        ):
            value = self._get_agent_call_judge_debug_attr(response_dict, *path)
            if value:
                return value
        return None

    def _reset_agent_call_judge_raw_debug_file(self):
        if not self.agent_call_judge_dump_raw_debug:
            return
        try:
            debug_dir = os.path.dirname(self.agent_call_judge_raw_debug_path)
            if debug_dir:
                os.makedirs(debug_dir, exist_ok=True)
            with open(self.agent_call_judge_raw_debug_path, "w", encoding="utf-8"):
                pass
        except Exception as exc:
            logger.debug("Agent-call judge raw debug reset failed: %s", exc)

    def _should_dump_agent_call_judge_raw_debug(
        self,
        *,
        error_type=None,
        warning_type=None,
        finish_reason=None,
        reasoning_tokens_api=None,
        completion_tokens_api=None,
        retry_count=0,
        json_parse_ok=False,
        content_len=0,
    ):
        if not self.agent_call_judge_dump_raw_debug:
            return False
        return bool(
            error_type
            or warning_type
            or (finish_reason is not None and str(finish_reason).lower() != "stop")
            or self._to_float(reasoning_tokens_api, 0.0) > 0.0
            or self._to_float(completion_tokens_api, 0.0) > 180.0
            or int(retry_count or 0) > 0
            or not bool(json_parse_ok)
            or int(content_len or 0) == 0
        )

    def _dump_agent_call_judge_raw_debug(
        self,
        *,
        debug_context=None,
        attempt_idx=0,
        retry_count=0,
        request_max_tokens=None,
        prompt="",
        response=None,
        message=None,
        raw_content="",
        parsed=None,
        parse_error=None,
        source=None,
        error_type=None,
        warning_type=None,
        verdict=None,
        issue_type=None,
        finish_reason=None,
        native_finish_reason=None,
        response_format=None,
        reasoning_effort=None,
        prompt_tokens_api=None,
        completion_tokens_api=None,
        total_tokens_api=None,
        reasoning_tokens_api=None,
        model_name=None,
    ):
        if not self._should_dump_agent_call_judge_raw_debug(
            error_type=error_type,
            warning_type=warning_type,
            finish_reason=finish_reason,
            reasoning_tokens_api=reasoning_tokens_api,
            completion_tokens_api=completion_tokens_api,
            retry_count=retry_count,
            json_parse_ok=isinstance(parsed, dict),
            content_len=len(raw_content or ""),
        ):
            return
        debug_context = debug_context if isinstance(debug_context, dict) else {}
        task_id = debug_context.get("task_id")
        task_key = str(task_id or "__unknown__")
        try:
            with self._agent_call_judge_raw_debug_lock:
                count = self._agent_call_judge_raw_debug_counts.get(task_key, 0)
                if count >= self.agent_call_judge_raw_debug_max_records_per_task:
                    return
                self._agent_call_judge_raw_debug_counts[task_key] = count + 1

                response_dict = self._agent_call_judge_response_to_dict(response)
                request_id = (
                    self._get_agent_call_judge_debug_attr(response_dict, "id")
                    or self._get_agent_call_judge_debug_attr(response, "id")
                    or f"{task_key}:{debug_context.get('path_id')}:{debug_context.get('step_idx')}:{attempt_idx}"
                )
                content_limit = self.agent_call_judge_raw_debug_content_chars
                prompt_limit = self.agent_call_judge_raw_debug_prompt_chars
                reasoning_content = self._extract_agent_call_judge_reasoning_content(
                    response,
                    message=message,
                )
                model_extra = (
                    self._get_agent_call_judge_debug_attr(response, "model_extra")
                    or self._get_agent_call_judge_debug_attr(response_dict, "model_extra")
                    or response_dict
                )
                record = {
                    "request_id": request_id,
                    "task_id": task_id,
                    "path_id": debug_context.get("path_id"),
                    "step_idx": debug_context.get("step_idx"),
                    "action": debug_context.get("action"),
                    "executed_action_name": debug_context.get("executed_action_name"),
                    "model": str(model_name or self.agent_call_judge_model),
                    "attempt_idx": int(attempt_idx or 0),
                    "retry_count": int(retry_count or 0),
                    "request_max_tokens": int(request_max_tokens or self.agent_call_judge_max_tokens),
                    "response_format": response_format,
                    "reasoning_effort": reasoning_effort,
                    "finish_reason": finish_reason,
                    "native_finish_reason": native_finish_reason,
                    "source": source,
                    "error_type": error_type,
                    "warning_type": warning_type,
                    "verdict": verdict,
                    "issue_type": issue_type,
                    "content_len": len(raw_content or ""),
                    "content_excerpt": self._truncate_agent_call_judge_debug_value(
                        raw_content,
                        content_limit,
                    ),
                    "raw_content": self._truncate_agent_call_judge_debug_value(
                        raw_content,
                        content_limit,
                    ),
                    "reasoning_content_excerpt": self._truncate_agent_call_judge_debug_value(
                        reasoning_content,
                        content_limit,
                    ),
                    "model_extra": self._truncate_agent_call_judge_debug_value(
                        model_extra,
                        3000,
                    ),
                    "usage_prompt_tokens": prompt_tokens_api,
                    "usage_completion_tokens": completion_tokens_api,
                    "usage_total_tokens": total_tokens_api,
                    "usage_reasoning_tokens": reasoning_tokens_api,
                    "json_parse_ok": isinstance(parsed, dict),
                    "parsed_json": parsed if isinstance(parsed, dict) else None,
                    "parse_error": parse_error,
                    "prompt_chars": len(prompt or ""),
                    "prompt_excerpt": self._truncate_agent_call_judge_debug_value(
                        prompt,
                        prompt_limit,
                    ),
                }
                debug_dir = os.path.dirname(self.agent_call_judge_raw_debug_path)
                if debug_dir:
                    os.makedirs(debug_dir, exist_ok=True)
                with open(self.agent_call_judge_raw_debug_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.debug("Agent-call judge raw debug dump failed: %s", exc)

    def _build_agent_call_judge_result_from_attempt(
        self,
        *,
        source,
        prompt,
        raw_content="",
        parsed=None,
        latency_sec=0.0,
        api_wall_sec=None,
        timeout_sec=None,
        timeout_violation=False,
        request_max_tokens=None,
        enable_thinking=None,
        reasoning_effort=None,
        response_format=None,
        finish_reason=None,
        reasoning_tokens=None,
        prompt_tokens_api=None,
        completion_tokens_api=None,
        total_tokens_api=None,
        error_type=None,
        warning_type=None,
        reason=None,
        model_name=None,
    ):
        model_name = str(model_name or self.agent_call_judge_model)
        raw_content = "" if raw_content is None else str(raw_content)
        prompt_chars = len(prompt or "")
        completion_chars = len(raw_content)
        prompt_tokens_char = self._estimate_tokens_from_text(prompt)
        completion_tokens_char = self._estimate_tokens_from_text(raw_content)
        total_tokens_char = prompt_tokens_char + completion_tokens_char
        cost_api_est = (
            self._estimate_cost_from_tokens(
                prompt_tokens_api,
                completion_tokens_api,
                self.agent_call_judge_input_price_per_1k,
                self.agent_call_judge_output_price_per_1k,
            )
            if prompt_tokens_api is not None and completion_tokens_api is not None
            else None
        )
        cost_char_est = self._estimate_cost_from_tokens(
            prompt_tokens_char,
            completion_tokens_char,
            self.agent_call_judge_input_price_per_1k,
            self.agent_call_judge_output_price_per_1k,
        )
        retry_max_tokens = self._get_agent_call_judge_retry_max_tokens()
        if source != "llm":
            result = self._default_agent_call_judge_result(
                source,
                reason if reason is not None else self._agent_call_judge_error_reason(error_type),
                prompt_chars=prompt_chars,
                completion_chars=completion_chars,
                latency_sec=latency_sec,
                error_type=error_type,
                request_max_tokens=request_max_tokens,
                retry_max_tokens=retry_max_tokens,
            )
            result["issue_type"] = self._agent_call_judge_error_issue_type(error_type)
        else:
            result = {
                key: value
                for key, value in parsed.items()
                if not str(key).startswith("_")
            }
            result.update(
                {
                    "source": "llm",
                    "model": model_name,
                    "verdict": parsed["verdict"],
                    "model_verdict": parsed["verdict"],
                    "derived_verdict": parsed["verdict"],
                    "necessary": parsed["necessary"],
                    "role_aligned": parsed["role_aligned"],
                    "evidence_grounded": parsed["evidence_grounded"],
                    "new_contribution": parsed["new_contribution"],
                    "termination_safe": parsed["termination_safe"],
                    "reason": "",
                    "issue_type": parsed["issue_type"],
                    "warning_type": warning_type,
                    "reward": 0.0,
                }
            )
        result.update(
            {
                "prompt_chars": prompt_chars,
                "completion_chars": completion_chars,
                "prompt_tokens_api": prompt_tokens_api,
                "completion_tokens_api": completion_tokens_api,
                "total_tokens_api": total_tokens_api,
                "cost_api_est": cost_api_est,
                "prompt_tokens_char_est": prompt_tokens_char,
                "completion_tokens_char_est": completion_tokens_char,
                "total_tokens_char_est": total_tokens_char,
                "cost_char_est": cost_char_est,
                "latency_sec": self._to_float(latency_sec, 0.0),
                "api_wall_sec": self._to_float(
                    api_wall_sec if api_wall_sec is not None else latency_sec,
                    0.0,
                ),
                "timeout_sec": self._to_float(
                    timeout_sec if timeout_sec is not None else self.agent_call_judge_timeout_sec,
                    self.agent_call_judge_timeout_sec,
                ),
                "timeout_violation": bool(timeout_violation),
                "enable_thinking": enable_thinking,
                "reasoning_effort": reasoning_effort,
                "agent_call_judge_reasoning_effort": reasoning_effort,
                "response_format": response_format,
                "reasoning_tokens": reasoning_tokens,
                "finish_reason": finish_reason,
                "content_len": completion_chars,
                "warning_type": warning_type,
                "request_max_tokens": int(request_max_tokens or self.agent_call_judge_max_tokens),
                "retry_count": int(result.get("retry_count", 0) or 0),
                "retry_max_tokens": retry_max_tokens,
                "error_type": error_type,
                "attempt_error_types": [error_type] if error_type else [],
                "reward": 0.0,
            }
        )
        return result

    def _evaluate_agent_call_judge_once(
        self,
        messages,
        prompt,
        request_max_tokens,
        debug_context=None,
        attempt_idx=0,
        retry_count=0,
        attempt_timeout_sec=None,
        model_name=None,
    ):
        start_time = time.monotonic()
        model_name = str(model_name or self.agent_call_judge_model)
        request_max_tokens = max(int(request_max_tokens), 1)
        attempt_timeout_sec = max(
            self._to_float(
                attempt_timeout_sec
                if attempt_timeout_sec is not None
                else self.agent_call_judge_timeout_sec,
                self.agent_call_judge_timeout_sec,
            ),
            0.1,
        )
        try:
            request_kwargs = {
                "model": model_name,
                "messages": messages,
                "temperature": self.agent_call_judge_temperature,
                "max_tokens": request_max_tokens,
            }
            request_kwargs, enable_thinking, response_format = (
                self._prepare_agent_call_judge_request_kwargs(request_kwargs, model_name)
            )
            reasoning_effort = "none" if self._requires_non_reasoning_options(model_name) else None
            client, per_request_options = self._get_agent_call_judge_client_for_attempt(
                attempt_timeout_sec,
                model_name=model_name,
            )
            response = client.chat.completions.create(
                **request_kwargs,
                **per_request_options,
            )
            latency_sec = time.monotonic() - start_time
            timeout_violation = latency_sec > self.agent_call_judge_timeout_sec
            choice = response.choices[0] if response and response.choices else None
            message = getattr(choice, "message", None)
            raw_content = getattr(message, "content", "") if message is not None else ""
            finish_reason = getattr(choice, "finish_reason", None)
            native_finish_reason = getattr(choice, "native_finish_reason", finish_reason)
            reasoning_tokens = self._get_agent_call_judge_reasoning_tokens(response)
            prompt_tokens_api, completion_tokens_api, total_tokens_api = (
                self._get_agent_call_judge_usage(response)
            )
            content_len = len(raw_content or "")
            reasoning_tokens_api = int(self._to_float(reasoning_tokens, 0.0) or 0)
            warning_type = "reasoning_leak" if reasoning_tokens_api > 0 else None
            error_type = None
            if str(finish_reason or "").lower() == "length":
                error_type = "length_truncated"
            elif str(finish_reason or "").lower() == "abort":
                error_type = "abort"
            elif not raw_content:
                hit_max_tokens = (
                    completion_tokens_api is not None
                    and completion_tokens_api >= request_max_tokens * 0.95
                )
                error_type = (
                    "length_truncated"
                    if hit_max_tokens
                    else ("reasoning_leak" if warning_type else "empty_content")
                )
            elif (
                completion_tokens_api is not None
                and completion_tokens_api > 180
                and content_len < 80
            ):
                error_type = "token_abnormal"
            if error_type:
                self._dump_agent_call_judge_raw_debug(
                    debug_context=debug_context,
                    attempt_idx=attempt_idx,
                    retry_count=retry_count,
                    request_max_tokens=request_max_tokens,
                    prompt=prompt,
                    response=response,
                    message=message,
                    raw_content=raw_content,
                    parsed=None,
                    parse_error=None,
                    source="error",
                    error_type=error_type,
                    warning_type=warning_type,
                    verdict="neutral",
                    issue_type=self._agent_call_judge_error_issue_type(error_type),
                    finish_reason=finish_reason,
                    native_finish_reason=native_finish_reason,
                    response_format=response_format,
                    reasoning_effort=reasoning_effort,
                    prompt_tokens_api=prompt_tokens_api,
                    completion_tokens_api=completion_tokens_api,
                    total_tokens_api=total_tokens_api,
                    reasoning_tokens_api=reasoning_tokens,
                    model_name=model_name,
                )
                return self._build_agent_call_judge_result_from_attempt(
                    source="error",
                    prompt=prompt,
                    raw_content=raw_content,
                    latency_sec=latency_sec,
                    api_wall_sec=latency_sec,
                    timeout_sec=self.agent_call_judge_timeout_sec,
                    timeout_violation=timeout_violation,
                    request_max_tokens=request_max_tokens,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    response_format=response_format,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                    prompt_tokens_api=prompt_tokens_api,
                    completion_tokens_api=completion_tokens_api,
                    total_tokens_api=total_tokens_api,
                    error_type=error_type,
                    warning_type=warning_type,
                    model_name=model_name,
                )
            parsed = self._parse_agent_call_judge_response(raw_content)
            if not parsed.get("_parse_ok", False):
                if self._is_agent_call_judge_provider_wrong_content(raw_content, response_format):
                    error_type = "provider_wrong_content"
                elif completion_tokens_api is not None and completion_tokens_api > 180:
                    error_type = "token_abnormal"
                else:
                    error_type = "reasoning_leak" if warning_type else "json_parse_error"
                self._dump_agent_call_judge_raw_debug(
                    debug_context=debug_context,
                    attempt_idx=attempt_idx,
                    retry_count=retry_count,
                    request_max_tokens=request_max_tokens,
                    prompt=prompt,
                    response=response,
                    message=message,
                    raw_content=raw_content,
                    parsed=None,
                    parse_error=parsed.get("_parse_error"),
                    source="error",
                    error_type=error_type,
                    warning_type=warning_type,
                    verdict="neutral",
                    issue_type=self._agent_call_judge_error_issue_type(error_type),
                    finish_reason=finish_reason,
                    native_finish_reason=native_finish_reason,
                    response_format=response_format,
                    reasoning_effort=reasoning_effort,
                    prompt_tokens_api=prompt_tokens_api,
                    completion_tokens_api=completion_tokens_api,
                    total_tokens_api=total_tokens_api,
                    reasoning_tokens_api=reasoning_tokens,
                    model_name=model_name,
                )
                return self._build_agent_call_judge_result_from_attempt(
                    source="error",
                    prompt=prompt,
                    raw_content=raw_content,
                    latency_sec=latency_sec,
                    api_wall_sec=latency_sec,
                    timeout_sec=self.agent_call_judge_timeout_sec,
                    timeout_violation=timeout_violation,
                    request_max_tokens=request_max_tokens,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    response_format=response_format,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                    prompt_tokens_api=prompt_tokens_api,
                    completion_tokens_api=completion_tokens_api,
                    total_tokens_api=total_tokens_api,
                    error_type=error_type,
                    warning_type=warning_type,
                    model_name=model_name,
                )
            if not parsed.get("_schema_ok", False):
                error_type = "schema_error"
                self._dump_agent_call_judge_raw_debug(
                    debug_context=debug_context,
                    attempt_idx=attempt_idx,
                    retry_count=retry_count,
                    request_max_tokens=request_max_tokens,
                    prompt=prompt,
                    response=response,
                    message=message,
                    raw_content=raw_content,
                    parsed=parsed.get("_parsed_json"),
                    parse_error="Parsed JSON missing required judge fields.",
                    source="error",
                    error_type=error_type,
                    warning_type=warning_type,
                    verdict="neutral",
                    issue_type=self._agent_call_judge_error_issue_type(error_type),
                    finish_reason=finish_reason,
                    native_finish_reason=native_finish_reason,
                    response_format=response_format,
                    reasoning_effort=reasoning_effort,
                    prompt_tokens_api=prompt_tokens_api,
                    completion_tokens_api=completion_tokens_api,
                    total_tokens_api=total_tokens_api,
                    reasoning_tokens_api=reasoning_tokens,
                    model_name=model_name,
                )
                return self._build_agent_call_judge_result_from_attempt(
                    source="error",
                    prompt=prompt,
                    raw_content=raw_content,
                    latency_sec=latency_sec,
                    api_wall_sec=latency_sec,
                    timeout_sec=self.agent_call_judge_timeout_sec,
                    timeout_violation=timeout_violation,
                    request_max_tokens=request_max_tokens,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    response_format=response_format,
                    finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens,
                    prompt_tokens_api=prompt_tokens_api,
                    completion_tokens_api=completion_tokens_api,
                    total_tokens_api=total_tokens_api,
                    error_type=error_type,
                    warning_type=warning_type,
                    model_name=model_name,
                )
            self._dump_agent_call_judge_raw_debug(
                debug_context=debug_context,
                attempt_idx=attempt_idx,
                retry_count=retry_count,
                request_max_tokens=request_max_tokens,
                prompt=prompt,
                response=response,
                message=message,
                raw_content=raw_content,
                parsed=parsed.get("_parsed_json"),
                parse_error=None,
                source="llm",
                error_type=None,
                warning_type=warning_type,
                verdict=parsed["verdict"],
                issue_type=parsed["issue_type"],
                finish_reason=finish_reason,
                native_finish_reason=native_finish_reason,
                response_format=response_format,
                reasoning_effort=reasoning_effort,
                prompt_tokens_api=prompt_tokens_api,
                completion_tokens_api=completion_tokens_api,
                total_tokens_api=total_tokens_api,
                reasoning_tokens_api=reasoning_tokens,
                model_name=model_name,
            )
            return self._build_agent_call_judge_result_from_attempt(
                source="llm",
                prompt=prompt,
                raw_content=raw_content,
                parsed=parsed,
                latency_sec=latency_sec,
                api_wall_sec=latency_sec,
                timeout_sec=self.agent_call_judge_timeout_sec,
                timeout_violation=timeout_violation,
                request_max_tokens=request_max_tokens,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                response_format=response_format,
                finish_reason=finish_reason,
                reasoning_tokens=reasoning_tokens,
                prompt_tokens_api=prompt_tokens_api,
                completion_tokens_api=completion_tokens_api,
                total_tokens_api=total_tokens_api,
                error_type=None,
                warning_type=warning_type,
                model_name=model_name,
            )
        except Exception as exc:
            logger.warning("Agent-call judge failed: %s", exc)
            latency_sec = time.monotonic() - start_time
            error_type = (
                "timeout" if self._is_agent_call_judge_timeout_exception(exc) else "api_error"
            )
            source = "timeout" if error_type == "timeout" else "error"
            self._dump_agent_call_judge_raw_debug(
                debug_context=debug_context,
                attempt_idx=attempt_idx,
                retry_count=retry_count,
                request_max_tokens=request_max_tokens,
                prompt=prompt,
                response=None,
                message=None,
                raw_content="",
                parsed=None,
                parse_error=str(exc),
                source=source,
                error_type=error_type,
                warning_type=None,
                verdict="neutral",
                issue_type=self._agent_call_judge_error_issue_type(error_type),
                finish_reason=None,
                native_finish_reason=None,
                response_format="json_object",
                reasoning_effort="none" if self._requires_non_reasoning_options(model_name) else None,
                prompt_tokens_api=None,
                completion_tokens_api=None,
                total_tokens_api=None,
                reasoning_tokens_api=None,
                model_name=model_name,
            )
            result = self._default_agent_call_judge_result(
                source,
                str(exc),
                prompt_chars=len(prompt or ""),
                completion_chars=0,
                latency_sec=latency_sec,
                error_type=error_type,
                request_max_tokens=request_max_tokens,
                retry_max_tokens=self._get_agent_call_judge_retry_max_tokens(),
                model_name=model_name,
            )
            result.update(
                {
                    "api_wall_sec": latency_sec,
                    "timeout_sec": self.agent_call_judge_timeout_sec,
                    "timeout_violation": latency_sec > self.agent_call_judge_timeout_sec,
                }
            )
            return result

    def _evaluate_agent_call_with_judge(self, task, trajectory, step, task_hash=None):
        worker_start_time = time.monotonic()
        deadline = worker_start_time + self.agent_call_judge_timeout_sec
        primary_model = str(self.agent_call_judge_model)
        fallback_model = str(self.agent_call_judge_fallback_model)
        fallback_available = self._is_agent_call_judge_fallback_available(
            primary_model,
            fallback_model,
        )

        def deadline_timeout_result(prompt_text="", previous_error_types=None):
            result = self._default_agent_call_judge_result(
                "timeout",
                "Judge worker deadline exhausted before API attempt.",
                prompt_chars=len(prompt_text or ""),
                completion_chars=0,
                latency_sec=max(time.monotonic() - worker_start_time, 0.0),
                error_type="timeout_deadline_exceeded",
                request_max_tokens=self.agent_call_judge_max_tokens,
                retry_count=0,
                retry_max_tokens=self._get_agent_call_judge_retry_max_tokens(),
                model_name=primary_model,
            )
            attempt_error_types = list(previous_error_types or [])
            attempt_error_types.append("timeout_deadline_exceeded")
            result.update(
                {
                    "attempt_error_types": attempt_error_types,
                    "api_wall_sec": 0.0,
                    "timeout_sec": self.agent_call_judge_timeout_sec,
                    "timeout_violation": False,
                    "issue_type": "unclear",
                    "reward": 0.0,
                }
            )
            return self._attach_agent_call_judge_fallback_metadata(
                result,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )

        if not isinstance(step, dict):
            return self._default_agent_call_judge_result("skipped", "Invalid step.")
        has_process_card = self._has_valid_agent_call_judge_process_card(step)
        has_agent_output = bool(step.get("agent_output_text") or step.get("raw_agent_output_text"))
        if (
            not has_process_card
            and not has_agent_output
            and not self._is_agent_call_judge_tool_like_step(step)
        ):
            return self._default_agent_call_judge_result(
                "skipped",
                "No valid process card.",
            )

        prompt = self._build_agent_call_judge_prompt(task, trajectory, step)
        debug_context = {
            "task_id": step.get("task_id", task_hash),
            "path_id": self._get_step_canonical_path_id(step),
            "canonical_path_id": self._get_step_canonical_path_id(step),
            "original_path_id": self._get_step_original_path_id(step),
            "step_idx": step.get("step_idx"),
            "step_uid": self._get_step_uid(step),
            "action": step.get("action"),
            "executed_action_name": step.get("executed_action_name"),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a JSON classifier for one local multi-agent call. "
                    "Fill the JSON fields only. Do not solve the task. Do not reason. "
                    "No markdown. No explanation."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        remaining_sec = deadline - time.monotonic()
        if remaining_sec <= 0:
            return deadline_timeout_result(prompt)
        result = self._evaluate_agent_call_judge_once(
            messages,
            prompt,
            self.agent_call_judge_max_tokens,
            debug_context=debug_context,
            attempt_idx=0,
            retry_count=0,
            attempt_timeout_sec=max(0.1, remaining_sec),
            model_name=primary_model,
        )
        self._attach_agent_call_judge_fallback_metadata(
            result,
            primary_model=primary_model,
            fallback_model=fallback_model,
        )
        error_type = result.get("error_type")
        if (
            result.get("source") != "llm"
            and fallback_available
            and self._is_agent_call_judge_fallback_error(error_type)
        ):
            fallback_result = self._evaluate_agent_call_judge_once(
                messages,
                prompt,
                self.agent_call_judge_max_tokens,
                debug_context=debug_context,
                attempt_idx=1,
                retry_count=0,
                attempt_timeout_sec=self.agent_call_judge_fallback_timeout_sec,
                model_name=fallback_model,
            )
            attempt_error_types = list(result.get("attempt_error_types") or [])
            attempt_error_types.extend(fallback_result.get("attempt_error_types") or [])
            fallback_success = fallback_result.get("source") == "llm"
            fallback_result["attempt_error_types"] = attempt_error_types
            fallback_result["retry_count"] = 0
            self._attach_agent_call_judge_fallback_metadata(
                fallback_result,
                primary_model=primary_model,
                fallback_model=fallback_model,
                fallback_used=True,
                fallback_reason=error_type,
                fallback_success=fallback_success,
            )
            if fallback_result.get("source") == "timeout":
                fallback_result["issue_type"] = "unclear"
            return fallback_result
        if (
            result.get("source") != "llm"
            and self.agent_call_judge_max_retries > 0
            and self._is_agent_call_judge_retryable_error(error_type)
        ):
            remaining_sec = deadline - time.monotonic()
            if remaining_sec <= 0:
                return deadline_timeout_result(
                    prompt,
                    previous_error_types=result.get("attempt_error_types"),
                )
            retry_max_tokens = self._get_agent_call_judge_retry_request_max_tokens(error_type)
            retry_result = self._evaluate_agent_call_judge_once(
                messages,
                prompt,
                retry_max_tokens,
                debug_context=debug_context,
                attempt_idx=1,
                retry_count=1,
                attempt_timeout_sec=max(0.1, remaining_sec),
                model_name=primary_model,
            )
            attempt_error_types = list(result.get("attempt_error_types") or [])
            attempt_error_types.extend(retry_result.get("attempt_error_types") or [])
            retry_result["attempt_error_types"] = attempt_error_types
            retry_result["retry_count"] = 1
            retry_result["retry_max_tokens"] = retry_max_tokens
            self._attach_agent_call_judge_fallback_metadata(
                retry_result,
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
            if retry_result.get("source") == "timeout":
                retry_result["issue_type"] = "unclear"
            return retry_result
        return result

    def _normalize_agent_call_judge_result_for_reward(self, step, result):
        result = result if isinstance(result, dict) else {}
        return normalize_agent_call_judge_result(
            result,
            executed_action_name=step.get("executed_action_name") if isinstance(step, dict) else None,
            process_card=self._get_step_process_card(step),
        )

    def _attach_agent_call_judge_reward_state(self, step, trajectory, step_idx=None):
        if not isinstance(step, dict):
            return
        steps = self._trajectory_steps(trajectory)
        resolved_idx = int(self._to_float(step_idx, self._to_float(step.get("step_idx"), 0)))
        prior_steps = steps[: max(0, resolved_idx)]

        def has_answer_evidence(item):
            if not isinstance(item, dict):
                return False
            if self._to_nullable_bool(item.get("process_card_has_answer")) is True:
                return True
            if any(item.get(key) not in (None, "", False) for key in ("candidate_answer", "final_answer")):
                return True
            card = self._get_step_process_card(item)
            if isinstance(card, dict) and any(
                card.get(key) not in (None, "", False)
                for key in ("answer", "candidate_answer", "final_answer")
            ):
                return True
            text = " ".join(
                str(item.get(key) or "")
                for key in (
                    "agent_output_text",
                    "raw_agent_output_text",
                    "cleaned_step_data",
                    "step_data",
                )
            )
            return bool(re.search(r"(final answer|####|\\boxed\{|answer\s*:)", text, re.I))

        def is_ready_value(value):
            if self._to_nullable_bool(value) is True:
                return True
            return str(value or "").strip().lower() == "ready"

        def finalization_ready(item):
            if not isinstance(item, dict):
                return False
            if is_ready_value(
                item.get(
                    "agent_call_judge_finalization_readiness",
                    item.get("judge_finalization_readiness"),
                )
            ):
                return True
            return get_process_card_ready_to_terminate(
                self._get_step_process_card(item)
            )

        previous = prior_steps[-1] if prior_steps else None
        step["agent_call_judge_state_path_length"] = max(len(steps), resolved_idx + 1)
        step["agent_call_judge_state_previous_action"] = (
            previous.get("executed_action_name") if isinstance(previous, dict) else None
        )
        step["agent_call_judge_state_any_prior_answer_evidence"] = any(
            has_answer_evidence(item) for item in prior_steps
        )
        step["agent_call_judge_state_prior_ready_conclude"] = any(
            isinstance(item, dict)
            and str(item.get("executed_action_name", "")).strip().lower() == "conclude"
            and finalization_ready(item)
            for item in prior_steps
        )
        prior_process_ready = any(
            str(item.get("executed_action_name", "")).strip().lower()
            not in TERMINATION_ACTIONS
            and get_process_card_ready_to_terminate(self._get_step_process_card(item))
            for item in prior_steps
            if isinstance(item, dict)
        )
        step["agent_call_judge_state_prior_process_ready"] = prior_process_ready
        step["agent_call_judge_state_prior_ready_to_terminate"] = prior_process_ready

    def _step_final_01_reward(self, step):
        if not isinstance(step, dict):
            return 0.0
        if not (step.get("done") or step.get("finalized") or "raw_reward" in step):
            return 0.0
        return self._to_float(step.get("raw_reward"), 0.0)

    def _step_existing_process_reward(self, step):
        if not isinstance(step, dict):
            return 0.0
        if "local_process_signal" in step:
            return self._to_float(step.get("local_process_signal"), 0.0)
        return self._to_float(step.get("step_reward", step.get("reward")), 0.0)

    def _agent_call_judge_path_end_state(self, step, trajectory=None):
        step = step if isinstance(step, dict) else {}
        trajectory_steps = self._trajectory_steps(trajectory)
        path_length = len(trajectory_steps)
        explicit_final = self._to_nullable_bool(
            step.get("agent_call_judge_is_actual_final_step")
        )
        action = str(step.get("executed_action_name") or "").strip().lower()
        terminal_stop_action = action in {
            "terminate",
            "terminator",
            "forced_terminate",
            "submit",
        }
        explicit_done = bool(step.get("done") or step.get("finalized"))
        positional_max_turn = bool(
            path_length
            and step is trajectory_steps[-1]
            and path_length >= max(int(getattr(self, "max_path", 0) or 0), 1)
        )
        actual_path_ended = bool(
            explicit_final is True
            or explicit_done
            or terminal_stop_action
            or positional_max_turn
        )
        final_step = actual_path_ended
        max_turn_final = bool(
            positional_max_turn
            and not terminal_stop_action
        )
        if actual_path_ended:
            if terminal_stop_action:
                reason = "terminal_action"
            elif max_turn_final:
                reason = "max_turn"
            else:
                reason = "path_end"
        else:
            reason = None
        return {
            "is_final_step": final_step,
            "actual_path_ended": actual_path_ended,
            "max_turn_final": max_turn_final,
            "path_end_reason": reason,
            "path_length": path_length,
        }

    def _annotate_agent_call_judge_path_end_state(self, step, trajectory=None):
        if not isinstance(step, dict):
            return {}
        state = self._agent_call_judge_path_end_state(step, trajectory)
        step["is_final_step"] = state["is_final_step"]
        step["agent_call_judge_actual_path_ended"] = state["actual_path_ended"]
        step["agent_call_judge_max_turn_final"] = state["max_turn_final"]
        step["agent_call_judge_path_end_reason"] = state["path_end_reason"]
        return state

    def _agent_call_judge_positive_budget_key(self, step):
        task_id = str(step.get("task_id", "unknown_task"))
        path_id = self._get_step_canonical_path_id(step)
        return task_id, path_id

    def _apply_agent_call_judge_positive_path_budget(self, step, reward_info):
        if not isinstance(reward_info, dict):
            return reward_info
        if reward_info.get("reward_mapping_version") not in PROCESS_ONLY_BUDGETED_MAPPING_VERSIONS:
            return reward_info
        key = self._agent_call_judge_positive_budget_key(step)
        used_before = self._agent_call_judge_positive_path_budget_used[key]
        capped = apply_process_positive_path_budget(
            reward_info,
            budget_used_raw=used_before,
            config=self._agent_call_judge_reward_config(),
            initial_weak_used=self._agent_call_judge_initial_weak_used[key],
            conclude_positive_count_in_path=self._agent_call_judge_conclude_positive_count[key],
        )
        context = capped.get("process_only_context") or {}
        used_after = self._to_float(context.get("path_positive_budget_used"), used_before)
        self._agent_call_judge_positive_path_budget_used[key] = used_after
        if context.get("initial_weak_applied"):
            self._agent_call_judge_initial_weak_used[key] = True
        self._agent_call_judge_conclude_positive_count[key] = int(
            self._to_float(
                context.get("conclude_positive_count_in_path"),
                self._agent_call_judge_conclude_positive_count[key],
            )
        )
        if capped.get("reward_mapping_version") in {
            HISTORICAL_SPARSE_CALIBRATED_V1,
            HISTORICAL_SPARSE_CALIBRATED_V2_WEAK20,
            HISTORICAL_SPARSE_CALIBRATED_V3_WEAK_PATH_SUPPLEMENT,
        }:
            after_budget = self._to_float(context.get("raw_reward_after_budget"), 0.0)
            global_weight = self._to_float(capped.get("reward_weight"), 0.05)
            final_reward = after_budget * global_weight
            capped.update({
                "judge_process_reward_after_path_budget": after_budget,
                "judge_process_reward_before_global_weight": after_budget,
                "judge_process_global_weight": global_weight,
                "judge_process_reward_final": final_reward,
                "judge_process_reward_added_to_step_reward": (
                    final_reward if self.agent_call_judge_reward_apply_to_ppo else 0.0
                ),
            })
            if "reward_after_shared_path_budget" in capped:
                capped["reward_after_shared_path_budget"] = after_budget
                capped["final_process_reward"] = final_reward
                capped["added_to_step_reward"] = (
                    final_reward if self.agent_call_judge_reward_apply_to_ppo else 0.0
                )
        return capped

    def _apply_agent_call_judge_reward_to_step(self, step, result):
        if not isinstance(step, dict):
            return {}
        reward_result = dict(result) if isinstance(result, dict) else {}
        answer_context = self._agent_call_judge_reward_answer_context(step, result)
        if answer_context["candidate_answer_present"]:
            reward_result["candidate_answer"] = answer_context["candidate_answer"]
        if answer_context["final_answer_present"]:
            reward_result["final_answer"] = answer_context["final_answer"]
        for key in ("agent_output_text", "raw_agent_output_text"):
            if step.get(key):
                reward_result[key] = step.get(key)
        before = self._to_float(
            step.get("total_step_reward_before_judge"),
            self._to_float(step.get("reward"), 0.0),
        )
        reward_info = map_agent_call_judge_reward(
            reward_result,
            executed_action_name=step.get("executed_action_name"),
            process_card=self._get_step_process_card(step),
            step_idx=step.get("step_idx"),
            is_final_step=step.get("is_final_step"),
            path_length=step.get("agent_call_judge_state_path_length"),
            previous_action=step.get("agent_call_judge_state_previous_action"),
            actual_path_ended=step.get("agent_call_judge_actual_path_ended"),
            max_turn_final=step.get("agent_call_judge_max_turn_final"),
            path_end_reason=step.get("agent_call_judge_path_end_reason"),
            any_prior_answer_evidence=step.get(
                "agent_call_judge_state_any_prior_answer_evidence"
            ),
            prior_ready_conclude=step.get("agent_call_judge_state_prior_ready_conclude"),
            prior_ready_to_terminate=step.get(
                "agent_call_judge_state_prior_ready_to_terminate"
            ),
            process_card_ready_to_terminate=get_process_card_ready_to_terminate(
                self._get_step_process_card(step)
            ),
            total_step_reward_before_judge=before,
            state_quality_delta=step.get(
                "delta",
                step.get("improvement", step.get("progress")),
            ),
            config=self._agent_call_judge_reward_config(),
        )
        reward_info = self._apply_agent_call_judge_positive_path_budget(step, reward_info)
        scaled = self._to_float(reward_info.get("reward_scaled"), 0.0)
        apply_to_ppo = bool(
            self.agent_call_judge_reward_enabled
            and self.agent_call_judge_reward_apply_to_ppo
            and not reward_info.get("excluded_from_reward", False)
        )
        candidate_after = before + scaled
        actual_after = candidate_after if apply_to_ppo else before
        process_only_context = reward_info.get("process_only_context")
        if not isinstance(process_only_context, dict):
            process_only_context = {}
        step.update(
            {
                "final_01_reward": self._step_final_01_reward(step),
                "existing_process_reward": self._step_existing_process_reward(step),
                "existing_step_reward_before_judge": before,
                "agent_call_judge_reward_raw": self._to_float(
                    reward_info.get("reward_raw"),
                    0.0,
                ),
                "agent_call_judge_reward_clipped": self._to_float(
                    reward_info.get("reward_clipped"),
                    0.0,
                ),
                "agent_call_judge_reward_scaled": scaled,
                "agent_call_judge_reward_weight": self._to_float(
                    reward_info.get("reward_weight"),
                    self.agent_call_judge_reward_weight,
                ),
                "agent_call_judge_reward_reason": reward_info.get("reward_reason"),
                "agent_call_judge_reward_mapping_version": reward_info.get(
                    "reward_mapping_version",
                    self.agent_call_judge_reward_mapping_version,
                ),
                "agent_call_judge_reward_source": reward_info.get("reward_source"),
                "actual_path_ended": step.get("agent_call_judge_actual_path_ended"),
                "max_turn_final": step.get("agent_call_judge_max_turn_final"),
                "path_end_reason": step.get("agent_call_judge_path_end_reason"),
                "agent_call_judge_stop_quality_effective_config": reward_info.get(
                    "stop_quality_effective_config"
                ),
                "agent_call_judge_stop_process_context": reward_info.get(
                    "stop_process_context"
                ),
                "agent_call_judge_process_only_effective_config": reward_info.get(
                    "process_only_effective_config"
                ),
                "agent_call_judge_process_only_context": process_only_context,
                "agent_call_judge_raw_reward_before_multiplier": process_only_context.get(
                    "raw_reward_before_multiplier"
                ),
                "agent_call_judge_state_delta_multiplier": process_only_context.get(
                    "state_delta_multiplier"
                ),
                "agent_call_judge_step_multiplier": process_only_context.get(
                    "step_multiplier"
                ),
                "agent_call_judge_raw_reward_before_budget": process_only_context.get(
                    "raw_reward_before_budget"
                ),
                "agent_call_judge_raw_reward_after_budget": process_only_context.get(
                    "raw_reward_after_budget"
                ),
                "agent_call_judge_selected_verified_level": process_only_context.get(
                    "selected_verified_level"
                ),
                "agent_call_judge_selected_verified_action": process_only_context.get(
                    "selected_verified_action"
                ),
                "agent_call_judge_path_positive_raw_before_cap": process_only_context.get(
                    "path_positive_raw_before_cap"
                ),
                "agent_call_judge_path_positive_raw_after_cap": process_only_context.get(
                    "path_positive_raw_after_cap"
                ),
                "agent_call_judge_positive_budget_used": process_only_context.get(
                    "positive_budget_used"
                ),
                "agent_call_judge_positive_budget_clipped_count": process_only_context.get(
                    "positive_budget_clipped_count"
                ),
                "agent_call_judge_path_positive_budget_remaining": process_only_context.get(
                    "path_positive_budget_remaining"
                ),
                "agent_call_judge_initial_weak_candidate": process_only_context.get(
                    "initial_weak_candidate"
                ),
                "agent_call_judge_initial_weak_applied": process_only_context.get(
                    "initial_weak_applied"
                ),
                "agent_call_judge_initial_weak_block_reason": process_only_context.get(
                    "initial_weak_block_reason"
                ),
                "agent_call_judge_initial_raw_used": process_only_context.get(
                    "initial_raw_used"
                ),
                "agent_call_judge_initial_reasoning_raw_used": process_only_context.get(
                    "initial_reasoning_raw_used"
                ),
                "agent_call_judge_initial_summarize_raw_used": process_only_context.get(
                    "initial_summarize_raw_used"
                ),
                "agent_call_judge_conclude_fallback_candidate": process_only_context.get(
                    "conclude_fallback_candidate"
                ),
                "agent_call_judge_conclude_fallback_applied": process_only_context.get(
                    "conclude_fallback_applied"
                ),
                "agent_call_judge_conclude_fallback_block_reason": process_only_context.get(
                    "conclude_fallback_block_reason"
                ),
                "agent_call_judge_conclude_positive_count_in_path": process_only_context.get(
                    "conclude_positive_count_in_path"
                ),
                "agent_call_judge_prior_positive_before_conclude": process_only_context.get(
                    "prior_positive_before_conclude"
                ),
                "agent_call_judge_process_conclude_max_full_step_idx": process_only_context.get(
                    "process_conclude_max_full_step_idx"
                ),
                "agent_call_judge_process_conclude_step3_multiplier": process_only_context.get(
                    "process_conclude_step3_multiplier"
                ),
                "agent_call_judge_process_verified_conclude_strong_raw": process_only_context.get(
                    "process_verified_conclude_strong_raw"
                ),
                "agent_call_judge_terminal_or_path_end": process_only_context.get(
                    "terminal_or_path_end"
                ),
                "agent_call_judge_planning_like_suppressed": process_only_context.get(
                    "planning_like_suppressed"
                ),
                "agent_call_judge_is_terminal_or_path_end": process_only_context.get(
                    "is_terminal_or_path_end"
                ),
                "agent_call_judge_is_answer_producing": process_only_context.get(
                    "is_answer_producing"
                ),
                "agent_call_judge_is_planning_like": process_only_context.get(
                    "is_planning_like"
                ),
                "agent_call_judge_is_verified_progress": process_only_context.get(
                    "is_verified_progress"
                ),
                "agent_call_judge_is_repair_progress": process_only_context.get(
                    "is_repair_progress"
                ),
                "agent_call_judge_is_harmful_high_conf": process_only_context.get(
                    "is_harmful_high_conf"
                ),
                "agent_call_judge_has_current_answer_evidence": process_only_context.get(
                    "has_current_answer_evidence"
                ),
                "agent_call_judge_judge_confidence": process_only_context.get(
                    "judge_confidence"
                ),
                "agent_call_judge_judge_issue_type": process_only_context.get(
                    "judge_issue_type"
                ),
                "agent_call_judge_judge_error_risk": process_only_context.get(
                    "judge_error_risk"
                ),
                "agent_call_judge_judge_outcome_contribution": process_only_context.get(
                    "judge_outcome_contribution"
                ),
                "agent_call_judge_state_quality_delta": process_only_context.get(
                    "state_quality_delta"
                ),
                "agent_call_judge_stop_quality_prior_answer": reward_info.get(
                    "stop_quality_prior_answer"
                ),
                "agent_call_judge_stop_quality_prior_ready_conclude": reward_info.get(
                    "stop_quality_prior_ready_conclude"
                ),
                "agent_call_judge_stop_quality_prior_process_ready": reward_info.get(
                    "stop_quality_prior_process_ready"
                ),
                "agent_call_judge_stop_quality_current_process_ready": reward_info.get(
                    "stop_quality_current_process_ready"
                ),
                "agent_call_judge_excluded_from_reward": bool(
                    reward_info.get("excluded_from_reward", False)
                ),
                "total_step_reward_before_judge": before,
                "total_step_reward_after_judge_candidate": candidate_after,
                "total_step_reward_after_judge_actual": actual_after,
                "total_step_reward_after_judge": actual_after,
                "agent_call_judge_reward_enabled": self.agent_call_judge_reward_enabled,
                "agent_call_judge_reward_apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            }
        )
        step.update(
            {
                key: value
                for key, value in reward_info.items()
                if key.startswith(("preanswer_support_", "judge_process_"))
                or key == "observed_core_field_count"
            }
        )
        step["reward_without_process"] = before
        step["reward_with_process"] = actual_after
        step["process_direct_reward_step"] = (
            scaled if apply_to_ppo else 0.0
        )
        # Backward-compatible scalar field; the explicit *_scaled field is the
        # value that can enter PPO when the apply flag is enabled.
        step["agent_call_judge_reward"] = scaled
        if apply_to_ppo:
            step["reward"] = actual_after
            step["agent_call_judge_reward_applied_to_ppo"] = True
        else:
            step["agent_call_judge_reward_applied_to_ppo"] = False
        return reward_info

    def _trajectory_judge_reward_totals(self, trajectory):
        steps = self._trajectory_steps(trajectory)
        before_sum = 0.0
        candidate_after_sum = 0.0
        actual_after_sum = 0.0
        for step in steps:
            before = self._to_float(
                step.get("total_step_reward_before_judge"),
                self._to_float(step.get("reward"), 0.0),
            )
            before_sum += before
            candidate_after_sum += self._to_float(
                step.get("total_step_reward_after_judge_candidate"),
                self._to_float(step.get("total_step_reward_after_judge"), before),
            )
            actual_after_sum += self._to_float(
                step.get("total_step_reward_after_judge_actual"),
                self._to_float(step.get("total_step_reward_after_judge"), before),
            )
        return before_sum, candidate_after_sum, actual_after_sum

    def _to_nullable_float(self, value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            value = value.detach().cpu().item()
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _to_nullable_bool(self, value):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in {0, 1}:
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "y", "on", "correct"}:
                return True
            if lowered in {"0", "false", "no", "n", "off", "incorrect"}:
                return False
        return None

    def _first_present_value(self, sources, keys):
        for source in sources:
            if not isinstance(source, dict):
                continue
            for key in keys:
                if key in source:
                    return source.get(key)
        return None

    def _first_non_null_value(self, sources, keys):
        for source in sources:
            if not isinstance(source, dict):
                continue
            for key in keys:
                value = source.get(key)
                if value is not None:
                    return value
        return None

    def _agent_call_judge_probe_excerpt(self, value, limit):
        if value is None:
            return ""
        if isinstance(value, (dict, list)):
            try:
                value = json.dumps(value, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                value = str(value)
        text = str(value)
        text = re.sub(
            r"(?i)(api[_-]?key|base[_-]?url|authorization|access[_-]?token|secret)"
            r"\s*[\"']?\s*[:=]\s*[\"']?[^,\s\"'}]+",
            r"\1=[REDACTED]",
            text,
        )
        text = re.sub(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+", "Bearer [REDACTED]", text)
        return self._truncate_agent_call_judge_text(text, limit)

    def _agent_call_judge_reward_answer_context(
        self,
        step,
        result=None,
    ):
        sources = [result, step]

        def first_nonempty(keys):
            for source in sources:
                if not isinstance(source, dict):
                    continue
                for key in keys:
                    value = source.get(key)
                    if value:
                        return value
            return None

        candidate_answer = first_nonempty(
            ("candidate_answer", "candidate_response", "answer")
        )
        final_answer = first_nonempty(("final_answer", "final_response"))
        return {
            "candidate_answer": candidate_answer,
            "final_answer": final_answer,
            "candidate_answer_present": bool(candidate_answer),
            "final_answer_present": bool(final_answer),
            "has_answer_for_judge_reward": bool(candidate_answer or final_answer),
        }

    def _agent_call_judge_probe_answer_context(
        self,
        step,
        result=None,
        record=None,
        pending_item=None,
    ):
        sources = [result, record, step, pending_item]

        def first_nonempty_field(field):
            for source in sources:
                if isinstance(source, dict) and source.get(field):
                    return source.get(field)
            return None

        candidate_answer = first_nonempty_field("candidate_answer")
        final_answer = first_nonempty_field("final_answer")
        candidate_response = first_nonempty_field("candidate_response")
        final_response = first_nonempty_field("final_response")
        generic_answer = first_nonempty_field("answer")
        candidate_for_reward = candidate_answer or candidate_response or generic_answer
        final_for_reward = final_answer or final_response
        return {
            "candidate_answer": candidate_for_reward,
            "final_answer": final_for_reward,
            "candidate_response": candidate_response,
            "final_response": final_response,
            "candidate_answer_present": bool(candidate_for_reward),
            "final_answer_present": bool(final_for_reward),
            "has_answer_for_judge_reward": bool(candidate_for_reward or final_for_reward),
        }

    def _agent_call_judge_probe_outcome(self, step, trajectory, record, result):
        trajectory_steps = self._trajectory_steps(trajectory)
        final_step = trajectory_steps[-1] if trajectory_steps else {}
        step_metrics = step.get("metrics") if isinstance(step.get("metrics"), dict) else {}
        final_metrics = (
            final_step.get("metrics")
            if isinstance(final_step, dict) and isinstance(final_step.get("metrics"), dict)
            else {}
        )
        sources = [result, record, step, step_metrics, final_step, final_metrics]

        task_correct = self._to_nullable_bool(
            self._first_non_null_value(sources, ("task_correct",))
        )
        if task_correct is None:
            task_correct = self._to_nullable_bool(
                self._first_non_null_value([final_metrics, step_metrics], ("correct",))
            )
        path_correct = self._to_nullable_bool(
            self._first_non_null_value(
                sources,
                ("path_correct", "final_answer_correct"),
            )
        )
        if path_correct is None:
            path_correct = self._to_nullable_bool(final_metrics.get("correct"))
        final_answer_correct = self._to_nullable_bool(
            self._first_non_null_value(sources, ("final_answer_correct",))
        )
        if final_answer_correct is None:
            final_answer_correct = path_correct

        path_final_01_reward = self._to_nullable_float(
            self._first_non_null_value(sources, ("path_final_01_reward",))
        )
        if path_final_01_reward is None and isinstance(final_step, dict):
            if final_step.get("done") or final_step.get("finalized"):
                path_final_01_reward = self._to_nullable_float(
                    final_step.get(
                        "final_01_reward",
                        self._step_final_01_reward(final_step),
                    )
                )
        return {
            "task_correct": task_correct,
            "path_correct": path_correct,
            "path_final_01_reward": path_final_01_reward,
            "task_final_01_reward": self._to_nullable_float(
                self._first_non_null_value(sources, ("task_final_01_reward",))
            ),
            "final_answer_correct": final_answer_correct,
            "raw_reward": self._to_nullable_float(
                self._first_non_null_value(
                    [step, final_step, result, record],
                    ("raw_reward",),
                )
            ),
        }

    def _agent_call_judge_reward_probe_diagnostics(
        self,
        step,
        *,
        record=None,
        pending_item=None,
        result=None,
    ):
        sources = [result, record, step, pending_item]
        process_card = self._get_step_process_card(step)
        action_name = step.get("executed_action_name") if isinstance(step, dict) else None
        answer_context = self._agent_call_judge_probe_answer_context(
            step,
            result,
            record,
            pending_item,
        )
        error_type = self._first_present_value(
            sources,
            ("error_type", "agent_call_judge_error_type", "judge_error_type"),
        )
        source = self._first_present_value(
            sources,
            ("source", "agent_call_judge_source", "judge_source"),
        )
        attempt_error_types = self._first_present_value(
            sources,
            ("attempt_error_types", "agent_call_judge_attempt_error_types"),
        )
        if not isinstance(attempt_error_types, list):
            attempt_error_types = []
        error_labels = {
            str(item).strip().lower()
            for item in attempt_error_types
            if item is not None
        }
        if error_type is not None:
            error_labels.add(str(error_type).strip().lower())
        if source is not None:
            error_labels.add(str(source).strip().lower())
        explicit_timeout = self._first_present_value(
            sources,
            ("judge_timeout", "agent_call_judge_timeout", "timeout_violation", "agent_call_judge_timeout_violation"),
        )
        if isinstance(explicit_timeout, str):
            explicit_timeout = explicit_timeout.strip().lower() in {"1", "true", "yes", "y", "on"}
        explicit_wrong_content = self._first_present_value(
            sources,
            ("judge_provider_wrong_content", "agent_call_judge_provider_wrong_content"),
        )
        if isinstance(explicit_wrong_content, str):
            explicit_wrong_content = explicit_wrong_content.strip().lower() in {"1", "true", "yes", "y", "on"}
        judge_timeout = bool(
            explicit_timeout
            or any(
                label in {"timeout", "api_timeout", "request_timeout", "timeout_deadline_exceeded"}
                for label in error_labels
            )
        )
        provider_wrong_content = bool(
            explicit_wrong_content
            or "provider_wrong_content" in error_labels
        )

        judge_future_total_sec = self._to_nullable_float(
            self._first_present_value(
                sources,
                ("judge_future_total_sec", "agent_call_judge_future_total_sec", "submit_to_complete_sec"),
            )
        )
        if judge_future_total_sec is None:
            submit_time = self._first_present_value(
                [pending_item, record, result, step],
                ("submit_time", "agent_call_judge_submit_time"),
            )
            complete_time = self._first_present_value(
                [result, record, step],
                ("complete_time", "agent_call_judge_complete_time"),
            )
            submit_time = self._to_nullable_float(submit_time)
            complete_time = self._to_nullable_float(complete_time)
            if submit_time is not None and complete_time is not None:
                judge_future_total_sec = max(complete_time - submit_time, 0.0)

        process_card_parse_ok = bool(
            self._first_present_value(
                [step, record, result],
                ("process_card_parse_ok",),
            )
        )
        process_card_has_answer = self._to_nullable_bool(
            self._first_present_value(
                [process_card, step, record, result],
                ("process_card_has_answer", "has_answer"),
            )
        )
        collect_time = time.monotonic()
        submit_time = self._to_nullable_float(
            self._first_present_value(
                [pending_item, record, result, step],
                ("submit_time", "agent_call_judge_submit_time"),
            )
        )
        submit_to_collect_elapsed_sec = self._to_nullable_float(
            self._first_present_value(
                sources,
                (
                    "judge_submit_to_collect_elapsed_sec",
                    "agent_call_judge_submit_to_collect_elapsed_sec",
                ),
            )
        )
        if submit_to_collect_elapsed_sec is None and submit_time is not None:
            submit_to_collect_elapsed_sec = max(collect_time - submit_time, 0.0)
        done_before_collect = self._first_present_value(
            sources,
            ("judge_done_before_collect", "agent_call_judge_done_before_collect"),
        )
        if done_before_collect is None and isinstance(pending_item, dict):
            future = pending_item.get("future")
            if future is not None:
                try:
                    done_before_collect = bool(future.done())
                except Exception:
                    done_before_collect = None

        return {
            "process_card_parse_ok": process_card_parse_ok,
            "process_card_ready_to_terminate": get_process_card_ready_to_terminate(process_card),
            "process_card_has_answer": process_card_has_answer,
            "process_card_quality": self._first_present_value(
                [process_card, step, record, result],
                ("process_card_quality", "quality"),
            ),
            "process_card_excerpt": self._agent_call_judge_probe_excerpt(
                process_card or step.get("process_card_raw_text"),
                800,
            ),
            "is_terminal_action": str(action_name or "").strip().lower() in TERMINATION_ACTIONS,
            "candidate_answer_excerpt": self._agent_call_judge_probe_excerpt(
                answer_context["candidate_answer"],
                300,
            ),
            "final_answer_excerpt": self._agent_call_judge_probe_excerpt(
                answer_context["final_answer"],
                300,
            ),
            "candidate_response_excerpt": self._agent_call_judge_probe_excerpt(
                answer_context["candidate_response"],
                500,
            ),
            "final_response_excerpt": self._agent_call_judge_probe_excerpt(
                answer_context["final_response"],
                500,
            ),
            "candidate_answer_present": answer_context["candidate_answer_present"],
            "final_answer_present": answer_context["final_answer_present"],
            "has_answer_for_judge_reward": answer_context[
                "has_answer_for_judge_reward"
            ],
            "judge_latency_sec": self._to_nullable_float(
                self._first_present_value(
                    sources,
                    ("latency_sec", "judge_latency_sec", "agent_call_judge_latency_sec"),
                )
            ),
            "judge_future_total_sec": judge_future_total_sec,
            "judge_queue_wait_sec": self._to_nullable_float(
                self._first_present_value(
                    sources,
                    ("judge_queue_wait_sec", "agent_call_judge_queue_wait_sec", "queue_wait_sec"),
                )
            ),
            "judge_collect_wait_sec": self._to_nullable_float(
                self._first_present_value(
                    sources,
                    ("judge_collect_wait_sec", "agent_call_judge_collect_wait_sec"),
                )
            ),
            "judge_submit_to_collect_elapsed_sec": submit_to_collect_elapsed_sec,
            "judge_done_before_collect": self._to_nullable_bool(done_before_collect),
            "judge_residual_at_collect_sec": self._to_nullable_float(
                self._first_present_value(
                    sources,
                    (
                        "judge_residual_at_collect_sec",
                        "agent_call_judge_residual_at_collect_sec",
                    ),
                )
            ),
            "fallback_reason": self._first_present_value(
                sources,
                ("fallback_reason", "agent_call_judge_fallback_reason"),
            ),
            "fallback_model": self._first_present_value(
                sources,
                ("fallback_model", "agent_call_judge_fallback_model"),
            ),
            "primary_model": self._first_present_value(
                sources,
                ("primary_model", "agent_call_judge_primary_model"),
            ),
            "judge_timeout": judge_timeout,
            "judge_provider_wrong_content": provider_wrong_content,
        }

    def _write_agent_call_judge_reward_probe(
        self,
        step,
        trajectory=None,
        *,
        record=None,
        pending_item=None,
        result=None,
    ):
        if not self.agent_call_judge_reward_probe_enabled or not isinstance(step, dict):
            return
        before_sum, candidate_after_sum, actual_after_sum = self._trajectory_judge_reward_totals(
            trajectory
        )
        diagnostics = self._agent_call_judge_reward_probe_diagnostics(
            step,
            record=record,
            pending_item=pending_item,
            result=result,
        )
        trajectory_steps = self._trajectory_steps(trajectory)
        path_length = len(trajectory_steps)
        path_end_state = self._annotate_agent_call_judge_path_end_state(
            step,
            trajectory,
        )
        is_final_step = path_end_state["is_final_step"]
        outcome = self._agent_call_judge_probe_outcome(
            step,
            trajectory,
            record,
            result,
        )
        judge_sources = [result, step]
        role_contract = self._get_agent_role_contract(step)
        before_reward = self._to_float(
            step.get("total_step_reward_before_judge"),
            self._to_float(step.get("reward"), 0.0),
        )
        scaled_reward = self._to_float(
            step.get("agent_call_judge_reward_scaled"),
            0.0,
        )
        candidate_reward = before_reward + scaled_reward
        actual_reward = (
            candidate_reward
            if bool(step.get("agent_call_judge_reward_applied_to_ppo", False))
            else before_reward
        )
        path_adv_cfg = agent_call_judge_path_process_adv_config(
            self._agent_call_judge_reward_config()
        )
        early_stop_cfg = agent_call_judge_early_stop_prior_config(
            self._agent_call_judge_reward_config()
        )
        early_stop_probe = agent_call_judge_early_stop_prior_diagnostics(
            step,
            self._agent_call_judge_reward_config(),
            path_len=step.get(
                "path_len",
                step.get(
                    "path_length",
                    step.get("agent_call_judge_state_path_length"),
                ),
            ),
            update_stage=False,
        )
        payload = {
            "record_type": "agent_call_judge_reward_probe",
            "run_id": self.agent_call_judge_reward_run_id,
            "candidate_name": self.agent_call_judge_resolved_candidate_name,
            "requested_candidate_name": self.agent_call_judge_requested_candidate_name,
            "resolved_candidate_name": self.agent_call_judge_resolved_candidate_name,
            "mapping_version": self.agent_call_judge_reward_mapping_version,
            "mapping_config_hash": self.agent_call_judge_mapping_config_hash,
            "positive_scale": self.agent_call_judge_repaired_effective_config[
                "positive_scale"
            ],
            "negative_scale": self.agent_call_judge_repaired_effective_config[
                "negative_scale"
            ],
            "global_reward_weight": self.agent_call_judge_repaired_effective_config[
                "global_reward_weight"
            ],
            "positive_path_budget": self.agent_call_judge_repaired_effective_config[
                "positive_path_budget"
            ],
            "negative_path_budget": self.agent_call_judge_repaired_effective_config[
                "negative_path_budget"
            ],
            "weak_original_eligible": step.get(
                "judge_process_weak_original_eligible"
            ),
            "weak_hard_no_progress_pass": step.get(
                "judge_process_weak_hard_no_progress_pass"
            ),
            "weak_rejected_reason": step.get(
                "judge_process_weak_rejected_reason"
            ),
            "path_has_strong_positive": step.get(
                "judge_process_path_has_strong_positive"
            ),
            "weak_path_supplement_candidate": step.get(
                "judge_process_weak_path_supplement_candidate"
            ),
            "weak_path_supplement_rank": step.get(
                "judge_process_weak_path_supplement_rank"
            ),
            "weak_path_supplement_selected": step.get(
                "judge_process_weak_path_supplement_selected"
            ),
            "weak_path_supplement_zero_reason": step.get(
                "judge_process_weak_path_supplement_zero_reason"
            ),
            "strong_reward_mass": step.get("judge_process_strong_reward_mass"),
            "weak_reward_mass": step.get("judge_process_weak_reward_mass"),
            "final_process_reward": step.get(
                "judge_process_final_process_reward"
            ),
            "apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            "task_id": self._first_present_value(
                [step, record, pending_item],
                ("task_id", "task_hash"),
            ),
            "path_id": self._get_step_canonical_path_id(
                step,
                self._first_present_value(
                    [pending_item, record],
                    ("path_id", "canonical_path_id"),
                ),
            ),
            "runtime_path_id": self._first_present_value(
                [step, pending_item, record],
                ("runtime_path_id",),
            ),
            "canonical_path_id": self._first_present_value(
                [step, pending_item, record],
                ("canonical_path_id",),
            ),
            "original_path_id": step.get("original_path_id"),
            "lineage_path_id": step.get("lineage_path_id"),
            "step_uid": self._get_step_uid(step)
            or self._first_present_value([pending_item, record], ("step_uid",)),
            "step_idx": self._first_present_value(
                [step, pending_item, record],
                ("step_idx",),
            ),
            "path_length": path_length,
            "path_len": step.get("path_len", path_length),
            "is_len1_path": step.get("is_len1_path", path_length == 1),
            "prefix_length": self._first_present_value(
                [step, pending_item, record],
                ("agent_call_judge_prefix_length", "prefix_length"),
            ),
            "is_final_step": is_final_step,
            "actual_path_ended": path_end_state["actual_path_ended"],
            "max_turn_final": path_end_state["max_turn_final"],
            "path_end_reason": path_end_state["path_end_reason"],
            "state_previous_action": step.get("agent_call_judge_state_previous_action"),
            "state_any_prior_answer_evidence": step.get(
                "agent_call_judge_state_any_prior_answer_evidence"
            ),
            "has_prior_answer_evidence": step.get(
                "has_prior_answer_evidence",
                step.get("agent_call_judge_state_any_prior_answer_evidence"),
            ),
            "state_prior_ready_conclude": step.get(
                "agent_call_judge_state_prior_ready_conclude"
            ),
            "state_prior_process_ready": step.get(
                "agent_call_judge_state_prior_process_ready"
            ),
            "state_prior_ready_to_terminate": step.get(
                "agent_call_judge_state_prior_ready_to_terminate"
            ),
            "executed_action_name": step.get("executed_action_name"),
            "is_terminal_action": diagnostics["is_terminal_action"],
            "policy_action": step.get("action"),
            "executed_agent_role": step.get("executed_agent_role"),
            "role_contract_excerpt": self._agent_call_judge_probe_excerpt(
                role_contract,
                500,
            ),
            "task_correct": outcome["task_correct"],
            "path_correct": outcome["path_correct"],
            "path_final_01_reward": outcome["path_final_01_reward"],
            "task_final_01_reward": outcome["task_final_01_reward"],
            "final_answer_correct": outcome["final_answer_correct"],
            "raw_reward": outcome["raw_reward"],
            "process_card_parse_ok": diagnostics["process_card_parse_ok"],
            "process_card_ready_to_terminate": diagnostics[
                "process_card_ready_to_terminate"
            ],
            "has_process_evidence": step.get(
                "has_process_evidence",
                diagnostics["process_card_ready_to_terminate"],
            ),
            "process_card_has_answer": diagnostics["process_card_has_answer"],
            "process_card_quality": diagnostics["process_card_quality"],
            "process_card_excerpt": diagnostics["process_card_excerpt"],
            "final_01_reward": self._to_float(step.get("final_01_reward"), 0.0),
            "existing_process_reward": self._to_float(
                step.get("existing_process_reward"),
                0.0,
            ),
            "existing_step_reward_before_judge": before_reward,
            "judge_verdict": self._first_present_value(
                judge_sources,
                ("verdict", "agent_call_judge_verdict"),
            ),
            "judge_schema_version": self._first_present_value(
                judge_sources,
                ("judge_schema_version", "schema_version", "agent_call_judge_schema_version"),
            ),
            "judge_issue_type": self._first_present_value(
                judge_sources,
                ("issue_type", "agent_call_judge_issue_type"),
            ),
            "judge_necessary": self._to_nullable_bool(
                self._first_present_value(
                    judge_sources,
                    ("necessary", "agent_call_judge_necessary"),
                )
            ),
            "judge_necessity": self._to_nullable_bool(
                self._first_present_value(
                    judge_sources,
                    ("necessity", "agent_call_judge_necessity"),
                )
            ),
            "judge_role_aligned": self._to_nullable_bool(
                self._first_present_value(
                    judge_sources,
                    ("role_aligned", "agent_call_judge_role_aligned"),
                )
            ),
            "judge_evidence_grounded": self._to_nullable_bool(
                self._first_present_value(
                    judge_sources,
                    ("evidence_grounded", "agent_call_judge_evidence_grounded"),
                )
            ),
            "judge_new_contribution": self._first_present_value(
                judge_sources,
                ("new_contribution", "agent_call_judge_new_contribution"),
            ),
            "judge_outcome_contribution": self._first_present_value(
                judge_sources,
                ("outcome_contribution", "agent_call_judge_outcome_contribution"),
            ),
            "judge_error_risk": self._first_present_value(
                judge_sources,
                ("error_risk", "agent_call_judge_error_risk"),
            ),
            "judge_finalization_readiness": self._first_present_value(
                judge_sources,
                ("finalization_readiness", "agent_call_judge_finalization_readiness"),
            ),
            "judge_confidence": self._first_present_value(
                judge_sources,
                ("confidence", "agent_call_judge_confidence"),
            ),
            "judge_rationale": self._first_present_value(
                judge_sources,
                ("rationale", "agent_call_judge_rationale"),
            ),
            "judge_issue": self._first_present_value(
                judge_sources,
                ("issue", "agent_call_judge_issue"),
            ),
            "judge_grounded": self._to_nullable_bool(
                self._first_present_value(
                    judge_sources,
                    ("grounded", "agent_call_judge_grounded"),
                )
            ),
            "judge_termination_readiness": self._first_present_value(
                judge_sources,
                ("termination_readiness", "agent_call_judge_termination_readiness"),
            ),
            "judge_parse_error": self._first_present_value(
                judge_sources,
                ("parse_error", "agent_call_judge_parse_error"),
            ),
            "judge_termination_safe": self._to_nullable_bool(
                self._first_present_value(
                    judge_sources,
                    ("termination_safe", "agent_call_judge_termination_safe"),
                )
            ),
            "candidate_answer_present": diagnostics["candidate_answer_present"],
            "final_answer_present": diagnostics["final_answer_present"],
            "has_final_answer_evidence": step.get(
                "has_final_answer_evidence",
                diagnostics["final_answer_present"],
            ),
            "has_answer_for_judge_reward": diagnostics[
                "has_answer_for_judge_reward"
            ],
            "candidate_answer_excerpt": diagnostics["candidate_answer_excerpt"],
            "final_answer_excerpt": diagnostics["final_answer_excerpt"],
            "agent_output_excerpt": self._agent_call_judge_probe_excerpt(
                step.get("agent_output_text")
                or step.get("raw_agent_output_text")
                or step.get("cleaned_step_data")
                or step.get("step_data"),
                500,
            ),
            "previous_context_excerpt": self._agent_call_judge_probe_excerpt(
                step.get("previous_compact_context") or step.get("compact_context"),
                500,
            ),
            "candidate_response_excerpt": diagnostics[
                "candidate_response_excerpt"
            ],
            "final_response_excerpt": diagnostics["final_response_excerpt"],
            "judge_source": self._first_present_value(
                judge_sources,
                ("source", "agent_call_judge_source"),
            ),
            "judge_error_type": self._first_present_value(
                judge_sources,
                ("error_type", "agent_call_judge_error_type"),
            ),
            "judge_latency_sec": diagnostics["judge_latency_sec"],
            "judge_future_total_sec": diagnostics["judge_future_total_sec"],
            "judge_queue_wait_sec": diagnostics["judge_queue_wait_sec"],
            "judge_collect_wait_sec": diagnostics["judge_collect_wait_sec"],
            "judge_submit_to_collect_elapsed_sec": diagnostics[
                "judge_submit_to_collect_elapsed_sec"
            ],
            "judge_done_before_collect": diagnostics["judge_done_before_collect"],
            "judge_residual_at_collect_sec": diagnostics[
                "judge_residual_at_collect_sec"
            ],
            "fallback_used": bool(
                self._first_present_value(
                    judge_sources,
                    ("fallback_used", "agent_call_judge_fallback_used"),
                )
            ),
            "fallback_success": bool(
                self._first_present_value(
                    judge_sources,
                    ("fallback_success", "agent_call_judge_fallback_success"),
                )
            ),
            "fallback_reason": diagnostics["fallback_reason"],
            "fallback_model": diagnostics["fallback_model"],
            "primary_model": diagnostics["primary_model"],
            "judge_timeout": diagnostics["judge_timeout"],
            "judge_provider_wrong_content": diagnostics[
                "judge_provider_wrong_content"
            ],
            "agent_call_judge_reward_raw": self._to_float(
                step.get("agent_call_judge_reward_raw"),
                0.0,
            ),
            "agent_call_judge_reward_clipped": self._to_float(
                step.get("agent_call_judge_reward_clipped"),
                0.0,
            ),
            "agent_call_judge_reward_scaled": scaled_reward,
            "agent_call_judge_reward_weight": self._to_float(
                step.get("agent_call_judge_reward_weight"),
                self.agent_call_judge_reward_weight,
            ),
            "agent_call_judge_reward_reason": step.get("agent_call_judge_reward_reason"),
            "agent_call_judge_reward_mapping_version": step.get(
                "agent_call_judge_reward_mapping_version",
                self.agent_call_judge_reward_mapping_version,
            ),
            "agent_call_judge_stop_quality_effective_config": step.get(
                "agent_call_judge_stop_quality_effective_config"
            ),
            "agent_call_judge_stop_process_context": step.get(
                "agent_call_judge_stop_process_context"
            ),
            "agent_call_judge_process_only_effective_config": step.get(
                "agent_call_judge_process_only_effective_config"
            ),
            "agent_call_judge_process_only_context": step.get(
                "agent_call_judge_process_only_context"
            ),
            "agent_call_judge_raw_reward_before_multiplier": step.get(
                "agent_call_judge_raw_reward_before_multiplier"
            ),
            "agent_call_judge_state_delta_multiplier": step.get(
                "agent_call_judge_state_delta_multiplier"
            ),
            "agent_call_judge_step_multiplier": step.get(
                "agent_call_judge_step_multiplier"
            ),
            "agent_call_judge_raw_reward_before_budget": step.get(
                "agent_call_judge_raw_reward_before_budget"
            ),
            "agent_call_judge_raw_reward_after_budget": step.get(
                "agent_call_judge_raw_reward_after_budget"
            ),
            "agent_call_judge_selected_verified_level": step.get(
                "agent_call_judge_selected_verified_level"
            ),
            "agent_call_judge_selected_verified_action": step.get(
                "agent_call_judge_selected_verified_action"
            ),
            "agent_call_judge_path_positive_raw_before_cap": step.get(
                "agent_call_judge_path_positive_raw_before_cap"
            ),
            "agent_call_judge_path_positive_raw_after_cap": step.get(
                "agent_call_judge_path_positive_raw_after_cap"
            ),
            "agent_call_judge_positive_budget_used": step.get(
                "agent_call_judge_positive_budget_used"
            ),
            "agent_call_judge_positive_budget_clipped_count": step.get(
                "agent_call_judge_positive_budget_clipped_count"
            ),
            "agent_call_judge_path_positive_budget_remaining": step.get(
                "agent_call_judge_path_positive_budget_remaining"
            ),
            "agent_call_judge_initial_weak_candidate": step.get(
                "agent_call_judge_initial_weak_candidate"
            ),
            "agent_call_judge_initial_weak_applied": step.get(
                "agent_call_judge_initial_weak_applied"
            ),
            "agent_call_judge_initial_weak_block_reason": step.get(
                "agent_call_judge_initial_weak_block_reason"
            ),
            "agent_call_judge_initial_raw_used": step.get(
                "agent_call_judge_initial_raw_used"
            ),
            "agent_call_judge_initial_reasoning_raw_used": step.get(
                "agent_call_judge_initial_reasoning_raw_used"
            ),
            "agent_call_judge_initial_summarize_raw_used": step.get(
                "agent_call_judge_initial_summarize_raw_used"
            ),
            "agent_call_judge_conclude_fallback_candidate": step.get(
                "agent_call_judge_conclude_fallback_candidate"
            ),
            "agent_call_judge_conclude_fallback_applied": step.get(
                "agent_call_judge_conclude_fallback_applied"
            ),
            "agent_call_judge_conclude_fallback_block_reason": step.get(
                "agent_call_judge_conclude_fallback_block_reason"
            ),
            "agent_call_judge_conclude_positive_count_in_path": step.get(
                "agent_call_judge_conclude_positive_count_in_path"
            ),
            "agent_call_judge_prior_positive_before_conclude": step.get(
                "agent_call_judge_prior_positive_before_conclude"
            ),
            "agent_call_judge_process_conclude_max_full_step_idx": step.get(
                "agent_call_judge_process_conclude_max_full_step_idx"
            ),
            "agent_call_judge_process_conclude_step3_multiplier": step.get(
                "agent_call_judge_process_conclude_step3_multiplier"
            ),
            "agent_call_judge_process_verified_conclude_strong_raw": step.get(
                "agent_call_judge_process_verified_conclude_strong_raw"
            ),
            "agent_call_judge_terminal_or_path_end": step.get(
                "agent_call_judge_terminal_or_path_end"
            ),
            "agent_call_judge_planning_like_suppressed": step.get(
                "agent_call_judge_planning_like_suppressed"
            ),
            "agent_call_judge_is_terminal_or_path_end": step.get(
                "agent_call_judge_is_terminal_or_path_end"
            ),
            "agent_call_judge_is_answer_producing": step.get(
                "agent_call_judge_is_answer_producing"
            ),
            "agent_call_judge_is_planning_like": step.get(
                "agent_call_judge_is_planning_like"
            ),
            "agent_call_judge_is_verified_progress": step.get(
                "agent_call_judge_is_verified_progress"
            ),
            "agent_call_judge_is_repair_progress": step.get(
                "agent_call_judge_is_repair_progress"
            ),
            "agent_call_judge_is_harmful_high_conf": step.get(
                "agent_call_judge_is_harmful_high_conf"
            ),
            "agent_call_judge_has_current_answer_evidence": step.get(
                "agent_call_judge_has_current_answer_evidence"
            ),
            "has_current_answer_evidence": step.get(
                "has_current_answer_evidence",
                step.get("agent_call_judge_has_current_answer_evidence"),
            ),
            "agent_call_judge_judge_confidence": step.get(
                "agent_call_judge_judge_confidence"
            ),
            "agent_call_judge_judge_issue_type": step.get(
                "agent_call_judge_judge_issue_type"
            ),
            "agent_call_judge_judge_error_risk": step.get(
                "agent_call_judge_judge_error_risk"
            ),
            "agent_call_judge_judge_outcome_contribution": step.get(
                "agent_call_judge_judge_outcome_contribution"
            ),
            "agent_call_judge_state_quality_delta": step.get(
                "agent_call_judge_state_quality_delta"
            ),
            "agent_call_judge_stop_quality_prior_answer": step.get(
                "agent_call_judge_stop_quality_prior_answer"
            ),
            "agent_call_judge_stop_quality_prior_ready_conclude": step.get(
                "agent_call_judge_stop_quality_prior_ready_conclude"
            ),
            "agent_call_judge_stop_quality_prior_process_ready": step.get(
                "agent_call_judge_stop_quality_prior_process_ready"
            ),
            "agent_call_judge_stop_quality_current_process_ready": step.get(
                "agent_call_judge_stop_quality_current_process_ready"
            ),
            "agent_call_judge_excluded_from_reward": step.get(
                "agent_call_judge_excluded_from_reward",
                False,
            ),
            "total_step_reward_before_judge": before_reward,
            "total_step_reward_after_judge": actual_reward,
            "total_step_reward_after_judge_candidate": candidate_reward,
            "total_step_reward_after_judge_actual": actual_reward,
            "total_trajectory_reward_before_judge": before_sum,
            "total_trajectory_reward_after_judge_candidate": candidate_after_sum,
            "total_trajectory_reward_after_judge_actual": actual_after_sum,
            "total_trajectory_reward_after_judge": actual_after_sum,
            "agent_call_judge_reward_enabled": self.agent_call_judge_reward_enabled,
            "agent_call_judge_reward_apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            "path_process_score": step.get("path_process_score", 0.0),
            "path_process_score_components": step.get(
                "path_process_score_components",
                [],
            ),
            "path_process_score_step_contribution": step.get(
                "path_process_score_step_contribution",
                0.0,
            ),
            "path_process_score_step_components": step.get(
                "path_process_score_step_components",
                [],
            ),
            "path_process_adv_enabled": step.get(
                "path_process_adv_enabled",
                path_adv_cfg["enabled"],
            ),
            "path_process_adv_mode": step.get(
                "path_process_adv_mode",
                path_adv_cfg["mode"],
            ),
            "path_process_adv_score_norm": step.get(
                "path_process_adv_score_norm",
                path_adv_cfg["score_norm"],
            ),
            "path_process_adv_score_delta": step.get(
                "path_process_adv_score_delta",
                0.0,
            ),
            "path_process_adv_scaled_delta": step.get(
                "path_process_adv_scaled_delta",
                0.0,
            ),
            "path_process_adv_raw": step.get("path_process_adv_raw", 0.0),
            "path_process_adv_clipped": step.get("path_process_adv_clipped", 0.0),
            "path_process_adv_weight": step.get(
                "path_process_adv_weight",
                path_adv_cfg["weight"],
            ),
            "path_process_adv_apply_negative": step.get(
                "path_process_adv_apply_negative",
                path_adv_cfg["apply_negative"],
            ),
            "path_process_adv_bonus": step.get("path_process_adv_bonus", 0.0),
            "path_process_adv_step_bonus": step.get(
                "path_process_adv_step_bonus",
                0.0,
            ),
            "path_process_adv_outcome_gate_enabled": step.get(
                "path_process_adv_outcome_gate_enabled",
                path_adv_cfg["outcome_gate_enabled"],
            ),
            "path_process_adv_outcome_gate_allowed": step.get(
                "path_process_adv_outcome_gate_allowed",
                True,
            ),
            "path_process_adv_outcome_gate_block_reason": step.get(
                "path_process_adv_outcome_gate_block_reason"
            ),
            "path_process_adv_final_reward_used": step.get(
                "path_process_adv_final_reward_used"
            ),
            "path_process_adv_sibling_mean": step.get(
                "path_process_adv_sibling_mean",
                0.0,
            ),
            "path_process_adv_sibling_std": step.get(
                "path_process_adv_sibling_std",
                0.0,
            ),
            "path_process_adv_rank_in_task": step.get(
                "path_process_adv_rank_in_task"
            ),
            "path_process_adv_initial_reasoning_multiplier": step.get(
                "path_process_adv_initial_reasoning_multiplier",
                path_adv_cfg["initial_reasoning_multiplier"],
            ),
            "path_process_adv_initial_summarize_multiplier": step.get(
                "path_process_adv_initial_summarize_multiplier",
                path_adv_cfg["initial_summarize_multiplier"],
            ),
            "path_process_adv_high_precision_component_count": step.get(
                "path_process_adv_high_precision_component_count",
                0,
            ),
            "path_process_adv_weak_component_count": step.get(
                "path_process_adv_weak_component_count",
                0,
            ),
            "path_process_adv_initial_component_count": step.get(
                "path_process_adv_initial_component_count",
                0,
            ),
            "path_process_adv_task_key": step.get("path_process_adv_task_key"),
            "path_process_adv_task_key_source": step.get(
                "path_process_adv_task_key_source"
            ),
            "path_process_adv_sibling_count": step.get(
                "path_process_adv_sibling_count"
            ),
            "path_process_adv_unknown_task_key": step.get(
                "path_process_adv_unknown_task_key",
                False,
            ),
            "unknown_task_key_count": step.get("unknown_task_key_count", 0),
            "path_process_adv_advantage_device": step.get(
                "path_process_adv_advantage_device"
            ),
            "path_process_adv_advantage_dtype": step.get(
                "path_process_adv_advantage_dtype"
            ),
            "path_process_adv_device_match": step.get(
                "path_process_adv_device_match"
            ),
            "early_stop_prior_enabled": step.get(
                "early_stop_prior_enabled",
                early_stop_probe.get("early_stop_prior_enabled", early_stop_cfg["enabled"]),
            ),
            "early_stop_prior_candidate_name": step.get(
                "early_stop_prior_candidate_name",
                early_stop_probe.get("early_stop_prior_candidate_name"),
            ),
            "early_stop_prior_configured_penalty": step.get(
                "early_stop_prior_configured_penalty",
                early_stop_probe.get("early_stop_prior_configured_penalty"),
            ),
            "early_stop_prior_applied_penalty": step.get(
                "early_stop_prior_applied_penalty",
                early_stop_probe.get("early_stop_prior_applied_penalty", 0.0),
            ),
            "early_stop_prior_candidate": step.get(
                "early_stop_prior_candidate",
                early_stop_probe.get("early_stop_prior_candidate", False),
            ),
            "early_stop_prior_structural_candidate": step.get(
                "early_stop_prior_structural_candidate",
                early_stop_probe.get("early_stop_prior_structural_candidate", False),
            ),
            "early_stop_prior_eligible": step.get(
                "early_stop_prior_eligible",
                early_stop_probe.get("early_stop_prior_eligible", False),
            ),
            "early_stop_prior_applied": step.get(
                "early_stop_prior_applied",
                early_stop_probe.get("early_stop_prior_applied", False),
            ),
            "early_stop_prior_penalty": step.get(
                "early_stop_prior_penalty",
                early_stop_probe.get("early_stop_prior_penalty", 0.0),
            ),
            "early_stop_prior_block_reason": step.get(
                "early_stop_prior_block_reason",
                early_stop_probe.get("early_stop_prior_block_reason", "not_evaluated"),
            ),
            "early_stop_prior_structural_block_reason": step.get(
                "early_stop_prior_structural_block_reason",
                early_stop_probe.get("early_stop_prior_structural_block_reason"),
            ),
            "early_stop_prior_eligibility_block_reason": step.get(
                "early_stop_prior_eligibility_block_reason",
                early_stop_probe.get("early_stop_prior_eligibility_block_reason"),
            ),
            "early_stop_prior_apply_block_reason": step.get(
                "early_stop_prior_apply_block_reason",
                early_stop_probe.get("early_stop_prior_apply_block_reason"),
            ),
            "early_stop_prior_apply_to_advantage": step.get(
                "early_stop_prior_apply_to_advantage",
                early_stop_cfg["apply_to_advantage"],
            ),
            "early_stop_prior_apply_after_advantage_norm": step.get(
                "early_stop_prior_apply_after_advantage_norm",
                early_stop_cfg["apply_after_advantage_norm"],
            ),
            "early_stop_prior_max_step_idx": step.get(
                "early_stop_prior_max_step_idx",
                early_stop_cfg["max_step_idx"],
            ),
            "early_stop_prior_max_path_len": step.get(
                "early_stop_prior_max_path_len",
                early_stop_cfg["max_path_len"],
            ),
            "early_stop_prior_only_len1_path": step.get(
                "early_stop_prior_only_len1_path",
                early_stop_cfg["only_len1_path"],
            ),
            "early_stop_prior_require_no_answer_evidence": step.get(
                "early_stop_prior_require_no_answer_evidence",
                early_stop_cfg["require_no_answer_evidence"],
            ),
            "early_stop_prior_require_no_process_evidence": step.get(
                "early_stop_prior_require_no_process_evidence",
                early_stop_cfg["require_no_process_evidence"],
            ),
            "early_stop_prior_hard_mask": step.get(
                "early_stop_prior_hard_mask",
                early_stop_cfg["hard_mask"],
            ),
            "step0_terminate": step.get(
                "step0_terminate",
                diagnostics["is_terminal_action"]
                and int(self._to_float(step.get("step_idx"), -1)) == 0,
            ),
            "step1_terminate": step.get("step1_terminate", False),
            "short_terminate": step.get("short_terminate", False),
            "no_answer_short_terminate": step.get(
                "no_answer_short_terminate",
                False,
            ),
            "is_short_path": step.get("is_short_path", False),
            "has_prior_answer_evidence": step.get(
                "has_prior_answer_evidence",
                early_stop_probe.get("has_prior_answer_evidence"),
            ),
            "has_current_answer_evidence": step.get(
                "has_current_answer_evidence",
                early_stop_probe.get("has_current_answer_evidence"),
            ),
            "has_final_answer_evidence": step.get(
                "has_final_answer_evidence",
                early_stop_probe.get("has_final_answer_evidence"),
            ),
            "has_any_answer_evidence": step.get(
                "has_any_answer_evidence",
                early_stop_probe.get("has_any_answer_evidence"),
            ),
            "has_any_answer_evidence_resolved": step.get(
                "has_any_answer_evidence_resolved",
                early_stop_probe.get("has_any_answer_evidence_resolved"),
            ),
            "answer_evidence_source": step.get(
                "answer_evidence_source",
                early_stop_probe.get("answer_evidence_source"),
            ),
            "missing_answer_evidence_fields": step.get(
                "missing_answer_evidence_fields",
                early_stop_probe.get("missing_answer_evidence_fields"),
            ),
            "answer_evidence_resolution_block_reason": step.get(
                "answer_evidence_resolution_block_reason",
                early_stop_probe.get("answer_evidence_resolution_block_reason"),
            ),
            "final_advantage_before_process_adv": step.get(
                "final_advantage_before_process_adv"
            ),
            "final_advantage_after_process_adv": step.get(
                "final_advantage_after_process_adv"
            ),
            "final_advantage_before_early_stop_prior": step.get(
                "final_advantage_before_early_stop_prior"
            ),
            "final_advantage_after_early_stop_prior": step.get(
                "final_advantage_after_early_stop_prior"
            ),
            "final_advantage_delta_from_early_stop_prior": step.get(
                "final_advantage_delta_from_early_stop_prior"
            ),
            "success_onset_bonus_enabled": step.get("success_onset_bonus_enabled"),
            "success_onset_require_final_correct": step.get(
                "success_onset_require_final_correct"
            ),
            "success_onset_base_bonus": step.get("success_onset_base_bonus"),
            "success_onset_action_multiplier": step.get(
                "success_onset_action_multiplier"
            ),
            "success_onset_applied_bonus": step.get("success_onset_applied_bonus"),
            "success_onset_structural_candidate": step.get(
                "success_onset_structural_candidate"
            ),
            "success_onset_eligible": step.get("success_onset_eligible"),
            "success_onset_applied": step.get("success_onset_applied"),
            "success_onset_block_reason": step.get("success_onset_block_reason"),
            "success_onset_is_first_answer_onset": step.get(
                "success_onset_is_first_answer_onset"
            ),
            "success_onset_first_answer_onset_step_idx": step.get(
                "success_onset_first_answer_onset_step_idx"
            ),
            "success_onset_seen_prior_answer_evidence_in_path": step.get(
                "success_onset_seen_prior_answer_evidence_in_path"
            ),
            "success_onset_once_per_path": step.get("success_onset_once_per_path"),
            "success_onset_max_step_idx": step.get("success_onset_max_step_idx"),
            "success_onset_action_allowed": step.get("success_onset_action_allowed"),
            "success_onset_excluded_terminal": step.get(
                "success_onset_excluded_terminal"
            ),
            "success_onset_excluded_planning_like": step.get(
                "success_onset_excluded_planning_like"
            ),
            "success_onset_path_final_reward": step.get(
                "success_onset_path_final_reward"
            ),
            "success_onset_path_final_correct": step.get(
                "success_onset_path_final_correct"
            ),
            "agent_call_judge_state_quality_delta": step.get(
                "agent_call_judge_state_quality_delta"
            ),
            "final_advantage_before_success_onset_bonus": step.get(
                "final_advantage_before_success_onset_bonus"
            ),
            "final_advantage_after_success_onset_bonus": step.get(
                "final_advantage_after_success_onset_bonus"
            ),
            "final_advantage_delta_from_success_onset_bonus": step.get(
                "final_advantage_delta_from_success_onset_bonus"
            ),
            "final_advantage_final_after_all_process_shaping": step.get(
                "final_advantage_final_after_all_process_shaping"
            ),
        }
        payload.update(
            {
                key: value
                for key, value in step.items()
                if key.startswith(("preanswer_support_", "judge_process_"))
                or key in {
                    "advantage_before_preanswer_support",
                    "advantage_after_preanswer_support",
                }
            }
        )
        try:
            output_path = self.agent_call_judge_reward_probe_path
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with self._agent_call_judge_reward_probe_lock:
                with open(output_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.warning("Agent-call judge reward probe write failed: %s", exc)

    def _write_agent_call_judge_pathadv_probe(self, step):
        if not self.agent_call_judge_reward_probe_enabled or not isinstance(step, dict):
            return
        payload = {
            "record_type": "agent_call_judge_pathadv_probe",
            "run_id": self.agent_call_judge_reward_run_id,
            "requested_candidate_name": self.agent_call_judge_requested_candidate_name,
            "resolved_candidate_name": self.agent_call_judge_resolved_candidate_name,
            "mapping_version": self.agent_call_judge_reward_mapping_version,
            "mapping_config_hash": self.agent_call_judge_mapping_config_hash,
            "positive_scale": self.agent_call_judge_repaired_effective_config[
                "positive_scale"
            ],
            "negative_scale": self.agent_call_judge_repaired_effective_config[
                "negative_scale"
            ],
            "global_reward_weight": self.agent_call_judge_repaired_effective_config[
                "global_reward_weight"
            ],
            "positive_path_budget": self.agent_call_judge_repaired_effective_config[
                "positive_path_budget"
            ],
            "negative_path_budget": self.agent_call_judge_repaired_effective_config[
                "negative_path_budget"
            ],
            "apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            "task_id": step.get("task_id"),
            "path_id": self._get_step_canonical_path_id(step),
            "runtime_path_id": step.get("runtime_path_id"),
            "canonical_path_id": step.get("canonical_path_id"),
            "original_path_id": step.get("original_path_id"),
            "lineage_path_id": step.get("lineage_path_id"),
            "step_uid": self._get_step_uid(step),
            "step_idx": step.get("step_idx"),
            "executed_action_name": step.get("executed_action_name"),
            "agent_call_judge_verdict": step.get("agent_call_judge_verdict"),
            "agent_call_judge_new_contribution": step.get("agent_call_judge_new_contribution"),
            "agent_call_judge_evidence_grounded": step.get("agent_call_judge_evidence_grounded"),
            "agent_call_judge_issue_type": step.get("agent_call_judge_issue_type"),
            "agent_call_judge_error_risk": step.get("agent_call_judge_error_risk"),
            "agent_call_judge_confidence": step.get("agent_call_judge_confidence"),
            "agent_call_judge_reward_reason": step.get("agent_call_judge_reward_reason"),
            "agent_call_judge_raw_reward_after_budget": step.get(
                "agent_call_judge_raw_reward_after_budget"
            ),
            "agent_call_judge_reward_raw": step.get("agent_call_judge_reward_raw"),
            "agent_call_judge_reward_scaled": step.get("agent_call_judge_reward_scaled"),
            "path_process_score": step.get("path_process_score", 0.0),
            "path_process_score_components": step.get(
                "path_process_score_components",
                [],
            ),
            "path_process_score_step_contribution": step.get(
                "path_process_score_step_contribution",
                0.0,
            ),
            "path_process_score_step_components": step.get(
                "path_process_score_step_components",
                [],
            ),
            "path_process_adv_enabled": step.get("path_process_adv_enabled"),
            "path_process_adv_mode": step.get("path_process_adv_mode"),
            "path_process_adv_score_norm": step.get("path_process_adv_score_norm"),
            "path_process_adv_score_delta": step.get("path_process_adv_score_delta"),
            "path_process_adv_scaled_delta": step.get("path_process_adv_scaled_delta"),
            "path_process_adv_raw": step.get("path_process_adv_raw"),
            "path_process_adv_clipped": step.get("path_process_adv_clipped"),
            "path_process_adv_weight": step.get("path_process_adv_weight"),
            "path_process_adv_apply_negative": step.get(
                "path_process_adv_apply_negative"
            ),
            "path_process_adv_bonus": step.get("path_process_adv_bonus"),
            "path_process_adv_step_bonus": step.get("path_process_adv_step_bonus"),
            "path_process_adv_outcome_gate_enabled": step.get(
                "path_process_adv_outcome_gate_enabled"
            ),
            "path_process_adv_outcome_gate_allowed": step.get(
                "path_process_adv_outcome_gate_allowed"
            ),
            "path_process_adv_outcome_gate_block_reason": step.get(
                "path_process_adv_outcome_gate_block_reason"
            ),
            "path_process_adv_final_reward_used": step.get(
                "path_process_adv_final_reward_used"
            ),
            "path_process_adv_sibling_mean": step.get("path_process_adv_sibling_mean"),
            "path_process_adv_sibling_std": step.get("path_process_adv_sibling_std"),
            "path_process_adv_rank_in_task": step.get("path_process_adv_rank_in_task"),
            "path_process_adv_task_key": step.get("path_process_adv_task_key"),
            "path_process_adv_task_key_source": step.get(
                "path_process_adv_task_key_source"
            ),
            "path_process_adv_sibling_count": step.get(
                "path_process_adv_sibling_count"
            ),
            "path_process_adv_unknown_task_key": step.get(
                "path_process_adv_unknown_task_key"
            ),
            "unknown_task_key_count": step.get("unknown_task_key_count"),
            "path_process_adv_initial_reasoning_multiplier": step.get(
                "path_process_adv_initial_reasoning_multiplier"
            ),
            "path_process_adv_initial_summarize_multiplier": step.get(
                "path_process_adv_initial_summarize_multiplier"
            ),
            "path_process_adv_high_precision_component_count": step.get(
                "path_process_adv_high_precision_component_count"
            ),
            "path_process_adv_weak_component_count": step.get(
                "path_process_adv_weak_component_count"
            ),
            "path_process_adv_initial_component_count": step.get(
                "path_process_adv_initial_component_count"
            ),
            "path_process_adv_advantage_device": step.get(
                "path_process_adv_advantage_device"
            ),
            "path_process_adv_advantage_dtype": step.get(
                "path_process_adv_advantage_dtype"
            ),
            "path_process_adv_device_match": step.get(
                "path_process_adv_device_match"
            ),
            "trajectory_advantage": step.get("trajectory_advantage"),
            "process_advantage": step.get("process_advantage"),
            "final_advantage": step.get("final_advantage"),
            "final_advantage_before_process_adv": step.get(
                "final_advantage_before_process_adv"
            ),
            "final_advantage_after_process_adv": step.get(
                "final_advantage_after_process_adv"
            ),
            "final_advantage_before_early_stop_prior": step.get(
                "final_advantage_before_early_stop_prior"
            ),
            "final_advantage_after_early_stop_prior": step.get(
                "final_advantage_after_early_stop_prior"
            ),
            "final_advantage_delta_from_early_stop_prior": step.get(
                "final_advantage_delta_from_early_stop_prior"
            ),
            "final_advantage_before_success_onset_bonus": step.get(
                "final_advantage_before_success_onset_bonus"
            ),
            "final_advantage_after_success_onset_bonus": step.get(
                "final_advantage_after_success_onset_bonus"
            ),
            "final_advantage_delta_from_success_onset_bonus": step.get(
                "final_advantage_delta_from_success_onset_bonus"
            ),
            "final_advantage_final_after_all_process_shaping": step.get(
                "final_advantage_final_after_all_process_shaping"
            ),
            "success_onset_bonus_enabled": step.get("success_onset_bonus_enabled"),
            "success_onset_require_final_correct": step.get(
                "success_onset_require_final_correct"
            ),
            "success_onset_base_bonus": step.get("success_onset_base_bonus"),
            "success_onset_action_multiplier": step.get(
                "success_onset_action_multiplier"
            ),
            "success_onset_applied_bonus": step.get("success_onset_applied_bonus"),
            "success_onset_structural_candidate": step.get(
                "success_onset_structural_candidate"
            ),
            "success_onset_eligible": step.get("success_onset_eligible"),
            "success_onset_applied": step.get("success_onset_applied"),
            "success_onset_block_reason": step.get("success_onset_block_reason"),
            "success_onset_is_first_answer_onset": step.get(
                "success_onset_is_first_answer_onset"
            ),
            "success_onset_first_answer_onset_step_idx": step.get(
                "success_onset_first_answer_onset_step_idx"
            ),
            "success_onset_seen_prior_answer_evidence_in_path": step.get(
                "success_onset_seen_prior_answer_evidence_in_path"
            ),
            "success_onset_once_per_path": step.get("success_onset_once_per_path"),
            "success_onset_max_step_idx": step.get("success_onset_max_step_idx"),
            "success_onset_action_allowed": step.get("success_onset_action_allowed"),
            "success_onset_excluded_terminal": step.get(
                "success_onset_excluded_terminal"
            ),
            "success_onset_excluded_planning_like": step.get(
                "success_onset_excluded_planning_like"
            ),
            "success_onset_path_final_reward": step.get(
                "success_onset_path_final_reward"
            ),
            "success_onset_path_final_correct": step.get(
                "success_onset_path_final_correct"
            ),
            "early_stop_prior_enabled": step.get("early_stop_prior_enabled"),
            "early_stop_prior_candidate_name": step.get(
                "early_stop_prior_candidate_name"
            ),
            "early_stop_prior_configured_penalty": step.get(
                "early_stop_prior_configured_penalty"
            ),
            "early_stop_prior_applied_penalty": step.get(
                "early_stop_prior_applied_penalty"
            ),
            "early_stop_prior_candidate": step.get("early_stop_prior_candidate"),
            "early_stop_prior_structural_candidate": step.get(
                "early_stop_prior_structural_candidate"
            ),
            "early_stop_prior_eligible": step.get("early_stop_prior_eligible"),
            "early_stop_prior_applied": step.get("early_stop_prior_applied"),
            "early_stop_prior_penalty": step.get("early_stop_prior_penalty"),
            "early_stop_prior_apply_to_advantage": step.get(
                "early_stop_prior_apply_to_advantage"
            ),
            "early_stop_prior_apply_after_advantage_norm": step.get(
                "early_stop_prior_apply_after_advantage_norm"
            ),
            "early_stop_prior_max_step_idx": step.get("early_stop_prior_max_step_idx"),
            "early_stop_prior_max_path_len": step.get("early_stop_prior_max_path_len"),
            "early_stop_prior_only_len1_path": step.get(
                "early_stop_prior_only_len1_path"
            ),
            "early_stop_prior_require_no_answer_evidence": step.get(
                "early_stop_prior_require_no_answer_evidence"
            ),
            "early_stop_prior_require_no_process_evidence": step.get(
                "early_stop_prior_require_no_process_evidence"
            ),
            "early_stop_prior_hard_mask": step.get("early_stop_prior_hard_mask"),
            "early_stop_prior_block_reason": step.get(
                "early_stop_prior_block_reason"
            ),
            "early_stop_prior_structural_block_reason": step.get(
                "early_stop_prior_structural_block_reason"
            ),
            "early_stop_prior_eligibility_block_reason": step.get(
                "early_stop_prior_eligibility_block_reason"
            ),
            "early_stop_prior_apply_block_reason": step.get(
                "early_stop_prior_apply_block_reason"
            ),
            "path_len": step.get("path_len"),
            "is_len1_path": step.get("is_len1_path"),
            "is_short_path": step.get("is_short_path"),
            "step0_terminate": step.get("step0_terminate"),
            "step1_terminate": step.get("step1_terminate"),
            "short_terminate": step.get("short_terminate"),
            "no_answer_short_terminate": step.get("no_answer_short_terminate"),
            "has_prior_answer_evidence": step.get("has_prior_answer_evidence"),
            "has_current_answer_evidence": step.get("has_current_answer_evidence"),
            "has_final_answer_evidence": step.get("has_final_answer_evidence"),
            "has_any_answer_evidence": step.get("has_any_answer_evidence"),
            "has_any_answer_evidence_resolved": step.get(
                "has_any_answer_evidence_resolved"
            ),
            "answer_evidence_source": step.get("answer_evidence_source"),
            "missing_answer_evidence_fields": step.get(
                "missing_answer_evidence_fields"
            ),
            "answer_evidence_resolution_block_reason": step.get(
                "answer_evidence_resolution_block_reason"
            ),
            "has_process_evidence": step.get("has_process_evidence"),
        }
        payload.update(
            {
                key: value
                for key, value in step.items()
                if key.startswith("judge_process_")
                or key.startswith("success_support_")
                or key.startswith("mixed_core_residual_")
                or key.startswith("preanswer_support_")
                or key in {
                    "final_advantage_before_success_support",
                    "final_advantage_after_success_support",
                    "final_advantage_delta_from_success_support",
                    "final_advantage_after_all_process_shaping",
                    "advantage_before_residual",
                    "residual_bonus",
                    "advantage_after_residual",
                    "residual_advantage_delta",
                    "advantage_before_preanswer_support",
                    "advantage_after_preanswer_support",
                }
            }
        )
        try:
            output_path = self.agent_call_judge_reward_probe_path
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with self._agent_call_judge_reward_probe_lock:
                with open(output_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        except Exception as exc:
            logger.warning("Agent-call judge pathadv probe write failed: %s", exc)

    def _write_agent_call_judge_result(self, step, result):
        if not isinstance(step, dict):
            return
        result = result if isinstance(result, dict) else self._default_agent_call_judge_result("error")
        result = self._normalize_agent_call_judge_result_for_reward(step, result)
        step["agent_call_judge_selected"] = True
        step["agent_call_judge_model"] = result.get("model", self.agent_call_judge_model)
        step["agent_call_judge_source"] = result.get("source", "error")
        step["agent_call_judge_verdict"] = result.get("verdict", "neutral")
        step["agent_call_judge_schema_version"] = result.get(
            "judge_schema_version",
            result.get("schema_version", "unknown"),
        )
        step["agent_call_judge_model_verdict"] = result.get("model_verdict", step["agent_call_judge_verdict"])
        step["agent_call_judge_derived_verdict"] = result.get("derived_verdict", step["agent_call_judge_verdict"])
        step["agent_call_judge_necessary"] = bool(result.get("necessary", False))
        step["agent_call_judge_necessity"] = result.get(
            "necessity",
            result.get("necessary"),
        )
        step["agent_call_judge_role_aligned"] = bool(result.get("role_aligned", False))
        step["agent_call_judge_evidence_grounded"] = bool(result.get("evidence_grounded", False))
        step["agent_call_judge_new_contribution"] = result.get("new_contribution", "weak")
        step["agent_call_judge_outcome_contribution"] = result.get(
            "outcome_contribution",
            result.get("new_contribution", "weak"),
        )
        step["agent_call_judge_error_risk"] = result.get("error_risk")
        step["agent_call_judge_finalization_readiness"] = result.get(
            "finalization_readiness"
        )
        step["agent_call_judge_confidence"] = result.get("confidence")
        step["agent_call_judge_rationale"] = result.get("rationale", "")
        step["agent_call_judge_issue"] = result.get("issue", result.get("issue_type"))
        step["agent_call_judge_grounded"] = result.get(
            "grounded",
            result.get("evidence_grounded"),
        )
        step["agent_call_judge_termination_readiness"] = result.get(
            "termination_readiness",
            result.get("finalization_readiness"),
        )
        step["agent_call_judge_parse_error"] = result.get("parse_error")
        step["agent_call_judge_termination_safe"] = result.get("termination_safe")
        step["agent_call_judge_reason"] = self._truncate_agent_call_judge_text(
            result.get("reason", ""),
            80,
        )
        step["agent_call_judge_prompt_chars"] = int(result.get("prompt_chars", 0) or 0)
        step["agent_call_judge_completion_chars"] = int(result.get("completion_chars", 0) or 0)
        step["agent_call_judge_prompt_tokens_api"] = result.get("prompt_tokens_api")
        step["agent_call_judge_completion_tokens_api"] = result.get("completion_tokens_api")
        step["agent_call_judge_total_tokens_api"] = result.get("total_tokens_api")
        step["agent_call_judge_cost_api_est"] = result.get("cost_api_est")
        step["agent_call_judge_prompt_tokens_char_est"] = int(
            result.get("prompt_tokens_char_est", 0) or 0
        )
        step["agent_call_judge_completion_tokens_char_est"] = int(
            result.get("completion_tokens_char_est", 0) or 0
        )
        step["agent_call_judge_total_tokens_char_est"] = int(
            result.get("total_tokens_char_est", 0) or 0
        )
        step["agent_call_judge_cost_char_est"] = self._to_float(
            result.get("cost_char_est"),
            0.0,
        )
        step["agent_call_judge_prompt_tokens_est"] = step[
            "agent_call_judge_prompt_tokens_char_est"
        ]
        step["agent_call_judge_completion_tokens_est"] = step[
            "agent_call_judge_completion_tokens_char_est"
        ]
        step["agent_call_judge_total_tokens_est"] = step[
            "agent_call_judge_total_tokens_char_est"
        ]
        step["agent_call_judge_cost_est"] = step["agent_call_judge_cost_char_est"]
        step["agent_call_judge_latency_sec"] = self._to_float(
            result.get("latency_sec"),
            0.0,
        )
        step["agent_call_judge_api_wall_sec"] = self._to_float(
            result.get("api_wall_sec", result.get("latency_sec")),
            0.0,
        )
        step["agent_call_judge_timeout_sec"] = self._to_float(
            result.get("timeout_sec", self.agent_call_judge_timeout_sec),
            self.agent_call_judge_timeout_sec,
        )
        step["agent_call_judge_timeout_violation"] = bool(
            result.get("timeout_violation", False)
        )
        step["agent_call_judge_queue_wait_sec"] = self._to_float(
            result.get("judge_queue_wait_sec"),
            0.0,
        )
        step["agent_call_judge_worker_start_time"] = result.get("worker_start_time")
        step["agent_call_judge_complete_time"] = result.get("complete_time")
        step["agent_call_judge_enable_thinking"] = result.get("enable_thinking")
        step["agent_call_judge_reasoning_effort"] = result.get(
            "agent_call_judge_reasoning_effort",
            result.get("reasoning_effort"),
        )
        step["agent_call_judge_response_format"] = result.get("response_format")
        step["agent_call_judge_reasoning_tokens"] = result.get("reasoning_tokens")
        step["agent_call_judge_finish_reason"] = result.get("finish_reason")
        step["agent_call_judge_content_len"] = int(result.get("content_len", 0) or 0)
        step["agent_call_judge_error_type"] = result.get("error_type")
        step["agent_call_judge_warning_type"] = result.get("warning_type")
        step["agent_call_judge_issue_type"] = result.get("issue_type")
        step["agent_call_judge_request_max_tokens"] = int(
            result.get("request_max_tokens", self.agent_call_judge_max_tokens) or 0
        )
        step["agent_call_judge_retry_count"] = int(result.get("retry_count", 0) or 0)
        step["agent_call_judge_retry_max_tokens"] = int(
            result.get("retry_max_tokens", self._get_agent_call_judge_retry_max_tokens()) or 0
        )
        step["agent_call_judge_attempt_error_types"] = list(
            result.get("attempt_error_types") or []
        )
        step["agent_call_judge_primary_model"] = result.get(
            "primary_model",
            self.agent_call_judge_model,
        )
        step["agent_call_judge_fallback_model"] = result.get(
            "fallback_model",
            self.agent_call_judge_fallback_model,
        )
        step["agent_call_judge_fallback_used"] = bool(result.get("fallback_used", False))
        step["agent_call_judge_fallback_reason"] = result.get("fallback_reason")
        step["agent_call_judge_fallback_success"] = bool(
            result.get("fallback_success", False)
        )
        step["agent_call_judge_missing_reason"] = result.get(
            "agent_call_judge_missing_reason",
            result.get("error_type"),
        )
        self._apply_agent_call_judge_reward_to_step(step, result)

    def _agent_call_judge_neutral_error_result(self, error_type, reason, judge_key=None, source="error"):
        result = self._default_agent_call_judge_result(
            source,
            reason,
            error_type=error_type,
        )
        result.update(
            {
                "source": source,
                "verdict": "neutral",
                "model_verdict": "neutral",
                "derived_verdict": "neutral",
                "issue_type": "unclear",
                "reward": 0.0,
            }
        )
        if judge_key is not None:
            result["judge_key"] = judge_key
        return result

    def _validate_agent_call_judge_writeback(self, pending_item, step, result):
        if not isinstance(pending_item, dict) or not isinstance(step, dict):
            return False
        expected_key = pending_item.get("judge_key")
        result_key = result.get("judge_key") if isinstance(result, dict) else None
        step_key = step.get("agent_call_judge_key")
        if not expected_key or result_key != expected_key or step_key != expected_key:
            return False
        submit_stage = str(pending_item.get("submit_stage") or "")
        if submit_stage.startswith("action_complete"):
            return True
        step_path_id = step.get("canonical_path_id", step.get("path_id"))
        pending_canonical_path_id = pending_item.get("canonical_path_id")
        if pending_canonical_path_id is not None and str(step_path_id) != str(pending_canonical_path_id):
            return False
        pending_runtime_path_id = pending_item.get("runtime_path_id")
        step_runtime_path_id = step.get("runtime_path_id")
        if (
            pending_canonical_path_id is None
            and pending_runtime_path_id is not None
            and step_runtime_path_id is not None
            and str(step_runtime_path_id) != str(pending_runtime_path_id)
        ):
            return False
        if str(step.get("step_idx")) != str(pending_item.get("step_idx")):
            return False
        return True

    def _refresh_agent_call_judge_pending_canonical_metadata(self, pending_items):
        for item in pending_items if isinstance(pending_items, list) else []:
            if not isinstance(item, dict):
                continue
            step = item.get("step_ref")
            if not isinstance(step, dict):
                continue
            canonical_path_id = step.get("canonical_path_id")
            if canonical_path_id is not None:
                item["canonical_path_id"] = str(canonical_path_id)
            if step.get("runtime_path_id") is not None:
                item["runtime_path_id"] = str(step.get("runtime_path_id"))
            if step.get("original_path_id") is not None:
                item["original_path_id"] = str(step.get("original_path_id"))
            if step.get("lineage_path_id") is not None:
                item["lineage_path_id"] = str(step.get("lineage_path_id"))
            refs = self._get_agent_call_judge_step_refs(
                item.get("task_id"),
                item.get("judge_key"),
            )
            canonical_path_ids = sorted(
                {
                    str(ref_step.get("canonical_path_id"))
                    for ref in refs
                    for ref_step in [ref.get("step_ref") if isinstance(ref, dict) else None]
                    if isinstance(ref_step, dict) and ref_step.get("canonical_path_id") is not None
                }
            )
            if canonical_path_ids:
                item["canonical_path_ids"] = canonical_path_ids

    def _write_and_probe_agent_call_judge_records(self, task_hash, task, records, async_mode):
        stats = {
            "duplicate_writeback": 0,
            "writeback_mismatch": 0,
        }
        written_keys = set()
        for record in records:
            pending_item = record.get("pending_item") if isinstance(record, dict) else {}
            pending_item = pending_item if isinstance(pending_item, dict) else {}
            step = record.get("step") if isinstance(record, dict) else None
            trajectory = record.get("trajectory") if isinstance(record, dict) else None
            result = record.get("result") if isinstance(record, dict) else None
            result = result if isinstance(result, dict) else self._default_agent_call_judge_result("error")
            judge_key = (
                pending_item.get("judge_key")
                or result.get("judge_key")
                or (step.get("agent_call_judge_key") if isinstance(step, dict) else None)
            )
            if not judge_key and isinstance(step, dict):
                judge_key = self._make_agent_call_judge_key_for_step(
                    step.get("task_id", task_hash),
                    step,
                )
            if judge_key is not None and "judge_key" not in result:
                result["judge_key"] = judge_key
            if isinstance(step, dict) and judge_key is not None and "agent_call_judge_key" not in step:
                step["agent_call_judge_key"] = judge_key

            step_refs = []
            if self._is_agent_call_judge_action_complete_mode() and judge_key is not None:
                step_refs = self._get_agent_call_judge_step_refs(task_hash, judge_key)
                if isinstance(step, dict) and not any(
                    ref.get("step_ref") is step for ref in step_refs if isinstance(ref, dict)
                ):
                    step_refs.append({"step_ref": step, "trajectory_ref": trajectory, "step_id": id(step)})
            if not step_refs:
                step_refs = [{"step_ref": step, "trajectory_ref": trajectory, "step_id": id(step)}]

            writeback_status = "ok"
            result_to_write = result
            if judge_key in written_keys:
                writeback_status = "duplicate"
                stats["duplicate_writeback"] += 1
                result_to_write = self._agent_call_judge_neutral_error_result(
                    "duplicate_writeback",
                    "Duplicate judge writeback.",
                    judge_key=judge_key,
                )
            elif not self._validate_agent_call_judge_writeback(pending_item, step, result):
                writeback_status = "mismatch"
                stats["writeback_mismatch"] += 1
                result_to_write = self._agent_call_judge_neutral_error_result(
                    "writeback_mismatch",
                    "Judge writeback key mismatch.",
                    judge_key=judge_key,
                )

            diagnostic_result = result if isinstance(result, dict) else result_to_write
            diagnostics = self._agent_call_judge_reward_probe_diagnostics(
                step,
                record=record,
                pending_item=pending_item,
                result=diagnostic_result,
            )
            writeback_ref_count = 0
            copied_ref_count = 0
            for ref in step_refs:
                ref_step = ref.get("step_ref") if isinstance(ref, dict) else None
                if not isinstance(ref_step, dict):
                    continue
                if judge_key is not None:
                    ref_step["agent_call_judge_key"] = judge_key
                if writeback_status == "ok" and not self._validate_agent_call_judge_writeback(
                    pending_item,
                    ref_step,
                    result,
                ):
                    ref_step["agent_call_judge_key"] = judge_key
                ref_trajectory = (
                    ref.get("trajectory_ref") if isinstance(ref, dict) else trajectory
                )
                self._annotate_agent_call_judge_path_end_state(
                    ref_step,
                    ref_trajectory,
                )
                self._write_agent_call_judge_result(ref_step, result_to_write)
                ref_step["agent_call_judge_future_total_sec"] = diagnostics[
                    "judge_future_total_sec"
                ]
                ref_step["agent_call_judge_collect_wait_sec"] = diagnostics[
                    "judge_collect_wait_sec"
                ]
                ref_step["agent_call_judge_timeout"] = diagnostics["judge_timeout"]
                ref_step["agent_call_judge_provider_wrong_content"] = diagnostics[
                    "judge_provider_wrong_content"
                ]
                self._write_agent_call_judge_reward_probe(
                    ref_step,
                    ref_trajectory,
                    record=record,
                    pending_item=pending_item,
                    result=diagnostic_result,
                )
                ref_step["agent_call_judge_submitted"] = True
                writeback_ref_count += 1
                if ref_step is not step:
                    copied_ref_count += 1
            if writeback_ref_count > 1:
                stats["result_propagated_refs"] = (
                    stats.get("result_propagated_refs", 0) + writeback_ref_count
                )
            record["writeback_status"] = writeback_status
            record["writeback_ref_count"] = writeback_ref_count
            record["copied_ref_count"] = copied_ref_count
            record["result"] = result_to_write
            if judge_key is not None:
                written_keys.add(judge_key)

            submit_time = pending_item.get("submit_time")
            complete_time = result.get("complete_time", record.get("complete_time"))
            submit_to_complete_sec = None
            if submit_time is not None and complete_time is not None:
                submit_to_complete_sec = max(
                    self._to_float(complete_time) - self._to_float(submit_time),
                    0.0,
                )
            judge_queue_wait_sec = self._to_float(
                result.get("judge_queue_wait_sec"),
                0.0,
            )
            eval_trajectory = pending_item.get("eval_trajectory_snapshot")
            if not isinstance(eval_trajectory, list):
                eval_trajectory = trajectory
            eval_step = pending_item.get("eval_step_snapshot")
            if not isinstance(eval_step, dict):
                eval_step = step
            self._record_agent_call_judge_eval_sample(
                task_hash,
                task,
                eval_trajectory,
                eval_step,
                result=result_to_write,
                judge_future_total_sec=submit_to_complete_sec,
            )
            path_length = len(trajectory) if isinstance(trajectory, list) else 0
            is_final_step = bool(path_length and isinstance(step, dict) and step is trajectory[-1])
            runtime_path_id = (
                step.get("runtime_path_id")
                if isinstance(step, dict)
                else pending_item.get("runtime_path_id")
            )
            canonical_path_id = (
                self._get_step_canonical_path_id(step, pending_item.get("canonical_path_id"))
                if isinstance(step, dict)
                else pending_item.get("canonical_path_id")
            )
            original_path_id = (
                self._get_step_original_path_id(step)
                if isinstance(step, dict)
                else pending_item.get("original_path_id")
            )
            lineage_path_id = (
                self._get_step_lineage_path_id(step)
                if isinstance(step, dict)
                else pending_item.get("lineage_path_id")
            )
            submit_stage = pending_item.get("submit_stage") or "unknown"
            self._print_probe(
                "agent_call_judge_result",
                selection_mode=self.agent_call_judge_selection_mode,
                task_id=step.get("task_id", task_hash) if isinstance(step, dict) else task_hash,
                path_id=canonical_path_id or pending_item.get("path_id"),
                runtime_path_id=runtime_path_id,
                canonical_path_id=canonical_path_id,
                original_path_id=original_path_id,
                lineage_path_id=lineage_path_id,
                step_idx=step.get("step_idx") if isinstance(step, dict) else pending_item.get("step_idx"),
                step_uid=self._get_step_uid(step) if isinstance(step, dict) else pending_item.get("step_uid"),
                judge_key=judge_key,
                async_mode=async_mode,
                agent_call_judge_async_mode=async_mode,
                async_mode_raw=self.agent_call_judge_async_mode_raw,
                async_mode_resolved=async_mode,
                agent_call_judge_async_mode_raw=self.agent_call_judge_async_mode_raw,
                agent_call_judge_async_mode_resolved=async_mode,
                submit_stage=submit_stage,
                agent_call_judge_submit_stage=submit_stage,
                submit_to_complete_sec=submit_to_complete_sec,
                judge_queue_wait_sec=judge_queue_wait_sec,
                judge_future_total_sec=submit_to_complete_sec,
                copied_ref_count=copied_ref_count,
                writeback_ref_count=writeback_ref_count,
                writeback_status=writeback_status,
                action=step.get("action") if isinstance(step, dict) else pending_item.get("action"),
                executed_agent_role=step.get("executed_agent_role") if isinstance(step, dict) else pending_item.get("executed_agent_role"),
                executed_action_name=step.get("executed_action_name") if isinstance(step, dict) else pending_item.get("executed_action_name"),
                path_length=path_length,
                is_final_step=is_final_step,
                raw_reward=step.get("raw_reward") if isinstance(step, dict) else None,
                delta=step.get("delta", step.get("improvement", step.get("progress"))) if isinstance(step, dict) else None,
                state_quality=step.get("state_quality") if isinstance(step, dict) else None,
                has_process_card=bool(step.get("has_process_card", self._has_valid_agent_call_judge_process_card(step))) if isinstance(step, dict) else False,
                process_card_parse_ok=bool(step.get("process_card_parse_ok", False)) if isinstance(step, dict) else False,
                judge_model=step.get("agent_call_judge_model") if isinstance(step, dict) else None,
                primary_model=step.get("agent_call_judge_primary_model") if isinstance(step, dict) else None,
                fallback_model=step.get("agent_call_judge_fallback_model") if isinstance(step, dict) else None,
                fallback_used=step.get("agent_call_judge_fallback_used") if isinstance(step, dict) else False,
                fallback_reason=step.get("agent_call_judge_fallback_reason") if isinstance(step, dict) else None,
                fallback_success=step.get("agent_call_judge_fallback_success") if isinstance(step, dict) else False,
                judge_source=step.get("agent_call_judge_source") if isinstance(step, dict) else None,
                verdict=step.get("agent_call_judge_verdict") if isinstance(step, dict) else None,
                issue_type=step.get("agent_call_judge_issue_type") if isinstance(step, dict) else None,
                necessary=step.get("agent_call_judge_necessary") if isinstance(step, dict) else None,
                role_aligned=step.get("agent_call_judge_role_aligned") if isinstance(step, dict) else None,
                evidence_grounded=step.get("agent_call_judge_evidence_grounded") if isinstance(step, dict) else None,
                new_contribution=step.get("agent_call_judge_new_contribution") if isinstance(step, dict) else None,
                termination_safe=step.get("agent_call_judge_termination_safe") if isinstance(step, dict) else None,
                reason=step.get("agent_call_judge_reason") if isinstance(step, dict) else None,
                prompt_chars=step.get("agent_call_judge_prompt_chars") if isinstance(step, dict) else None,
                completion_chars=step.get("agent_call_judge_completion_chars") if isinstance(step, dict) else None,
                prompt_tokens_api=step.get("agent_call_judge_prompt_tokens_api") if isinstance(step, dict) else None,
                completion_tokens_api=step.get("agent_call_judge_completion_tokens_api") if isinstance(step, dict) else None,
                total_tokens_api=step.get("agent_call_judge_total_tokens_api") if isinstance(step, dict) else None,
                judge_cost_api_est=step.get("agent_call_judge_cost_api_est") if isinstance(step, dict) else None,
                prompt_tokens_char_est=step.get("agent_call_judge_prompt_tokens_char_est") if isinstance(step, dict) else None,
                completion_tokens_char_est=step.get("agent_call_judge_completion_tokens_char_est") if isinstance(step, dict) else None,
                total_tokens_char_est=step.get("agent_call_judge_total_tokens_char_est") if isinstance(step, dict) else None,
                judge_cost_char_est=step.get("agent_call_judge_cost_char_est") if isinstance(step, dict) else None,
                latency_sec=step.get("agent_call_judge_latency_sec") if isinstance(step, dict) else None,
                agent_call_judge_timeout_sec=step.get("agent_call_judge_timeout_sec") if isinstance(step, dict) else self.agent_call_judge_timeout_sec,
                agent_call_judge_api_wall_sec=step.get("agent_call_judge_api_wall_sec") if isinstance(step, dict) else None,
                agent_call_judge_timeout_violation=step.get("agent_call_judge_timeout_violation") if isinstance(step, dict) else False,
                enable_thinking=step.get("agent_call_judge_enable_thinking") if isinstance(step, dict) else None,
                reasoning_effort=step.get("agent_call_judge_reasoning_effort") if isinstance(step, dict) else None,
                response_format=step.get("agent_call_judge_response_format") if isinstance(step, dict) else None,
                reasoning_tokens=step.get("agent_call_judge_reasoning_tokens") if isinstance(step, dict) else None,
                finish_reason=step.get("agent_call_judge_finish_reason") if isinstance(step, dict) else None,
                content_len=step.get("agent_call_judge_content_len") if isinstance(step, dict) else None,
                error_type=step.get("agent_call_judge_error_type") if isinstance(step, dict) else None,
                warning_type=step.get("agent_call_judge_warning_type") if isinstance(step, dict) else None,
                judge_reward=step.get("agent_call_judge_reward") if isinstance(step, dict) else None,
                final_01_reward=step.get("final_01_reward") if isinstance(step, dict) else None,
                existing_process_reward=step.get("existing_process_reward") if isinstance(step, dict) else None,
                existing_step_reward_before_judge=step.get("existing_step_reward_before_judge") if isinstance(step, dict) else None,
                agent_call_judge_reward_raw=step.get("agent_call_judge_reward_raw") if isinstance(step, dict) else None,
                agent_call_judge_reward_clipped=step.get("agent_call_judge_reward_clipped") if isinstance(step, dict) else None,
                agent_call_judge_reward_scaled=step.get("agent_call_judge_reward_scaled") if isinstance(step, dict) else None,
                agent_call_judge_reward_weight=step.get("agent_call_judge_reward_weight") if isinstance(step, dict) else None,
                agent_call_judge_reward_reason=step.get("agent_call_judge_reward_reason") if isinstance(step, dict) else None,
                agent_call_judge_excluded_from_reward=step.get("agent_call_judge_excluded_from_reward") if isinstance(step, dict) else None,
                total_step_reward_before_judge=step.get("total_step_reward_before_judge") if isinstance(step, dict) else None,
                total_step_reward_after_judge=step.get("total_step_reward_after_judge") if isinstance(step, dict) else None,
                total_step_reward_after_judge_candidate=step.get("total_step_reward_after_judge_candidate") if isinstance(step, dict) else None,
                total_step_reward_after_judge_actual=step.get("total_step_reward_after_judge_actual") if isinstance(step, dict) else None,
                agent_call_judge_reward_apply_to_ppo=step.get("agent_call_judge_reward_apply_to_ppo") if isinstance(step, dict) else None,
                agent_call_judge_request_max_tokens=step.get("agent_call_judge_request_max_tokens") if isinstance(step, dict) else None,
                agent_call_judge_retry_count=step.get("agent_call_judge_retry_count") if isinstance(step, dict) else None,
                agent_call_judge_attempt_error_types=step.get("agent_call_judge_attempt_error_types") if isinstance(step, dict) else None,
                agent_call_judge_primary_model=step.get("agent_call_judge_primary_model") if isinstance(step, dict) else None,
                agent_call_judge_fallback_model=step.get("agent_call_judge_fallback_model") if isinstance(step, dict) else None,
                agent_call_judge_fallback_used=step.get("agent_call_judge_fallback_used") if isinstance(step, dict) else False,
                agent_call_judge_fallback_reason=step.get("agent_call_judge_fallback_reason") if isinstance(step, dict) else None,
                agent_call_judge_fallback_success=step.get("agent_call_judge_fallback_success") if isinstance(step, dict) else False,
                agent_call_judge_retry_max_tokens=step.get("agent_call_judge_retry_max_tokens") if isinstance(step, dict) else None,
                agent_call_judge_error_type=step.get("agent_call_judge_error_type") if isinstance(step, dict) else None,
                agent_call_judge_warning_type=step.get("agent_call_judge_warning_type") if isinstance(step, dict) else None,
                agent_call_judge_finish_reason=step.get("agent_call_judge_finish_reason") if isinstance(step, dict) else None,
                agent_call_judge_content_len=step.get("agent_call_judge_content_len") if isinstance(step, dict) else None,
                agent_call_judge_reasoning_tokens=step.get("agent_call_judge_reasoning_tokens") if isinstance(step, dict) else None,
                agent_call_judge_prompt_tokens_api=step.get("agent_call_judge_prompt_tokens_api") if isinstance(step, dict) else None,
                agent_call_judge_completion_tokens_api=step.get("agent_call_judge_completion_tokens_api") if isinstance(step, dict) else None,
                agent_call_judge_total_tokens_api=step.get("agent_call_judge_total_tokens_api") if isinstance(step, dict) else None,
                agent_call_judge_latency_sec=step.get("agent_call_judge_latency_sec") if isinstance(step, dict) else None,
                agent_call_judge_reasoning_effort=step.get("agent_call_judge_reasoning_effort") if isinstance(step, dict) else None,
                agent_call_judge_source=step.get("agent_call_judge_source") if isinstance(step, dict) else None,
                agent_call_judge_verdict=step.get("agent_call_judge_verdict") if isinstance(step, dict) else None,
                agent_call_judge_issue_type=step.get("agent_call_judge_issue_type") if isinstance(step, dict) else None,
                agent_call_judge_necessary=step.get("agent_call_judge_necessary") if isinstance(step, dict) else None,
                agent_call_judge_role_aligned=step.get("agent_call_judge_role_aligned") if isinstance(step, dict) else None,
                agent_call_judge_evidence_grounded=step.get("agent_call_judge_evidence_grounded") if isinstance(step, dict) else None,
                agent_call_judge_new_contribution=step.get("agent_call_judge_new_contribution") if isinstance(step, dict) else None,
                agent_call_judge_termination_safe=step.get("agent_call_judge_termination_safe") if isinstance(step, dict) else None,
                agent_call_judge_reward=step.get("agent_call_judge_reward") if isinstance(step, dict) else None,
            )
        return stats

    def _summarize_agent_call_judge_reward(self, trajectories):
        records = []
        for trajectory in trajectories or []:
            if not isinstance(trajectory, list):
                continue
            for step in trajectory:
                if not isinstance(step, dict) or "agent_call_judge_reward_scaled" not in step:
                    continue
                records.append(step)
        raw_values = [
            self._to_float(step.get("agent_call_judge_reward_raw"), 0.0)
            for step in records
        ]
        scaled_values = [
            self._to_float(step.get("agent_call_judge_reward_scaled"), 0.0)
            for step in records
        ]
        used_records = [
            step
            for step in records
            if not bool(step.get("agent_call_judge_excluded_from_reward", False))
        ]

        def mean(values):
            return sum(values) / len(values) if values else 0.0

        def mean_or_none(values):
            return sum(values) / len(values) if values else None

        def percentile_or_none(values, q):
            values = sorted(values)
            if not values:
                return None
            if len(values) == 1:
                return values[0]
            pos = (len(values) - 1) * q
            lower = int(math.floor(pos))
            upper = int(math.ceil(pos))
            if lower == upper:
                return values[lower]
            weight = pos - lower
            return values[lower] * (1.0 - weight) + values[upper] * weight

        def numeric_values(field):
            values = []
            for step in records:
                value = self._to_nullable_float(step.get(field))
                if value is not None:
                    values.append(value)
            return values

        def count_by(field):
            counts = {}
            for step in records:
                key = str(step.get(field, "unknown"))
                counts[key] = counts.get(key, 0) + 1
            return counts

        def correctness_for_step(step):
            metrics = step.get("metrics") if isinstance(step.get("metrics"), dict) else {}
            value = self._first_non_null_value(
                [step, metrics],
                ("path_correct", "final_answer_correct", "task_correct", "correct"),
            )
            return self._to_nullable_bool(value)

        correctness_groups = {"correct": [], "incorrect": [], "unknown": []}
        for step in records:
            correctness = correctness_for_step(step)
            label = (
                "correct"
                if correctness is True
                else "incorrect"
                if correctness is False
                else "unknown"
            )
            correctness_groups[label].append(step)

        def summarize_correctness_group(group):
            values = [
                self._to_float(step.get("agent_call_judge_reward_scaled"), 0.0)
                for step in group
            ]
            return {
                "count": len(group),
                "reward_scaled_sum": sum(values),
                "reward_scaled_mean": mean(values),
            }

        task_ids = {
            str(step.get("task_id"))
            for step in records
            if step.get("task_id") is not None
        }
        path_ids = {
            (str(step.get("task_id")), str(self._get_step_canonical_path_id(step)))
            for step in records
            if self._get_step_canonical_path_id(step) is not None
        }
        known_correctness = []
        for step in records:
            correctness = correctness_for_step(step)
            if correctness is not None:
                known_correctness.append(correctness)
        action_distribution = count_by("executed_action_name")

        fallback_used_count = sum(
            1 for step in records if bool(step.get("agent_call_judge_fallback_used", False))
        )
        fallback_success_count = sum(
            1 for step in records if bool(step.get("agent_call_judge_fallback_success", False))
        )
        fallback_failure_count = max(fallback_used_count - fallback_success_count, 0)
        judge_timeout_count = sum(
            1 for step in records if bool(step.get("agent_call_judge_timeout", False))
        )
        provider_wrong_content_count = sum(
            1
            for step in records
            if bool(step.get("agent_call_judge_provider_wrong_content", False))
        )
        judge_future_total_secs = numeric_values("agent_call_judge_future_total_sec")
        judge_queue_wait_secs = numeric_values("agent_call_judge_queue_wait_sec")

        summary = {
            "count": len(records),
            "probe_count": len(records),
            "apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            "mapping_version": self.agent_call_judge_reward_mapping_version,
            "weight": self.agent_call_judge_reward_weight,
            "task_count": len(task_ids),
            "path_count": len(path_ids),
            "correct_count": sum(value is True for value in known_correctness),
            "accuracy": (
                sum(value is True for value in known_correctness)
                / len(known_correctness)
                if known_correctness
                else None
            ),
            "avg_steps_per_task": len(records) / len(task_ids) if task_ids else None,
            "avg_steps_per_path": len(records) / len(path_ids) if path_ids else None,
            "max_turn_hit_count": None,
            "max_turn_hit_rate": None,
            "terminate_count": action_distribution.get("terminate", 0),
            "conclude_count": action_distribution.get("conclude", 0),
            "forced_terminate_count": action_distribution.get("forced_terminate", 0),
            "action_distribution": action_distribution,
            "judge_verdict_distribution": count_by("agent_call_judge_verdict"),
            "judge_issue_type_distribution": count_by("agent_call_judge_issue_type"),
            "judge_new_contribution_distribution": count_by(
                "agent_call_judge_new_contribution"
            ),
            "by_correctness": {
                label: summarize_correctness_group(group)
                for label, group in correctness_groups.items()
            },
            "used_count": len(used_records),
            "excluded_count": len(records) - len(used_records),
            "raw_sum": sum(raw_values),
            "scaled_sum": sum(scaled_values),
            "reward_scaled_sum": sum(scaled_values),
            "raw_mean": mean(raw_values),
            "scaled_mean": mean(scaled_values),
            "reward_scaled_mean": mean(scaled_values),
            "min": min(raw_values) if raw_values else 0.0,
            "max": max(raw_values) if raw_values else 0.0,
            "penalty_count": sum(1 for value in raw_values if value < 0.0),
            "negative_count": sum(1 for value in scaled_values if value < 0.0),
            "positive_count": sum(1 for value in raw_values if value > 0.0),
            "zero_count": sum(1 for value in raw_values if value == 0.0),
            "by_issue_type": count_by("agent_call_judge_issue_type"),
            "by_verdict": count_by("agent_call_judge_verdict"),
            "by_action": count_by("executed_action_name"),
            "fallback_used_count": fallback_used_count,
            "fallback_rate": fallback_used_count / len(records) if records else 0.0,
            "fallback_success_count": fallback_success_count,
            "fallback_failure_count": fallback_failure_count,
            "judge_timeout_count": judge_timeout_count,
            "provider_wrong_content_count": provider_wrong_content_count,
            "judge_future_total_sec_mean": mean_or_none(judge_future_total_secs),
            "judge_future_total_sec_p90": percentile_or_none(
                judge_future_total_secs,
                0.90,
            ),
            "judge_future_total_sec_p95": percentile_or_none(
                judge_future_total_secs,
                0.95,
            ),
            "judge_future_total_sec_max": max(judge_future_total_secs)
            if judge_future_total_secs
            else None,
            "judge_queue_wait_sec_mean": mean_or_none(judge_queue_wait_secs),
            "judge_queue_wait_sec_max": max(judge_queue_wait_secs)
            if judge_queue_wait_secs
            else None,
            "final_01_reward_sum": sum(
                self._to_float(step.get("final_01_reward"), 0.0) for step in records
            ),
            "existing_process_reward_sum": sum(
                self._to_float(step.get("existing_process_reward"), 0.0)
                for step in records
            ),
            "existing_step_reward_before_judge_sum": sum(
                self._to_float(step.get("existing_step_reward_before_judge"), 0.0)
                for step in records
            ),
            "total_reward_before_judge_sum": sum(
                self._to_float(step.get("total_step_reward_before_judge"), 0.0)
                for step in records
            ),
            "total_reward_after_judge_candidate_sum": sum(
                self._to_float(
                    step.get(
                        "total_step_reward_after_judge_candidate",
                        step.get("total_step_reward_after_judge"),
                    ),
                    0.0,
                )
                for step in records
            ),
            "total_reward_after_judge_actual_sum": sum(
                self._to_float(
                    step.get(
                        "total_step_reward_after_judge_actual",
                        step.get("total_step_reward_after_judge"),
                    ),
                    0.0,
                )
                for step in records
            ),
            "total_reward_after_judge_sum": sum(
                self._to_float(step.get("total_step_reward_after_judge"), 0.0)
                for step in records
            ),
            "apply_to_ppo": self.agent_call_judge_reward_apply_to_ppo,
            "weight": self.agent_call_judge_reward_weight,
            "run_id": self.agent_call_judge_reward_run_id,
        }
        summary["candidate_after_sum"] = summary[
            "total_reward_after_judge_candidate_sum"
        ]
        summary["actual_after_sum"] = summary["total_reward_after_judge_actual_sum"]
        return summary

    def _emit_agent_call_judge_summary(
        self,
        task_hash,
        task,
        trajectories,
        records,
        process_card_summary,
        *,
        selected_count,
        judge_wall_time_sec,
        async_mode,
        summary_extra=None,
    ):
        records = records if isinstance(records, list) else []
        summary_extra = summary_extra or {}
        judge_prompt_tokens_char = sum(
            int(record["step"].get("agent_call_judge_prompt_tokens_char_est", 0) or 0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_completion_tokens_char = sum(
            int(record["step"].get("agent_call_judge_completion_tokens_char_est", 0) or 0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_cost_char = sum(
            self._to_float(record["step"].get("agent_call_judge_cost_char_est"), 0.0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_prompt_tokens_api = sum(
            int(record["step"].get("agent_call_judge_prompt_tokens_api", 0) or 0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_completion_tokens_api = sum(
            int(record["step"].get("agent_call_judge_completion_tokens_api", 0) or 0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_cost_api = sum(
            self._to_float(record["step"].get("agent_call_judge_cost_api_est"), 0.0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_latencies = [
            self._to_float(record["step"].get("agent_call_judge_latency_sec"), 0.0)
            for record in records
            if isinstance(record.get("step"), dict)
        ]
        judge_latency_sum = sum(judge_latencies)
        judge_api_walls = [
            self._to_float(record["step"].get("agent_call_judge_api_wall_sec"), 0.0)
            for record in records
            if isinstance(record.get("step"), dict)
        ]
        num_judge_timeout_violation = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and bool(record["step"].get("agent_call_judge_timeout_violation", False))
        )
        judge_queue_waits = [
            self._to_float(record["step"].get("agent_call_judge_queue_wait_sec"), 0.0)
            for record in records
            if isinstance(record.get("step"), dict)
        ]
        judge_future_totals = []
        for record in records:
            pending_item = record.get("pending_item") if isinstance(record, dict) else {}
            result = record.get("result") if isinstance(record, dict) else {}
            if not isinstance(pending_item, dict) or not isinstance(result, dict):
                continue
            submit_time = pending_item.get("submit_time")
            complete_time = result.get("complete_time", record.get("complete_time"))
            if submit_time is None or complete_time is None:
                continue
            judge_future_totals.append(
                max(
                    self._to_float(complete_time) - self._to_float(submit_time),
                    0.0,
                )
            )
        path_finalize_submit_wall_sum, path_finalize_submit_wall_avg, path_finalize_submit_wall_max = (
            self._summarize_timing_values(
                summary_extra.get("path_finalize_submit_wall_secs", [])
            )
        )
        canonicalize_wall_sum, canonicalize_wall_avg, canonicalize_wall_max = (
            self._summarize_timing_values(summary_extra.get("canonicalize_wall_secs", []))
        )
        runtime_path_retag_wall_sum, runtime_path_retag_wall_avg, runtime_path_retag_wall_max = (
            self._summarize_timing_values(
                summary_extra.get("runtime_path_retag_wall_secs", [])
            )
        )
        action_complete_submit_wall_sum, action_complete_submit_wall_avg, action_complete_submit_wall_max = (
            self._summarize_timing_values(
                summary_extra.get("action_complete_submit_wall_secs", [])
            )
        )
        submit_stage_distribution = {}
        for record in records:
            pending_item = record.get("pending_item") if isinstance(record, dict) else {}
            if not isinstance(pending_item, dict):
                continue
            stage = str(pending_item.get("submit_stage") or "unknown")
            submit_stage_distribution[stage] = submit_stage_distribution.get(stage, 0) + 1
        num_judge_success = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and record["step"].get("agent_call_judge_source") == "llm"
        )
        num_judge_error = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and record["step"].get("agent_call_judge_source") not in (
                "llm",
                "pending_timeout",
            )
        )
        num_judge_pending_timeout = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and record["step"].get("agent_call_judge_source") == "pending_timeout"
        )
        num_judge_final_timeout = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and record["step"].get("agent_call_judge_source") == "timeout"
        )
        num_judge_retry = sum(
            int(record["step"].get("agent_call_judge_retry_count", 0) or 0)
            for record in records
            if isinstance(record.get("step"), dict)
        )
        judge_attempt_error_types = [
            error_type
            for record in records
            if isinstance(record.get("step"), dict)
            for error_type in (record["step"].get("agent_call_judge_attempt_error_types") or [])
        ]
        if not judge_attempt_error_types:
            judge_attempt_error_types = [
                record["step"].get("agent_call_judge_error_type")
                for record in records
                if isinstance(record.get("step"), dict)
                and record["step"].get("agent_call_judge_error_type")
            ]
        num_judge_length_truncated = sum(
            1 for error_type in judge_attempt_error_types if error_type == "length_truncated"
        )
        num_judge_empty_content = sum(
            1 for error_type in judge_attempt_error_types if error_type == "empty_content"
        )
        num_judge_json_parse_error = sum(
            1 for error_type in judge_attempt_error_types if error_type == "json_parse_error"
        )
        num_judge_abort = sum(
            1 for error_type in judge_attempt_error_types if error_type == "abort"
        )
        num_judge_api_error = sum(
            1 for error_type in judge_attempt_error_types if error_type == "api_error"
        )
        num_judge_reasoning_leak = sum(
            1 for error_type in judge_attempt_error_types if error_type == "reasoning_leak"
        )
        num_judge_token_abnormal = sum(
            1 for error_type in judge_attempt_error_types if error_type == "token_abnormal"
        )
        num_judge_provider_wrong_content = sum(
            1 for error_type in judge_attempt_error_types if error_type == "provider_wrong_content"
        )
        num_judge_fallback_attempt = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and bool(record["step"].get("agent_call_judge_fallback_used", False))
        )
        num_judge_fallback_success = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and bool(record["step"].get("agent_call_judge_fallback_success", False))
        )
        num_judge_fallback_failure = max(
            num_judge_fallback_attempt - num_judge_fallback_success,
            0,
        )
        num_judge_timeout = sum(
            1
            for error_type in judge_attempt_error_types
            if error_type in ("timeout", "api_timeout", "request_timeout", "timeout_deadline_exceeded")
        )
        if not judge_attempt_error_types:
            num_judge_timeout = num_judge_final_timeout
        num_judge_timeout_after_retry = sum(
            1
            for record in records
            if isinstance(record.get("step"), dict)
            and record["step"].get("agent_call_judge_source") == "timeout"
            and int(record["step"].get("agent_call_judge_retry_count", 0) or 0) > 0
        )
        num_steps_total = sum(
            len(trajectory) for trajectory in trajectories if isinstance(trajectory, list)
        )
        agent_call_judge_reward_summary = self._summarize_agent_call_judge_reward(
            trajectories
        )
        active_judge_count = int(selected_count or len(records) or 0)
        submit_stage = self._resolve_agent_call_judge_submit_stage(
            records,
            summary_extra,
            async_mode,
        )
        task_text_for_cost = self._get_task_text_for_agent_call_judge(task, limit=4000)
        main_task_summary = self._summarize_main_task_usage(trajectories)
        judge_total_tokens_char = judge_prompt_tokens_char + judge_completion_tokens_char
        process_card_total_tokens = process_card_summary["process_card_total_tokens_est"]
        process_card_cost = process_card_summary["process_card_cost_est"]
        extra_tokens_est = judge_total_tokens_char + process_card_total_tokens
        extra_cost_est = judge_cost_char + process_card_cost
        main_tokens = main_task_summary["main_task_total_tokens"]
        main_cost = main_task_summary["main_task_total_cost"]
        eval_record_counters = self._agent_call_judge_eval_record_counter_snapshot()
        self._print_probe(
            "agent_call_judge_cost_summary",
            run_id=self.agent_call_judge_reward_run_id,
            task_id=task_hash,
            selection_mode=self.agent_call_judge_selection_mode,
            agent_call_judge_async_mode=async_mode,
            agent_call_judge_async_mode_raw=self.agent_call_judge_async_mode_raw,
            agent_call_judge_async_mode_resolved=async_mode,
            agent_call_judge_submit_stage=submit_stage,
            submit_stage=submit_stage,
            submit_stage_distribution=submit_stage_distribution,
            num_trajectories=len([item for item in trajectories if isinstance(item, list)]),
            num_steps_total=num_steps_total,
            num_steps_judged=len(records),
            agent_call_judge_reward_summary=agent_call_judge_reward_summary,
            num_judge_eligible=summary_extra.get("num_judge_eligible", selected_count),
            num_judge_submitted=summary_extra.get("num_judge_submitted", len(records)),
            num_judge_completed=summary_extra.get("num_judge_completed", num_judge_success),
            num_judge_pending_timeout=num_judge_pending_timeout,
            num_judge_skipped=summary_extra.get("num_judge_skipped", 0),
            num_judge_duplicate_submit=summary_extra.get("num_judge_duplicate_submit", 0),
            num_judge_duplicate_writeback=summary_extra.get("num_judge_duplicate_writeback", 0),
            num_judge_writeback_mismatch=summary_extra.get("num_judge_writeback_mismatch", 0),
            num_action_complete_submitted=summary_extra.get("num_action_complete_submitted", 0),
            num_action_complete_fallback_submit=summary_extra.get("num_action_complete_fallback_submit", 0),
            num_judge_step_ref_registered=summary_extra.get("num_judge_step_ref_registered", 0),
            num_judge_result_propagated_refs=summary_extra.get("num_judge_result_propagated_refs", 0),
            num_judge_late_result_dropped=summary_extra.get("num_judge_late_result_dropped", 0),
            agent_call_judge_eval_record_enabled=self.agent_call_judge_eval_record_enabled,
            agent_call_judge_eval_record_path=self.agent_call_judge_eval_record_path,
            num_agent_call_judge_eval_record_written=summary_extra.get(
                "num_agent_call_judge_eval_record_written",
                eval_record_counters["written"],
            ),
            num_agent_call_judge_eval_record_skipped=summary_extra.get(
                "num_agent_call_judge_eval_record_skipped",
                eval_record_counters["skipped"],
            ),
            num_agent_call_judge_eval_record_duplicate_skipped=summary_extra.get(
                "num_agent_call_judge_eval_record_duplicate_skipped",
                eval_record_counters["duplicate_skipped"],
            ),
            num_agent_call_judge_eval_record_write_error=summary_extra.get(
                "num_agent_call_judge_eval_record_write_error",
                eval_record_counters["write_error"],
            ),
            task_chars_est=len(task_text_for_cost),
            task_tokens_est=self._estimate_tokens_from_text(task_text_for_cost),
            num_judge_success=num_judge_success,
            num_judge_error=num_judge_error,
            num_judge_timeout=num_judge_timeout,
            num_judge_timeout_violation=num_judge_timeout_violation,
            num_judge_timeout_after_retry=num_judge_timeout_after_retry,
            num_judge_retry=num_judge_retry,
            num_judge_length_truncated=num_judge_length_truncated,
            num_judge_empty_content=num_judge_empty_content,
            num_judge_json_parse_error=num_judge_json_parse_error,
            num_judge_abort=num_judge_abort,
            num_judge_api_error=num_judge_api_error,
            num_judge_reasoning_leak=num_judge_reasoning_leak,
            num_judge_token_abnormal=num_judge_token_abnormal,
            num_judge_provider_wrong_content=num_judge_provider_wrong_content,
            num_judge_fallback_attempt=num_judge_fallback_attempt,
            num_judge_fallback_success=num_judge_fallback_success,
            num_judge_fallback_failure=num_judge_fallback_failure,
            primary_model=self.agent_call_judge_model,
            fallback_model=self.agent_call_judge_fallback_model,
            num_judge_cancelled=summary_extra.get("num_judge_cancelled", 0),
            num_judge_late_cancelled=summary_extra.get("num_judge_cancelled", 0),
            judge_collect_wait_sec=summary_extra.get("judge_collect_wait_sec", judge_wall_time_sec),
            judge_wall_time_sec=judge_wall_time_sec,
            judge_latency_sum_sec=judge_latency_sum,
            path_finalize_submit_wall_sec=path_finalize_submit_wall_sum,
            avg_path_finalize_submit_wall_sec=path_finalize_submit_wall_avg,
            max_path_finalize_submit_wall_sec=path_finalize_submit_wall_max,
            canonicalize_wall_sec=canonicalize_wall_sum,
            avg_canonicalize_wall_sec=canonicalize_wall_avg,
            max_canonicalize_wall_sec=canonicalize_wall_max,
            runtime_path_retag_wall_sec=runtime_path_retag_wall_sum,
            avg_runtime_path_retag_wall_sec=runtime_path_retag_wall_avg,
            max_runtime_path_retag_wall_sec=runtime_path_retag_wall_max,
            action_complete_submit_wall_sec=action_complete_submit_wall_sum,
            avg_action_complete_submit_wall_sec=action_complete_submit_wall_avg,
            max_action_complete_submit_wall_sec=action_complete_submit_wall_max,
            judge_submit_to_collect_elapsed_sec=summary_extra.get(
                "judge_submit_to_collect_elapsed_sec",
                0.0,
            ),
            judge_prompt_tokens_api=judge_prompt_tokens_api or None,
            judge_completion_tokens_api=judge_completion_tokens_api or None,
            judge_total_tokens_api=(judge_prompt_tokens_api + judge_completion_tokens_api) or None,
            judge_cost_api_est=judge_cost_api or None,
            judge_prompt_tokens_char_est=judge_prompt_tokens_char,
            judge_completion_tokens_char_est=judge_completion_tokens_char,
            judge_total_tokens_char_est=judge_total_tokens_char,
            judge_cost_char_est=judge_cost_char,
            process_card_steps=process_card_summary["process_card_steps"],
            synthetic_process_card_steps=process_card_summary["synthetic_process_card_steps"],
            fallback_process_card_steps=process_card_summary["fallback_process_card_steps"],
            process_card_input_tokens_est=process_card_summary["process_card_input_tokens_est"],
            process_card_output_tokens_est=process_card_summary["process_card_output_tokens_est"],
            process_card_total_tokens_est=process_card_total_tokens,
            process_card_cost_est=process_card_cost,
            main_task_total_tokens=main_tokens,
            main_task_total_cost=main_cost,
            main_task_num_paths=main_task_summary["main_task_num_paths"],
            main_task_num_actions=main_task_summary["main_task_num_actions"],
            extra_tokens_est=extra_tokens_est,
            extra_cost_est=extra_cost_est,
            combined_extra_cost_est=extra_cost_est,
            judge_cost_ratio_vs_main=self._safe_ratio(judge_cost_char, main_cost),
            process_card_cost_ratio_vs_main=self._safe_ratio(process_card_cost, main_cost),
            extra_cost_ratio_vs_main=self._safe_ratio(extra_cost_est, main_cost),
            judge_token_ratio_vs_main=self._safe_ratio(judge_total_tokens_char, main_tokens),
            process_card_token_ratio_vs_main=self._safe_ratio(
                process_card_total_tokens,
                main_tokens,
            ),
            extra_token_ratio_vs_main=self._safe_ratio(extra_tokens_est, main_tokens),
            avg_judge_latency_sec=(
                judge_latency_sum / len(judge_latencies) if judge_latencies else 0.0
            ),
            max_judge_latency_sec=max(judge_latencies) if judge_latencies else 0.0,
            avg_judge_api_wall_sec=(
                sum(judge_api_walls) / len(judge_api_walls)
                if judge_api_walls
                else 0.0
            ),
            max_judge_api_wall_sec=max(judge_api_walls) if judge_api_walls else 0.0,
            avg_judge_queue_wait_sec=(
                sum(judge_queue_waits) / len(judge_queue_waits)
                if judge_queue_waits
                else 0.0
            ),
            max_judge_queue_wait_sec=max(judge_queue_waits) if judge_queue_waits else 0.0,
            avg_judge_future_total_sec=(
                sum(judge_future_totals) / len(judge_future_totals)
                if judge_future_totals
                else 0.0
            ),
            max_judge_future_total_sec=max(judge_future_totals) if judge_future_totals else 0.0,
            judge_model=self.agent_call_judge_model,
            judge_max_workers=min(self.agent_call_judge_max_workers, active_judge_count)
            if active_judge_count
            else 0,
            agent_call_judge_timeout_sec=self.agent_call_judge_timeout_sec,
        )
        reward_count = agent_call_judge_reward_summary["count"]
        penalty_rate = (
            agent_call_judge_reward_summary["penalty_count"] / reward_count
            if reward_count
            else 0.0
        )
        print(
            "[agent_call_judge_reward] "
            f"enabled={self.agent_call_judge_reward_enabled} "
            f"apply_to_ppo={self.agent_call_judge_reward_apply_to_ppo} "
            f"weight={self.agent_call_judge_reward_weight} "
            f"count={reward_count} "
            f"used={agent_call_judge_reward_summary['used_count']} "
            f"excluded={agent_call_judge_reward_summary['excluded_count']} "
            f"raw_mean={agent_call_judge_reward_summary['raw_mean']:.6f} "
            f"scaled_mean={agent_call_judge_reward_summary['scaled_mean']:.6f} "
            f"penalty_rate={penalty_rate:.3f} "
            f"final01_sum={agent_call_judge_reward_summary['final_01_reward_sum']:.6f} "
            f"process_sum={agent_call_judge_reward_summary['existing_process_reward_sum']:.6f} "
            f"step_before_sum={agent_call_judge_reward_summary['existing_step_reward_before_judge_sum']:.6f} "
            f"before_sum={agent_call_judge_reward_summary['total_reward_before_judge_sum']:.6f} "
            f"candidate_after_sum={agent_call_judge_reward_summary['total_reward_after_judge_candidate_sum']:.6f} "
            f"actual_after_sum={agent_call_judge_reward_summary['total_reward_after_judge_actual_sum']:.6f}"
        )

    def _extract_main_path_usage(self, global_info):
        workflow = getattr(global_info, "workflow", None)
        actions = list(getattr(workflow, "workflow", []) or [])
        total_tokens = getattr(workflow, "total_tokens", None)
        total_cost = getattr(workflow, "total_cost", None)
        prompt_tokens = getattr(workflow, "prompt_tokens", None)
        completion_tokens = getattr(workflow, "completion_tokens", None)
        if total_tokens is None:
            total_tokens = getattr(global_info, "total_tokens", None)
        if total_cost is None:
            total_cost = getattr(global_info, "total_cost", None)

        action_total_tokens = 0.0
        action_total_cost = 0.0
        action_prompt_tokens = 0.0
        action_completion_tokens = 0.0
        for action in actions:
            action_total_tokens += self._to_float(
                getattr(action, "total_tokens", getattr(action, "tokens", 0.0)),
                0.0,
            )
            action_total_cost += self._to_float(getattr(action, "cost", 0.0), 0.0)
            action_prompt_tokens += self._to_float(
                getattr(action, "prompt_tokens", 0.0),
                0.0,
            )
            action_completion_tokens += self._to_float(
                getattr(action, "completion_tokens", 0.0),
                0.0,
            )

        total_tokens = self._to_float(total_tokens, action_total_tokens)
        total_cost = self._to_float(total_cost, action_total_cost)
        prompt_tokens = self._to_float(prompt_tokens, action_prompt_tokens)
        completion_tokens = self._to_float(completion_tokens, action_completion_tokens)
        return {
            "path_main_total_tokens": total_tokens,
            "path_main_total_cost": total_cost,
            "path_main_num_actions": len(actions),
            "path_main_prompt_tokens": prompt_tokens if prompt_tokens > 0 else None,
            "path_main_completion_tokens": completion_tokens
            if completion_tokens > 0
            else None,
        }

    def _attach_main_path_usage_to_trajectory(self, trajectory, global_info):
        if not trajectory:
            return
        usage = self._extract_main_path_usage(global_info)
        trajectory[-1].update(usage)

    def _summarize_main_task_usage(self, trajectories):
        summary = {
            "main_task_total_tokens": 0.0,
            "main_task_total_cost": 0.0,
            "main_task_num_paths": 0,
            "main_task_num_actions": 0,
        }
        for trajectory in trajectories or []:
            if not isinstance(trajectory, list) or not trajectory:
                continue
            last_step = trajectory[-1] if isinstance(trajectory[-1], dict) else {}
            summary["main_task_num_paths"] += 1
            summary["main_task_total_tokens"] += self._to_float(
                last_step.get("path_main_total_tokens"),
                0.0,
            )
            summary["main_task_total_cost"] += self._to_float(
                last_step.get("path_main_total_cost"),
                0.0,
            )
            summary["main_task_num_actions"] += int(
                self._to_float(last_step.get("path_main_num_actions"), 0.0)
            )
        return summary

    def _annotate_agent_call_judges_legacy(self, task_hash, task, trajectories):
        return self._annotate_agent_call_judges_collect(task_hash, task, trajectories)
        if not self.enable_agent_call_judge:
            return
        trajectories = trajectories if isinstance(trajectories, list) else []
        process_card_summary = self._estimate_process_card_cost_summary(trajectories)
        selected_items = self._select_agent_call_judge_steps(trajectories)
        results = []
        wall_start = time.monotonic()
        num_judge_cancelled = 0
        if selected_items:
            max_workers = min(self.agent_call_judge_max_workers, len(selected_items))
            executor = getattr(self, "agent_call_judge_executor", None)
            if executor is None:
                return
            try:
                future_map = {
                    executor.submit(
                        self._evaluate_agent_call_with_judge,
                        task,
                        trajectory,
                        step,
                        task_hash,
                    ): (trajectory, step)
                    for trajectory, step in selected_items
                }
                done, not_done = concurrent.futures.wait(
                    future_map,
                    timeout=self._get_agent_call_judge_collect_wait_timeout_sec(),
                )
                for future in done:
                    trajectory, step = future_map[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        logger.warning("Agent-call judge future failed: %s", exc)
                        result = self._default_agent_call_judge_result(
                            "error",
                            str(exc),
                        )
                    results.append((trajectory, step, result))
                for future in not_done:
                    trajectory, step = future_map[future]
                    future.cancel()
                    num_judge_cancelled += 1
                    attempt_error_types = ["pending_timeout"]
                    try:
                        timeout_prompt = self._build_agent_call_judge_prompt(
                            task,
                            trajectory,
                            step,
                        )
                    except Exception:
                        timeout_prompt = ""
                    self._dump_agent_call_judge_raw_debug(
                        debug_context={
                            "task_id": step.get("task_id", task_hash),
                            "path_id": self._get_step_canonical_path_id(step),
                            "canonical_path_id": self._get_step_canonical_path_id(step),
                            "original_path_id": self._get_step_original_path_id(step),
                            "step_idx": step.get("step_idx"),
                            "step_uid": self._get_step_uid(step),
                            "action": step.get("action"),
                            "executed_action_name": step.get("executed_action_name"),
                        },
                        attempt_idx=0,
                        retry_count=0,
                        request_max_tokens=self.agent_call_judge_max_tokens,
                        prompt=timeout_prompt,
                        response=None,
                        message=None,
                        raw_content="",
                        parsed=None,
                        parse_error="Judge future timed out.",
                        source="timeout",
                        error_type="timeout",
                        warning_type=None,
                        verdict="neutral",
                        issue_type="timeout",
                        finish_reason=None,
                        native_finish_reason=None,
                        response_format="json_object",
                        reasoning_effort="none"
                        if self._requires_non_reasoning_options()
                        else None,
                        prompt_tokens_api=None,
                        completion_tokens_api=None,
                        total_tokens_api=None,
                        reasoning_tokens_api=None,
                    )
                    result = self._default_agent_call_judge_result(
                        "pending_timeout",
                        "Pending judge future timed out at collect.",
                        latency_sec=self._get_agent_call_judge_collect_wait_timeout_sec(),
                        error_type="pending_timeout",
                        request_max_tokens=self.agent_call_judge_max_tokens,
                        retry_count=0,
                        retry_max_tokens=self.agent_call_judge_max_tokens,
                    )
                    result.update(
                        {
                            "issue_type": "unclear",
                            "attempt_error_types": attempt_error_types,
                        }
                    )
                    results.append(
                        (
                            trajectory,
                            step,
                            result,
                        )
                    )
            finally:
                pass
        judge_wall_time_sec = time.monotonic() - wall_start

        for trajectory, step, result in results:
            self._write_agent_call_judge_result(step, result)
            path_length = len(trajectory) if isinstance(trajectory, list) else 0
            is_final_step = bool(path_length and step is trajectory[-1])
            self._print_probe(
                "agent_call_judge",
                selection_mode=self.agent_call_judge_selection_mode,
                task_id=step.get("task_id", task_hash),
                path_id=self._get_step_canonical_path_id(step),
                canonical_path_id=self._get_step_canonical_path_id(step),
                original_path_id=self._get_step_original_path_id(step),
                step_idx=step.get("step_idx"),
                step_uid=self._get_step_uid(step),
                action=step.get("action"),
                executed_agent_role=step.get("executed_agent_role"),
                executed_action_name=step.get("executed_action_name"),
                path_length=path_length,
                is_final_step=is_final_step,
                raw_reward=step.get("raw_reward"),
                delta=step.get("delta", step.get("improvement", step.get("progress"))),
                state_quality=step.get("state_quality"),
                has_process_card=bool(step.get("has_process_card", self._has_valid_agent_call_judge_process_card(step))),
                process_card_parse_ok=bool(step.get("process_card_parse_ok", False)),
                judge_model=step.get("agent_call_judge_model"),
                primary_model=step.get("agent_call_judge_primary_model"),
                fallback_model=step.get("agent_call_judge_fallback_model"),
                fallback_used=step.get("agent_call_judge_fallback_used", False),
                fallback_reason=step.get("agent_call_judge_fallback_reason"),
                fallback_success=step.get("agent_call_judge_fallback_success", False),
                judge_source=step.get("agent_call_judge_source"),
                verdict=step.get("agent_call_judge_verdict"),
                issue_type=step.get("agent_call_judge_issue_type"),
                necessary=step.get("agent_call_judge_necessary"),
                role_aligned=step.get("agent_call_judge_role_aligned"),
                evidence_grounded=step.get("agent_call_judge_evidence_grounded"),
                new_contribution=step.get("agent_call_judge_new_contribution"),
                termination_safe=step.get("agent_call_judge_termination_safe"),
                reason=step.get("agent_call_judge_reason"),
                prompt_chars=step.get("agent_call_judge_prompt_chars"),
                completion_chars=step.get("agent_call_judge_completion_chars"),
                prompt_tokens_api=step.get("agent_call_judge_prompt_tokens_api"),
                completion_tokens_api=step.get("agent_call_judge_completion_tokens_api"),
                total_tokens_api=step.get("agent_call_judge_total_tokens_api"),
                judge_cost_api_est=step.get("agent_call_judge_cost_api_est"),
                prompt_tokens_char_est=step.get("agent_call_judge_prompt_tokens_char_est"),
                completion_tokens_char_est=step.get("agent_call_judge_completion_tokens_char_est"),
                total_tokens_char_est=step.get("agent_call_judge_total_tokens_char_est"),
                judge_cost_char_est=step.get("agent_call_judge_cost_char_est"),
                latency_sec=step.get("agent_call_judge_latency_sec"),
                enable_thinking=step.get("agent_call_judge_enable_thinking"),
                reasoning_effort=step.get("agent_call_judge_reasoning_effort"),
                response_format=step.get("agent_call_judge_response_format"),
                reasoning_tokens=step.get("agent_call_judge_reasoning_tokens"),
                finish_reason=step.get("agent_call_judge_finish_reason"),
                content_len=step.get("agent_call_judge_content_len"),
                error_type=step.get("agent_call_judge_error_type"),
                warning_type=step.get("agent_call_judge_warning_type"),
                judge_reward=step.get("agent_call_judge_reward"),
                agent_call_judge_request_max_tokens=step.get("agent_call_judge_request_max_tokens"),
                agent_call_judge_retry_count=step.get("agent_call_judge_retry_count"),
                agent_call_judge_attempt_error_types=step.get("agent_call_judge_attempt_error_types"),
                agent_call_judge_primary_model=step.get("agent_call_judge_primary_model"),
                agent_call_judge_fallback_model=step.get("agent_call_judge_fallback_model"),
                agent_call_judge_fallback_used=step.get("agent_call_judge_fallback_used", False),
                agent_call_judge_fallback_reason=step.get("agent_call_judge_fallback_reason"),
                agent_call_judge_fallback_success=step.get("agent_call_judge_fallback_success", False),
                agent_call_judge_retry_max_tokens=step.get("agent_call_judge_retry_max_tokens"),
                agent_call_judge_error_type=step.get("agent_call_judge_error_type"),
                agent_call_judge_warning_type=step.get("agent_call_judge_warning_type"),
                agent_call_judge_finish_reason=step.get("agent_call_judge_finish_reason"),
                agent_call_judge_content_len=step.get("agent_call_judge_content_len"),
                agent_call_judge_reasoning_tokens=step.get("agent_call_judge_reasoning_tokens"),
                agent_call_judge_prompt_tokens_api=step.get("agent_call_judge_prompt_tokens_api"),
                agent_call_judge_completion_tokens_api=step.get("agent_call_judge_completion_tokens_api"),
                agent_call_judge_total_tokens_api=step.get("agent_call_judge_total_tokens_api"),
                agent_call_judge_latency_sec=step.get("agent_call_judge_latency_sec"),
                agent_call_judge_reasoning_effort=step.get("agent_call_judge_reasoning_effort"),
                agent_call_judge_source=step.get("agent_call_judge_source"),
                agent_call_judge_verdict=step.get("agent_call_judge_verdict"),
                agent_call_judge_issue_type=step.get("agent_call_judge_issue_type"),
                agent_call_judge_necessary=step.get("agent_call_judge_necessary"),
                agent_call_judge_role_aligned=step.get("agent_call_judge_role_aligned"),
                agent_call_judge_evidence_grounded=step.get("agent_call_judge_evidence_grounded"),
                agent_call_judge_new_contribution=step.get("agent_call_judge_new_contribution"),
                agent_call_judge_termination_safe=step.get("agent_call_judge_termination_safe"),
                agent_call_judge_reward=step.get("agent_call_judge_reward"),
            )
        judge_prompt_tokens_char = sum(
            int(step.get("agent_call_judge_prompt_tokens_char_est", 0) or 0)
            for _, step, _ in results
        )
        judge_completion_tokens_char = sum(
            int(step.get("agent_call_judge_completion_tokens_char_est", 0) or 0)
            for _, step, _ in results
        )
        judge_cost_char = sum(
            self._to_float(step.get("agent_call_judge_cost_char_est"), 0.0)
            for _, step, _ in results
        )
        judge_prompt_tokens_api = sum(
            int(step.get("agent_call_judge_prompt_tokens_api", 0) or 0)
            for _, step, _ in results
        )
        judge_completion_tokens_api = sum(
            int(step.get("agent_call_judge_completion_tokens_api", 0) or 0)
            for _, step, _ in results
        )
        judge_cost_api = sum(
            self._to_float(step.get("agent_call_judge_cost_api_est"), 0.0)
            for _, step, _ in results
        )
        judge_latencies = [
            self._to_float(step.get("agent_call_judge_latency_sec"), 0.0)
            for _, step, _ in results
        ]
        judge_latency_sum = sum(judge_latencies)
        num_judge_success = sum(
            1 for _, step, _ in results if step.get("agent_call_judge_source") == "llm"
        )
        num_judge_error = sum(
            1 for _, step, _ in results if step.get("agent_call_judge_source") == "error"
        )
        num_judge_final_timeout = sum(
            1 for _, step, _ in results if step.get("agent_call_judge_source") == "timeout"
        )
        num_judge_retry = sum(
            int(step.get("agent_call_judge_retry_count", 0) or 0)
            for _, step, _ in results
        )
        judge_attempt_error_types = [
            error_type
            for _, step, _ in results
            for error_type in (step.get("agent_call_judge_attempt_error_types") or [])
        ]
        if not judge_attempt_error_types:
            judge_attempt_error_types = [
                step.get("agent_call_judge_error_type")
                for _, step, _ in results
                if step.get("agent_call_judge_error_type")
            ]
        num_judge_length_truncated = sum(
            1 for error_type in judge_attempt_error_types if error_type == "length_truncated"
        )
        num_judge_empty_content = sum(
            1 for error_type in judge_attempt_error_types if error_type == "empty_content"
        )
        num_judge_json_parse_error = sum(
            1 for error_type in judge_attempt_error_types if error_type == "json_parse_error"
        )
        num_judge_abort = sum(
            1 for error_type in judge_attempt_error_types if error_type == "abort"
        )
        num_judge_api_error = sum(
            1 for error_type in judge_attempt_error_types if error_type == "api_error"
        )
        num_judge_reasoning_leak = sum(
            1 for error_type in judge_attempt_error_types if error_type == "reasoning_leak"
        )
        num_judge_token_abnormal = sum(
            1 for error_type in judge_attempt_error_types if error_type == "token_abnormal"
        )
        num_judge_timeout = sum(
            1 for error_type in judge_attempt_error_types if error_type == "timeout"
        )
        if not judge_attempt_error_types:
            num_judge_timeout = num_judge_final_timeout
        num_judge_timeout_after_retry = sum(
            1
            for _, step, _ in results
            if step.get("agent_call_judge_source") == "timeout"
            and int(step.get("agent_call_judge_retry_count", 0) or 0) > 0
        )
        num_steps_total = sum(
            len(trajectory) for trajectory in trajectories if isinstance(trajectory, list)
        )
        task_text_for_cost = self._get_task_text_for_agent_call_judge(task, limit=4000)
        main_task_summary = self._summarize_main_task_usage(trajectories)
        judge_total_tokens_char = judge_prompt_tokens_char + judge_completion_tokens_char
        process_card_total_tokens = process_card_summary["process_card_total_tokens_est"]
        process_card_cost = process_card_summary["process_card_cost_est"]
        extra_tokens_est = judge_total_tokens_char + process_card_total_tokens
        extra_cost_est = judge_cost_char + process_card_cost
        main_tokens = main_task_summary["main_task_total_tokens"]
        main_cost = main_task_summary["main_task_total_cost"]
        self._print_probe(
            "agent_call_judge_cost_summary",
            task_id=task_hash,
            selection_mode=self.agent_call_judge_selection_mode,
            num_trajectories=len([item for item in trajectories if isinstance(item, list)]),
            num_steps_total=num_steps_total,
            num_steps_judged=len(results),
            task_chars_est=len(task_text_for_cost),
            task_tokens_est=self._estimate_tokens_from_text(task_text_for_cost),
            num_judge_success=num_judge_success,
            num_judge_error=num_judge_error,
            num_judge_timeout=num_judge_timeout,
            num_judge_timeout_after_retry=num_judge_timeout_after_retry,
            num_judge_retry=num_judge_retry,
            num_judge_length_truncated=num_judge_length_truncated,
            num_judge_empty_content=num_judge_empty_content,
            num_judge_json_parse_error=num_judge_json_parse_error,
            num_judge_abort=num_judge_abort,
            num_judge_api_error=num_judge_api_error,
            num_judge_reasoning_leak=num_judge_reasoning_leak,
            num_judge_token_abnormal=num_judge_token_abnormal,
            num_judge_cancelled=num_judge_cancelled,
            num_judge_late_cancelled=num_judge_cancelled,
            judge_wall_time_sec=judge_wall_time_sec,
            judge_latency_sum_sec=judge_latency_sum,
            judge_prompt_tokens_api=judge_prompt_tokens_api or None,
            judge_completion_tokens_api=judge_completion_tokens_api or None,
            judge_total_tokens_api=(judge_prompt_tokens_api + judge_completion_tokens_api) or None,
            judge_cost_api_est=judge_cost_api or None,
            judge_prompt_tokens_char_est=judge_prompt_tokens_char,
            judge_completion_tokens_char_est=judge_completion_tokens_char,
            judge_total_tokens_char_est=judge_total_tokens_char,
            judge_cost_char_est=judge_cost_char,
            process_card_steps=process_card_summary["process_card_steps"],
            synthetic_process_card_steps=process_card_summary["synthetic_process_card_steps"],
            fallback_process_card_steps=process_card_summary["fallback_process_card_steps"],
            process_card_input_tokens_est=process_card_summary["process_card_input_tokens_est"],
            process_card_output_tokens_est=process_card_summary["process_card_output_tokens_est"],
            process_card_total_tokens_est=process_card_total_tokens,
            process_card_cost_est=process_card_cost,
            main_task_total_tokens=main_tokens,
            main_task_total_cost=main_cost,
            main_task_num_paths=main_task_summary["main_task_num_paths"],
            main_task_num_actions=main_task_summary["main_task_num_actions"],
            extra_tokens_est=extra_tokens_est,
            extra_cost_est=extra_cost_est,
            combined_extra_cost_est=extra_cost_est,
            judge_cost_ratio_vs_main=self._safe_ratio(judge_cost_char, main_cost),
            process_card_cost_ratio_vs_main=self._safe_ratio(process_card_cost, main_cost),
            extra_cost_ratio_vs_main=self._safe_ratio(extra_cost_est, main_cost),
            judge_token_ratio_vs_main=self._safe_ratio(judge_total_tokens_char, main_tokens),
            process_card_token_ratio_vs_main=self._safe_ratio(
                process_card_total_tokens,
                main_tokens,
            ),
            extra_token_ratio_vs_main=self._safe_ratio(extra_tokens_est, main_tokens),
            avg_judge_latency_sec=(
                judge_latency_sum / len(judge_latencies) if judge_latencies else 0.0
            ),
            max_judge_latency_sec=max(judge_latencies) if judge_latencies else 0.0,
            judge_model=self.agent_call_judge_model,
            judge_max_workers=min(self.agent_call_judge_max_workers, len(selected_items))
            if selected_items
            else 0,
            agent_call_judge_timeout_sec=self.agent_call_judge_timeout_sec,
        )

    def _agent_call_judge_record_from_pending_item(self, pending_item, *, timeout_result=None):
        future = pending_item.get("future") if isinstance(pending_item, dict) else None
        result = timeout_result
        if result is None:
            try:
                result = future.result()
            except Exception as exc:
                logger.warning("Agent-call judge future failed: %s", exc)
                result = self._agent_call_judge_neutral_error_result(
                    "api_error",
                    str(exc),
                    judge_key=pending_item.get("judge_key"),
                )
        result = result if isinstance(result, dict) else self._default_agent_call_judge_result("error")
        result.setdefault("judge_key", pending_item.get("judge_key"))
        result.setdefault("async_mode", self.agent_call_judge_async_mode)
        result.setdefault("complete_time", time.monotonic())
        return {
            "trajectory": pending_item.get("trajectory_ref"),
            "step": pending_item.get("step_ref"),
            "result": result,
            "pending_item": pending_item,
            "complete_time": result.get("complete_time"),
        }

    def _pending_timeout_agent_call_judge_result(self, pending_item):
        result = self._agent_call_judge_neutral_error_result(
            "pending_timeout",
            "Pending judge future timed out at collect.",
            judge_key=pending_item.get("judge_key"),
            source="pending_timeout",
        )
        result.update(
            {
                "issue_type": "unclear",
                "attempt_error_types": ["pending_timeout"],
                "complete_time": time.monotonic(),
                "async_mode": self.agent_call_judge_async_mode,
                "request_max_tokens": self.agent_call_judge_max_tokens,
                "retry_count": 0,
                "retry_max_tokens": self._get_agent_call_judge_retry_max_tokens(),
                "api_wall_sec": 0.0,
                "timeout_sec": self.agent_call_judge_timeout_sec,
                "timeout_violation": False,
            }
        )
        return result

    def _collect_pending_agent_call_judges(self, task_hash, task, trajectories):
        trajectories = trajectories if isinstance(trajectories, list) else []
        process_card_summary = self._estimate_process_card_cost_summary(trajectories)
        collect_start = time.monotonic()
        with self._agent_call_judge_pending_lock:
            pending_items = list(self.agent_call_judge_pending.get(task_hash, []))
            task_stats = dict(
                self.agent_call_judge_task_stats.get(
                    task_hash,
                    self._empty_agent_call_judge_task_stats(),
                )
            )
        if self._is_agent_call_judge_action_complete_mode():
            self._register_agent_call_judge_final_step_refs(task_hash, trajectories)
        self._refresh_agent_call_judge_pending_canonical_metadata(pending_items)

        records = []
        done_items = [
            item for item in pending_items if item.get("future") is not None and item["future"].done()
        ]
        remaining_items = [
            item for item in pending_items if item.get("future") is not None and not item["future"].done()
        ]
        missing_future_items = [
            item for item in pending_items if item.get("future") is None
        ]
        for item in done_items:
            records.append(self._agent_call_judge_record_from_pending_item(item))
        for item in missing_future_items:
            records.append(
                self._agent_call_judge_record_from_pending_item(
                    item,
                    timeout_result=self._pending_timeout_agent_call_judge_result(item),
                )
            )

        wait_start = time.monotonic()
        done_after_wait = set()
        not_done_futures = set()
        if remaining_items:
            future_to_item = {item["future"]: item for item in remaining_items}
            done_after_wait, not_done_futures = concurrent.futures.wait(
                future_to_item,
                timeout=self._get_agent_call_judge_pending_collect_wait_timeout_sec(
                    remaining_items
                ),
            )
            for future in done_after_wait:
                records.append(
                    self._agent_call_judge_record_from_pending_item(future_to_item[future])
                )
            for future in not_done_futures:
                item = future_to_item[future]
                future.cancel()
                records.append(
                    self._agent_call_judge_record_from_pending_item(
                        item,
                        timeout_result=self._pending_timeout_agent_call_judge_result(item),
                    )
                )
        judge_collect_wait_sec = time.monotonic() - wait_start if remaining_items else 0.0
        num_pending_timeout = len(not_done_futures) + len(missing_future_items)

        write_stats = self._write_and_probe_agent_call_judge_records(
            task_hash,
            task,
            records,
            self.agent_call_judge_async_mode,
        )
        with self._agent_call_judge_pending_lock:
            latest_task_stats = dict(
                self.agent_call_judge_task_stats.get(task_hash, task_stats)
            )
        submit_to_collect_elapsed = 0.0
        submit_times = [
            self._to_float(item.get("submit_time"), 0.0)
            for item in pending_items
            if item.get("submit_time") is not None
        ]
        if submit_times:
            submit_to_collect_elapsed = max(collect_start - min(submit_times), 0.0)
        pending_submit_stages = sorted(
            {
                str(item.get("submit_stage"))
                for item in pending_items
                if item.get("submit_stage") not in (None, "")
            }
        )
        pending_submit_stage = (
            pending_submit_stages[0]
            if len(pending_submit_stages) == 1
            else ("mixed" if pending_submit_stages else "unknown")
        )
        summary_extra = {
            "num_judge_eligible": task_stats.get("eligible", 0),
            "num_judge_submitted": task_stats.get("submitted", len(pending_items)),
            "num_judge_completed": max(len(records) - num_pending_timeout, 0),
            "num_judge_skipped": task_stats.get("skipped", 0),
            "num_judge_duplicate_submit": task_stats.get("duplicate_submit", 0),
            "num_judge_duplicate_writeback": write_stats.get("duplicate_writeback", 0),
            "num_judge_writeback_mismatch": write_stats.get("writeback_mismatch", 0),
            "num_judge_result_propagated_refs": write_stats.get("result_propagated_refs", 0),
            "num_judge_late_result_dropped": num_pending_timeout,
            "num_judge_cancelled": num_pending_timeout,
            "judge_collect_wait_sec": judge_collect_wait_sec,
            "judge_submit_to_collect_elapsed_sec": submit_to_collect_elapsed,
            "agent_call_judge_submit_stage": pending_submit_stage,
            "path_finalize_submit_wall_secs": task_stats.get(
                "path_finalize_submit_wall_secs",
                [],
            ),
            "canonicalize_wall_secs": task_stats.get("canonicalize_wall_secs", []),
            "runtime_path_retag_wall_secs": task_stats.get(
                "runtime_path_retag_wall_secs",
                [],
            ),
            "action_complete_submit_wall_secs": task_stats.get(
                "action_complete_submit_wall_secs",
                [],
            ),
            "num_action_complete_submitted": task_stats.get(
                "action_complete_submitted",
                0,
            ),
            "num_action_complete_fallback_submit": task_stats.get(
                "action_complete_fallback_submit",
                0,
            ),
            "num_judge_step_ref_registered": latest_task_stats.get(
                "step_ref_registered",
                0,
            ),
            "num_agent_call_judge_eval_record_written": latest_task_stats.get(
                "eval_record_written",
                0,
            ),
            "num_agent_call_judge_eval_record_skipped": latest_task_stats.get(
                "eval_record_skipped",
                0,
            ),
            "num_agent_call_judge_eval_record_duplicate_skipped": latest_task_stats.get(
                "eval_record_duplicate_skipped",
                0,
            ),
            "num_agent_call_judge_eval_record_write_error": latest_task_stats.get(
                "eval_record_write_error",
                0,
            ),
        }
        self._emit_agent_call_judge_summary(
            task_hash,
            task,
            trajectories,
            records,
            process_card_summary,
            selected_count=task_stats.get("submitted", len(pending_items)),
            judge_wall_time_sec=time.monotonic() - collect_start,
            async_mode=self.agent_call_judge_async_mode,
            summary_extra=summary_extra,
        )
        self._cleanup_agent_call_judge_task_state(task_hash)

    def _annotate_agent_call_judges_collect(self, task_hash, task, trajectories):
        trajectories = trajectories if isinstance(trajectories, list) else []
        process_card_summary = self._estimate_process_card_cost_summary(trajectories)
        selected_items = self._select_agent_call_judge_steps(trajectories)
        records = []
        pending_items = []
        seen_keys = set()
        duplicate_submit = 0
        num_cancelled = 0
        wall_start = time.monotonic()
        submit_stage = "collect"
        executor = getattr(self, "agent_call_judge_executor", None)
        if selected_items and executor is not None:
            for trajectory, step in selected_items:
                if not isinstance(step, dict):
                    continue
                canonical_path_id = self._get_step_canonical_path_id(step)
                original_path_id = self._get_step_original_path_id(step)
                step_uid = self._get_step_uid(step)
                judge_key = self._make_agent_call_judge_key_for_step(
                    step.get("task_id", task_hash),
                    step,
                )
                diagnostic_original_judge_key = self._make_original_agent_call_judge_key_for_step(
                    step.get("task_id", task_hash),
                    step,
                )
                if judge_key in seen_keys:
                    duplicate_submit += 1
                    self._print_agent_call_judge_duplicate_submit_probe(
                        task_id=task_hash,
                        path_id=canonical_path_id,
                        canonical_path_id=canonical_path_id,
                        original_path_id=original_path_id,
                        step_idx=step.get("step_idx"),
                        step_uid=step_uid,
                        judge_key=judge_key,
                        step=step,
                        duplicate_reason="judge_key_already_selected",
                        existing_step_submitted=step.get("agent_call_judge_submitted") is True,
                        key_in_pending=False,
                        original_key_in_pending=False,
                        step_has_judge_key=step.get("agent_call_judge_key") is not None,
                        old_judge_key=step.get("agent_call_judge_key"),
                        new_judge_key=judge_key,
                        diagnostic_original_judge_key=diagnostic_original_judge_key,
                        submit_stage=submit_stage,
                    )
                    continue
                seen_keys.add(judge_key)
                step["agent_call_judge_key"] = judge_key
                step["agent_call_judge_selected"] = True
                step["agent_call_judge_submitted"] = True
                trajectory_snapshot, step_snapshot = self._snapshot_agent_call_judge_inputs(
                    trajectory,
                    step,
                )
                submit_time = time.monotonic()
                try:
                    future = executor.submit(
                        self._agent_call_judge_worker,
                        task,
                        trajectory_snapshot,
                        step_snapshot,
                        task_hash,
                        judge_key,
                        self.agent_call_judge_async_mode,
                        submit_time,
                    )
                except Exception as exc:
                    logger.warning("Agent-call judge submit failed: %s", exc)
                    step["agent_call_judge_submitted"] = False
                    continue
                item = {
                    "task_id": task_hash,
                    "path_id": canonical_path_id,
                    "canonical_path_id": canonical_path_id,
                    "original_path_id": original_path_id,
                    "step_idx": step.get("step_idx"),
                    "step_uid": step_uid,
                    "judge_key": judge_key,
                    "diagnostic_original_judge_key": diagnostic_original_judge_key,
                    "future": future,
                    "step_ref": step,
                    "trajectory_ref": trajectory,
                    "eval_trajectory_snapshot": trajectory_snapshot,
                    "eval_step_snapshot": step_snapshot,
                    "submit_time": submit_time,
                    "submit_stage": submit_stage,
                    "action": step.get("action"),
                    "executed_agent_role": step.get("executed_agent_role"),
                    "executed_action_name": step.get("executed_action_name"),
                }
                pending_items.append(item)
                self._print_probe(
                    "agent_call_judge_submit",
                    task_id=task_hash,
                    path_id=canonical_path_id,
                    canonical_path_id=canonical_path_id,
                    original_path_id=original_path_id,
                    step_idx=step.get("step_idx"),
                    step_uid=step_uid,
                    judge_key=judge_key,
                    action=step.get("action"),
                    executed_agent_role=step.get("executed_agent_role"),
                    executed_action_name=step.get("executed_action_name"),
                    async_mode=self.agent_call_judge_async_mode,
                    agent_call_judge_async_mode=self.agent_call_judge_async_mode,
                    async_mode_raw=self.agent_call_judge_async_mode_raw,
                    async_mode_resolved=self.agent_call_judge_async_mode,
                    agent_call_judge_async_mode_raw=self.agent_call_judge_async_mode_raw,
                    agent_call_judge_async_mode_resolved=self.agent_call_judge_async_mode,
                    submit_stage=submit_stage,
                    agent_call_judge_submit_stage=submit_stage,
                    submit_time=submit_time,
                )

            future_to_item = {item["future"]: item for item in pending_items}
            done, not_done = concurrent.futures.wait(
                future_to_item,
                timeout=self._get_agent_call_judge_collect_wait_timeout_sec(),
            )
            for future in done:
                records.append(
                    self._agent_call_judge_record_from_pending_item(future_to_item[future])
                )
            for future in not_done:
                item = future_to_item[future]
                future.cancel()
                num_cancelled += 1
                records.append(
                    self._agent_call_judge_record_from_pending_item(
                        item,
                        timeout_result=self._pending_timeout_agent_call_judge_result(item),
                    )
                )

        judge_wall_time_sec = time.monotonic() - wall_start
        write_stats = self._write_and_probe_agent_call_judge_records(
            task_hash,
            task,
            records,
            self.agent_call_judge_async_mode,
        )
        summary_extra = {
            "num_judge_eligible": len(seen_keys),
            "num_judge_submitted": len(pending_items),
            "num_judge_completed": max(len(records) - num_cancelled, 0),
            "num_judge_skipped": 0,
            "num_judge_duplicate_submit": duplicate_submit,
            "num_judge_duplicate_writeback": write_stats.get("duplicate_writeback", 0),
            "num_judge_writeback_mismatch": write_stats.get("writeback_mismatch", 0),
            "num_judge_late_result_dropped": num_cancelled,
            "num_judge_cancelled": num_cancelled,
            "num_agent_call_judge_eval_record_written": self.agent_call_judge_task_stats[
                task_hash
            ].get("eval_record_written", 0),
            "num_agent_call_judge_eval_record_skipped": self.agent_call_judge_task_stats[
                task_hash
            ].get("eval_record_skipped", 0),
            "num_agent_call_judge_eval_record_duplicate_skipped": self.agent_call_judge_task_stats[
                task_hash
            ].get("eval_record_duplicate_skipped", 0),
            "num_agent_call_judge_eval_record_write_error": self.agent_call_judge_task_stats[
                task_hash
            ].get("eval_record_write_error", 0),
            "judge_collect_wait_sec": judge_wall_time_sec,
            "judge_submit_to_collect_elapsed_sec": 0.0,
            "agent_call_judge_submit_stage": submit_stage,
        }
        self._emit_agent_call_judge_summary(
            task_hash,
            task,
            trajectories,
            records,
            process_card_summary,
            selected_count=len(seen_keys),
            judge_wall_time_sec=judge_wall_time_sec,
            async_mode=self.agent_call_judge_async_mode,
            summary_extra=summary_extra,
        )

    def _submit_agent_call_judges_action_mode(self, task_hash, task, trajectories):
        selected_items = self._select_agent_call_judge_steps(
            trajectories if isinstance(trajectories, list) else []
        )
        for trajectory, step in selected_items:
            if not isinstance(step, dict):
                continue
            self._submit_agent_call_judge_async(
                task,
                trajectory,
                step,
                task_hash,
                self._get_step_canonical_path_id(step),
                step.get("step_idx"),
            )

    def _canonical_positive_monotonic_step_worker(
        self,
        predecessor,
        *,
        task,
        task_hash,
        runtime_path_id,
        step_snapshot,
        submit_time,
        dispatch_time,
    ):
        worker_started = time.monotonic()
        self._print_probe(
            "canonical_positive_monotonic_start",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            predecessor_wait_seconds=max(dispatch_time - submit_time, 0.0),
            executor_queue_seconds=max(worker_started - dispatch_time, 0.0),
            submit_to_worker_seconds=max(worker_started - submit_time, 0.0),
        )

        def progress(stage, payload):
            self._print_probe(
                "canonical_positive_monotonic_stage",
                task_id=task_hash,
                runtime_path_id=str(runtime_path_id),
                step_idx=step_snapshot.get("step_idx"),
                step_uid=step_snapshot.get("step_uid"),
                stage=stage,
                **payload,
            )

        result = self.canonical_positive_monotonic_online.evaluate_state_step(
            task_id=task_hash,
            path_id=runtime_path_id,
            task=task,
            step=step_snapshot,
            predecessor=predecessor,
            progress_callback=progress,
        )
        self._print_probe(
            "canonical_positive_monotonic_state_ready",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            complete=bool(result.get("complete")),
            builder_cache_hit=bool(
                (result.get("builder_call") or {}).get("cache_hit")
            ),
            builder_worker_elapsed_seconds=time.monotonic() - worker_started,
        )
        return result

    def _canonical_positive_monotonic_edge_worker(
        self,
        state_result,
        *,
        task_hash,
        runtime_path_id,
        step_snapshot,
        submit_time,
        dispatch_time,
    ):
        worker_started = time.monotonic()
        self._print_probe(
            "canonical_positive_monotonic_edge_start",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            edge_executor_queue_seconds=max(
                worker_started - dispatch_time,
                0.0,
            ),
            submit_to_edge_worker_seconds=max(
                worker_started - submit_time,
                0.0,
            ),
        )

        def progress(stage, payload):
            self._print_probe(
                "canonical_positive_monotonic_stage",
                task_id=task_hash,
                runtime_path_id=str(runtime_path_id),
                step_idx=step_snapshot.get("step_idx"),
                step_uid=step_snapshot.get("step_uid"),
                stage=stage,
                **payload,
            )

        result = self.canonical_positive_monotonic_online.evaluate_edge_shadow(
            state_result,
            progress_callback=progress,
        )
        self._print_probe(
            "canonical_positive_monotonic_complete",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            complete=bool(result.get("complete")),
            builder_cache_hit=bool(
                (result.get("builder_call") or {}).get("cache_hit")
            ),
            edge_cache_hit=bool(
                (result.get("edge_judge_shadow") or {}).get("cache_hit")
            ),
            edge_failure_kind=(
                result.get("edge_judge_shadow") or {}
            ).get("failure_kind"),
            worker_elapsed_seconds=time.monotonic() - worker_started,
            submit_to_complete_seconds=max(
                time.monotonic() - submit_time,
                0.0,
            ),
        )
        return result

    def _defer_canonical_positive_monotonic_edge_shadow(
        self,
        state_result,
        *,
        task_hash,
        runtime_path_id,
        step_snapshot,
        submit_time,
    ):
        """Finalize the reward-critical state while deferring shadow LLM work."""
        result = copy.deepcopy(state_result)
        result.pop("_edge_context", None)
        shadow = {
            "status": "deferred_offline",
            "stage": "edge_judge",
            "reason": "online_edge_shadow_disabled",
            "reward_effect": "none",
        }
        result["transition"]["edge_judge_shadow"] = copy.deepcopy(shadow)
        result["edge_judge_shadow"] = {
            "ok": False,
            "skipped": True,
            "deferred_offline": True,
            "cache_hit": False,
            "cache_key": None,
            "usage": {},
            "error": None,
            "failure_kind": None,
            "shadow": shadow,
        }
        result["latency_seconds"] = float(
            result.get("state_latency_seconds") or 0.0
        )
        self._print_probe(
            "canonical_positive_monotonic_edge_deferred",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            reward_effect="none",
            offline_replay_available=True,
        )
        self._print_probe(
            "canonical_positive_monotonic_complete",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            complete=bool(result.get("complete")),
            builder_cache_hit=bool(
                (result.get("builder_call") or {}).get("cache_hit")
            ),
            edge_cache_hit=False,
            edge_deferred_offline=True,
            worker_elapsed_seconds=0.0,
            submit_to_complete_seconds=max(
                time.monotonic() - submit_time,
                0.0,
            ),
        )
        return result

    def _dispatch_canonical_positive_monotonic_step(
        self,
        *,
        state_future,
        final_future,
        predecessor_future,
        task,
        task_hash,
        runtime_path_id,
        step_snapshot,
        submit_time,
    ):
        """Dispatch API work only after its predecessor is complete.

        A path tail is represented by ``state_future``.  Waiting for a
        predecessor happens through a completion callback, so no executor
        thread is consumed while the path dependency is unresolved.  The
        shadow-only Edge Judge resolves ``final_future`` independently.
        """
        if state_future.done():
            return
        try:
            predecessor = (
                predecessor_future.result()
                if predecessor_future is not None
                else None
            )
            dispatch_time = time.monotonic()
            self._print_probe(
                "canonical_positive_monotonic_dispatch",
                task_id=task_hash,
                runtime_path_id=str(runtime_path_id),
                step_idx=step_snapshot.get("step_idx"),
                step_uid=step_snapshot.get("step_uid"),
                predecessor_wait_seconds=max(
                    dispatch_time - submit_time,
                    0.0,
                ),
            )
            builder_executor = (
                getattr(
                    self,
                    "canonical_positive_monotonic_builder_executor",
                    None,
                )
                or self.agent_call_judge_executor
            )
            worker_future = builder_executor.submit(
                self._canonical_positive_monotonic_step_worker,
                predecessor,
                task=task,
                task_hash=task_hash,
                runtime_path_id=runtime_path_id,
                step_snapshot=step_snapshot,
                submit_time=submit_time,
                dispatch_time=dispatch_time,
            )

            def state_ready(completed_future):
                try:
                    state_result = completed_future.result()
                    if not state_future.done():
                        # Resolve the causal state first. Its callback submits
                        # the next Builder before this edge is queued.
                        state_future.set_result(state_result)
                    if not state_result.get("complete"):
                        if not final_future.done():
                            final_future.set_result(state_result)
                        return
                    if not getattr(
                        self,
                        "canonical_positive_monotonic_online_edge_shadow_enabled",
                        True,
                    ):
                        deferred_result = (
                            self._defer_canonical_positive_monotonic_edge_shadow(
                                state_result,
                                task_hash=task_hash,
                                runtime_path_id=runtime_path_id,
                                step_snapshot=step_snapshot,
                                submit_time=submit_time,
                            )
                        )
                        if not final_future.done():
                            final_future.set_result(deferred_result)
                        return
                    edge_dispatch_time = time.monotonic()
                    self._print_probe(
                        "canonical_positive_monotonic_edge_dispatch",
                        task_id=task_hash,
                        runtime_path_id=str(runtime_path_id),
                        step_idx=step_snapshot.get("step_idx"),
                        step_uid=step_snapshot.get("step_uid"),
                        submit_to_edge_dispatch_seconds=max(
                            edge_dispatch_time - submit_time,
                            0.0,
                        ),
                    )
                    edge_executor = (
                        getattr(
                            self,
                            "canonical_positive_monotonic_edge_executor",
                            None,
                        )
                        or self.agent_call_judge_executor
                    )
                    edge_future = edge_executor.submit(
                        self._canonical_positive_monotonic_edge_worker,
                        state_result,
                        task_hash=task_hash,
                        runtime_path_id=runtime_path_id,
                        step_snapshot=step_snapshot,
                        submit_time=submit_time,
                        dispatch_time=edge_dispatch_time,
                    )

                    def edge_ready(completed_edge_future):
                        if final_future.done():
                            return
                        try:
                            final_future.set_result(
                                completed_edge_future.result()
                            )
                        except BaseException as exc:
                            final_future.set_exception(exc)

                    edge_future.add_done_callback(edge_ready)
                except BaseException as exc:
                    if not state_future.done():
                        state_future.set_exception(exc)
                    if not final_future.done():
                        final_future.set_exception(exc)

            worker_future.add_done_callback(state_ready)
        except BaseException as exc:
            if not state_future.done():
                state_future.set_exception(exc)
            if not final_future.done():
                final_future.set_exception(exc)

    def _submit_canonical_positive_monotonic_step(
        self,
        *,
        task,
        task_hash,
        runtime_path_id,
        step,
        previous_step=None,
        submit_stage,
    ):
        if (
            not self.canonical_positive_monotonic_online_enabled
            or self.canonical_positive_monotonic_online is None
            or not isinstance(step, dict)
        ):
            return False
        if getattr(
            self,
            "canonical_positive_monotonic_parallel_delta_enabled",
            False,
        ):
            return self._submit_canonical_positive_monotonic_parallel_delta(
                task=task,
                task_hash=task_hash,
                runtime_path_id=runtime_path_id,
                step=step,
                previous_step=previous_step,
                submit_stage=submit_stage,
            )
        step_uid = self._ensure_agent_call_judge_step_uid(
            step,
            task_hash,
            runtime_path_id=runtime_path_id,
            step_idx=step.get("step_idx"),
        )
        with self._agent_call_judge_pending_lock:
            if step_uid in self.canonical_positive_monotonic_submitted_uids[
                task_hash
            ]:
                return False
            path_key = (task_hash, str(runtime_path_id))
            predecessor_future = self.canonical_positive_monotonic_path_tails.get(
                path_key
            )
            step_snapshot = {
                "step_idx": step.get("step_idx"),
                "step_uid": step_uid,
                "executed_action_name": step.get("executed_action_name"),
                "workflow_executed_action_name": step.get(
                    "workflow_executed_action_name"
                ),
                "action": step.get("action"),
                "raw_agent_output_text": step.get("raw_agent_output_text"),
                "agent_output_text": step.get("agent_output_text"),
            }
            submit_time = time.monotonic()
            state_future = concurrent.futures.Future()
            final_future = concurrent.futures.Future()
            self.canonical_positive_monotonic_path_tails[path_key] = (
                state_future
            )
            self.canonical_positive_monotonic_submitted_uids[task_hash].add(
                step_uid
            )
            self.canonical_positive_monotonic_pending[task_hash].append(
                {
                    "future": final_future,
                    "state_future": state_future,
                    "predecessor_future": predecessor_future,
                    "task_id": task_hash,
                    "runtime_path_id": str(runtime_path_id),
                    "step_idx": step.get("step_idx"),
                    "step_uid": step_uid,
                    "submit_stage": submit_stage,
                    "submit_time": submit_time,
                }
            )
        dispatch_kwargs = {
            "state_future": state_future,
            "final_future": final_future,
            "predecessor_future": predecessor_future,
            "task": copy.deepcopy(task),
            "task_hash": task_hash,
            "runtime_path_id": str(runtime_path_id),
            "step_snapshot": step_snapshot,
            "submit_time": submit_time,
        }
        if predecessor_future is None:
            self._dispatch_canonical_positive_monotonic_step(
                **dispatch_kwargs
            )
        else:
            predecessor_future.add_done_callback(
                lambda _completed, kwargs=dispatch_kwargs: (
                    self._dispatch_canonical_positive_monotonic_step(**kwargs)
                )
            )
        step["canonical_positive_monotonic_submitted"] = True
        self._print_probe(
            "canonical_positive_monotonic_submit",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step.get("step_idx"),
            step_uid=step_uid,
            submit_stage=submit_stage,
            has_predecessor=predecessor_future is not None,
        )
        return True

    def _canonical_positive_monotonic_parallel_delta_worker(
        self,
        *,
        task,
        task_hash,
        runtime_path_id,
        step_snapshot,
        previous_step_snapshot,
        submit_time,
    ):
        worker_started = time.monotonic()
        self._print_probe(
            "canonical_parallel_delta_start",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            executor_queue_seconds=max(worker_started - submit_time, 0.0),
        )

        def progress(stage, payload):
            self._print_probe(
                "canonical_parallel_delta_stage",
                task_id=task_hash,
                runtime_path_id=str(runtime_path_id),
                step_idx=step_snapshot.get("step_idx"),
                step_uid=step_snapshot.get("step_uid"),
                stage=stage,
                **payload,
            )

        result = (
            self.canonical_positive_monotonic_online.evaluate_parallel_delta_step(
                task_id=task_hash,
                path_id=runtime_path_id,
                task=task,
                step=step_snapshot,
                previous_step=previous_step_snapshot,
                progress_callback=progress,
            )
        )
        self._print_probe(
            "canonical_parallel_delta_complete",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step_snapshot.get("step_idx"),
            step_uid=step_snapshot.get("step_uid"),
            complete=bool(result.get("complete")),
            cache_hit=bool(
                (result.get("delta_call") or {}).get("cache_hit")
            ),
            worker_elapsed_seconds=time.monotonic() - worker_started,
            submit_to_complete_seconds=max(
                time.monotonic() - submit_time, 0.0
            ),
            error=result.get("error"),
        )
        return result

    def _submit_canonical_positive_monotonic_parallel_delta(
        self,
        *,
        task,
        task_hash,
        runtime_path_id,
        step,
        previous_step,
        submit_stage,
    ):
        step_uid = self._ensure_agent_call_judge_step_uid(
            step,
            task_hash,
            runtime_path_id=runtime_path_id,
            step_idx=step.get("step_idx"),
        )
        snapshot_keys = (
            "step_idx",
            "step_uid",
            "executed_action_name",
            "workflow_executed_action_name",
            "action",
            "raw_agent_output_text",
            "agent_output_text",
            "tool_provenance",
        )
        step_snapshot = {
            key: step.get(key) for key in snapshot_keys
        }
        previous_step_snapshot = (
            {key: previous_step.get(key) for key in snapshot_keys}
            if isinstance(previous_step, dict)
            else None
        )
        with self._agent_call_judge_pending_lock:
            if step_uid in self.canonical_positive_monotonic_submitted_uids[
                task_hash
            ]:
                return False
            self.canonical_positive_monotonic_submitted_uids[task_hash].add(
                step_uid
            )
            submit_time = time.monotonic()
            executor = (
                getattr(
                    self,
                    "canonical_positive_monotonic_delta_executor",
                    None,
                )
                or self.agent_call_judge_executor
            )
            future = executor.submit(
                self._canonical_positive_monotonic_parallel_delta_worker,
                task=copy.deepcopy(task),
                task_hash=task_hash,
                runtime_path_id=str(runtime_path_id),
                step_snapshot=step_snapshot,
                previous_step_snapshot=previous_step_snapshot,
                submit_time=submit_time,
            )
            self.canonical_positive_monotonic_pending[task_hash].append(
                {
                    "future": future,
                    "state_future": None,
                    "predecessor_future": None,
                    "task_id": task_hash,
                    "runtime_path_id": str(runtime_path_id),
                    "step_idx": step.get("step_idx"),
                    "step_uid": step_uid,
                    "submit_stage": submit_stage,
                    "submit_time": submit_time,
                    "pipeline_mode": "parallel_delta",
                }
            )
        step["canonical_positive_monotonic_submitted"] = True
        self._print_probe(
            "canonical_parallel_delta_submit",
            task_id=task_hash,
            runtime_path_id=str(runtime_path_id),
            step_idx=step.get("step_idx"),
            step_uid=step_uid,
            submit_stage=submit_stage,
            has_predecessor_context=isinstance(previous_step, dict),
            causally_blocked=False,
        )
        return True

    def _inherit_canonical_positive_monotonic_path_tail(
        self,
        task_hash,
        parent_runtime_path_id,
        child_runtime_path_id,
    ):
        if not self.canonical_positive_monotonic_online_enabled:
            return
        with self._agent_call_judge_pending_lock:
            parent_key = (task_hash, str(parent_runtime_path_id))
            child_key = (task_hash, str(child_runtime_path_id))
            parent_tail = self.canonical_positive_monotonic_path_tails.get(
                parent_key
            )
            if parent_tail is not None:
                self.canonical_positive_monotonic_path_tails[child_key] = (
                    parent_tail
                )

    def _submit_canonical_positive_monotonic_action_complete(
        self,
        global_info,
        current_action,
    ):
        task_hash = self._get_task_hash(global_info)
        runtime_path_id = (
            self._path_id_to_str(getattr(global_info, "runtime_path_id", None))
            or self._path_id_to_str(getattr(global_info, "path_id", None))
        )
        workflow = getattr(global_info, "workflow", None)
        workflow_steps = list(getattr(workflow, "workflow", []) or [])
        step_idx = len(workflow_steps) - 1
        if runtime_path_id is None or step_idx < 0:
            return False
        with self._lock:
            trajectory = self.trajectory_buffer.get(
                self._get_buffer_key(global_info, runtime_path_id)
            )
            step = (
                trajectory[step_idx]
                if isinstance(trajectory, list) and step_idx < len(trajectory)
                else None
            )
        if not isinstance(step, dict):
            logger.warning(
                "Canonical action-complete hook missing step: task=%s path=%s step=%s",
                task_hash,
                runtime_path_id,
                step_idx,
            )
            return False
        self._attach_action_result_to_step(step, current_action)
        self._set_step_runtime_path_metadata(
            step,
            runtime_path_id,
            original_path_id=getattr(global_info, "lineage_path_id", None)
            or getattr(global_info, "original_path_id", None),
            lineage_path_id=getattr(global_info, "lineage_path_id", None)
            or getattr(global_info, "original_path_id", None),
            parent_path_id=getattr(global_info, "parent_path_id", None),
        )
        self._update_policy_runtime_state_action_complete(
            task_hash=task_hash,
            runtime_path_id=runtime_path_id,
            task=getattr(global_info, "task", {}),
            step=step,
        )
        return self._submit_canonical_positive_monotonic_step(
            task=getattr(global_info, "task", {}),
            task_hash=task_hash,
            runtime_path_id=runtime_path_id,
            step=step,
            previous_step=(
                trajectory[step_idx - 1]
                if step_idx > 0 and isinstance(trajectory, list)
                else None
            ),
            submit_stage="action_complete",
        )

    def _submit_canonical_positive_monotonic_missing_steps(
        self,
        *,
        task,
        task_hash,
        runtime_path_id,
        trajectory,
    ):
        submitted = 0
        steps = self._trajectory_steps(trajectory)
        for ordinal, step in enumerate(steps):
            if self._submit_canonical_positive_monotonic_step(
                task=task,
                task_hash=task_hash,
                runtime_path_id=runtime_path_id,
                step=step,
                previous_step=steps[ordinal - 1] if ordinal > 0 else None,
                submit_stage="path_finalize_fallback",
            ):
                submitted += 1
        return submitted

    def submit_agent_call_judge_action_complete(
        self,
        global_info,
        current_action,
    ):
        if self.canonical_positive_monotonic_online_enabled:
            return self._submit_canonical_positive_monotonic_action_complete(
                global_info,
                current_action,
            )
        if not self.enable_agent_call_judge or not self._is_agent_call_judge_action_complete_mode():
            return False
        wall_start = time.monotonic()
        task_hash = self._get_task_hash(global_info)
        runtime_path_id = (
            self._path_id_to_str(getattr(global_info, "runtime_path_id", None))
            or self._path_id_to_str(getattr(global_info, "path_id", None))
        )
        if runtime_path_id is None:
            return False
        workflow = getattr(global_info, "workflow", None)
        workflow_steps = list(getattr(workflow, "workflow", []) or [])
        step_idx = len(workflow_steps) - 1
        if step_idx < 0:
            return False
        with self._lock:
            key = self._get_buffer_key(global_info, runtime_path_id)
            trajectory = self.trajectory_buffer.get(key)
            step = (
                trajectory[step_idx]
                if isinstance(trajectory, list) and step_idx < len(trajectory)
                else None
            )
        if not isinstance(trajectory, list) or not isinstance(step, dict):
            logger.warning(
                "Action-complete judge hook could not find step: task=%s runtime_path_id=%s step_idx=%s",
                task_hash,
                runtime_path_id,
                step_idx,
            )
            return False

        self._attach_action_result_to_step(step, current_action)
        self._set_step_runtime_path_metadata(
            step,
            runtime_path_id,
            original_path_id=getattr(global_info, "lineage_path_id", None)
            or getattr(global_info, "original_path_id", None),
            lineage_path_id=getattr(global_info, "lineage_path_id", None)
            or getattr(global_info, "original_path_id", None),
            parent_path_id=getattr(global_info, "parent_path_id", None),
        )
        submitted = self._submit_agent_call_judge_action_complete_async(
            getattr(global_info, "task", {}),
            trajectory,
            step,
            task_hash,
            runtime_path_id,
            step_idx,
            submit_stage="action_complete",
        )
        self._record_agent_call_judge_task_timing(
            task_hash,
            "action_complete_submit_wall_secs",
            time.monotonic() - wall_start,
        )
        return submitted

    def _submit_agent_call_judges_action_complete_fallback(
        self,
        task_hash,
        task,
        trajectory,
        runtime_path_id,
    ):
        if not self._is_agent_call_judge_action_complete_mode():
            return 0
        submitted = 0
        for step in self._trajectory_steps(trajectory):
            if not isinstance(step, dict):
                continue
            if step.get("agent_call_judge_submitted") is True:
                continue
            if step.get("agent_call_judge_key") not in (None, ""):
                continue
            if self._agent_call_judge_skip_reason(step) is not None:
                self._mark_agent_call_judge_skipped(
                    step,
                    self._agent_call_judge_skip_reason(step),
                )
                continue
            if self._submit_agent_call_judge_action_complete_async(
                task,
                trajectory,
                step,
                task_hash,
                runtime_path_id,
                step.get("step_idx"),
                submit_stage="action_complete_fallback_path_finalize",
            ):
                submitted += 1
        return submitted

    def _submit_agent_call_judges_path_finalize_mode(
        self,
        task_hash,
        task,
        trajectory,
        runtime_path_id,
    ):
        wall_start = time.monotonic()
        try:
            selected_items = self._select_agent_call_judge_steps([trajectory])
            for trajectory_ref, step in selected_items:
                if not isinstance(step, dict):
                    continue
                self._submit_agent_call_judge_path_finalize_async(
                    task,
                    trajectory_ref,
                    step,
                    task_hash,
                    runtime_path_id,
                    step.get("step_idx"),
                )
        finally:
            self._record_agent_call_judge_task_timing(
                task_hash,
                "path_finalize_submit_wall_secs",
                time.monotonic() - wall_start,
            )

    def _annotate_agent_call_judges(self, task_hash, task, trajectories):
        if not self.enable_agent_call_judge or self.agent_call_judge_async_mode == "none":
            return
        self._record_agent_call_judge_eval_skipped_steps(task_hash, task, trajectories)
        if self._is_agent_call_judge_path_finalize_mode() or self._is_agent_call_judge_action_complete_mode():
            self._collect_pending_agent_call_judges(task_hash, task, trajectories)
            return
        self._annotate_agent_call_judges_collect(task_hash, task, trajectories)

    def _attach_action_result_to_step(self, step, action):
        if not isinstance(step, dict):
            return
        result = action.result if isinstance(getattr(action, "result", None), dict) else {}
        action_payload = action.action if isinstance(getattr(action, "action", None), dict) else {}
        process_card = result.get("process_card")
        process_card = process_card if isinstance(process_card, dict) else {}

        step["executed_agent_role"] = getattr(action, "agent_role", None)
        workflow_action = action_payload.get("action")
        step["workflow_executed_action_name"] = workflow_action
        self._normalize_step_execution_metadata(
            step,
            agent=self._get_runtime_agent_by_role(step.get("executed_agent_role")),
            workflow_action=workflow_action,
        )
        step["agent_output_text"] = self._normalize_persona_snapshot_text(
            result.get("step_data") or result.get("answer"),
            limit=600,
        )
        step["raw_agent_output_text"] = self._normalize_persona_snapshot_text(
            result.get("raw_step_data") or result.get("step_data") or result.get("answer"),
            limit=1000,
        )
        step["process_card"] = process_card
        step["process_card_parse_ok"] = bool(result.get("process_card_parse_ok", False))
        step["process_card_raw_text"] = self._normalize_persona_snapshot_text(
            result.get("process_card_raw_text"),
            limit=800,
        )
        step["has_process_card"] = bool(step["process_card"])
        raw_tool_provenance = result.get("tool_provenance")
        step["tool_provenance"] = (
            build_tool_provenance(
                action_name=workflow_action,
                result=raw_tool_provenance.get("result_text"),
                success=raw_tool_provenance.get("execution_success") is True,
                source_step=int(step.get("step_idx") or 0),
            )
            if isinstance(raw_tool_provenance, dict)
            else None
        )

        self._print_probe(
            "process_card",
            task_id=step.get("task_id"),
            path_id=self._get_step_canonical_path_id(step),
            canonical_path_id=step.get("canonical_path_id"),
            original_path_id=step.get("original_path_id"),
            path_id_source="canonical"
            if step.get("canonical_path_id") is not None
            else "original",
            step_idx=step.get("step_idx"),
            action=step.get("action"),
            executed_action_name=step.get("executed_action_name"),
            has_process_card=step.get("has_process_card"),
            process_card_parse_ok=step.get("process_card_parse_ok"),
            role_goal=process_card.get("role_goal"),
            new_contribution=process_card.get("new_contribution"),
            remaining_risk=process_card.get("remaining_risk"),
            ready_to_terminate=process_card.get("ready_to_terminate"),
        )

    def _record_sampling_path_metadata(self, task_hash, raw_path_id, global_info, trajectory):
        try:
            workflow = getattr(global_info, "workflow", None)
            record = {
                "task_id": task_hash,
                "raw_path_id": self._path_id_to_str(raw_path_id),
                "runtime_path_id": self._path_id_to_str(
                    getattr(global_info, "runtime_path_id", raw_path_id)
                ),
                "lineage_path_id": self._path_id_to_str(
                    getattr(global_info, "lineage_path_id", None)
                ),
                "parent_path_id": self._path_id_to_str(
                    getattr(global_info, "parent_path_id", None)
                ),
                "global_info": global_info,
                "workflow": workflow,
                "trajectory_id": id(trajectory),
                "global_info_id": id(global_info) if global_info is not None else None,
                "workflow_id": id(workflow) if workflow is not None else None,
                "global_info_path_id": self._path_id_to_str(
                    getattr(global_info, "path_id", None)
                ),
                "workflow_path_id": self._path_id_to_str(
                    getattr(workflow, "path_id", None)
                ),
            }
            with self._lock:
                self.sampling_path_records[task_hash].append(record)
        except Exception as exc:
            logger.warning("Sampling path metadata record failed: %s", exc)

    def _get_sampling_path_records(self, task_hash):
        with self._lock:
            return list(self.sampling_path_records.get(task_hash, []))

    def _canonicalize_task_paths(self, task_hash, trajectories):
        trajectories = trajectories if isinstance(trajectories, list) else []
        records = self._get_sampling_path_records(task_hash)
        records_by_trajectory = {
            record.get("trajectory_id"): record for record in records if isinstance(record, dict)
        }
        canonical_meta = {}
        for path_index, path in enumerate(trajectories):
            canonical_path_id = str(path_index)
            steps = self._trajectory_steps(path)
            record = records_by_trajectory.get(id(path), {})
            first_step_path_id = self._first_step_path_id(steps)
            first_step_original_path_id = None
            for step in steps or []:
                if not isinstance(step, dict):
                    continue
                first_step_original_path_id = (
                    self._path_id_to_str(step.get("original_path_id"))
                    or self._path_id_to_str(step.get("lineage_path_id"))
                )
                if first_step_original_path_id is not None:
                    break
            last_step_original_path_id = self._last_step_path_id(steps)
            original_path_id = (
                first_step_original_path_id
                or record.get("lineage_path_id")
                or record.get("raw_path_id")
                or first_step_path_id
                or last_step_original_path_id
            )
            original_path_id = self._path_id_to_str(original_path_id)
            raw_path_id = record.get("raw_path_id")
            writeback_failures = []

            if isinstance(path, dict):
                old_path_id = self._path_id_to_str(path.get("path_id", original_path_id))
                path["path_id"] = canonical_path_id
                path["canonical_path_id"] = canonical_path_id
                if old_path_id is not None and old_path_id != canonical_path_id:
                    path["original_path_id"] = old_path_id

            for step in steps:
                if not isinstance(step, dict):
                    continue
                old_step_path_id = self._path_id_to_str(step.get("path_id"))
                existing_original = self._path_id_to_str(step.get("original_path_id"))
                step_original_path_id = existing_original or old_step_path_id
                if step_original_path_id is not None:
                    step["original_path_id"] = step_original_path_id
                step["path_id"] = canonical_path_id
                step["canonical_path_id"] = canonical_path_id
                step.setdefault("task_id", task_hash)

            global_info = record.get("global_info")
            workflow = record.get("workflow")
            global_original_source = record.get("lineage_path_id") or record.get("global_info_path_id")
            if global_original_source is None and global_info is not None:
                global_original_source = getattr(global_info, "path_id", None)
            global_original_path_id = self._path_id_to_str(global_original_source)
            workflow_original_source = record.get("lineage_path_id") or record.get("workflow_path_id")
            if workflow_original_source is None and workflow is not None:
                workflow_original_source = getattr(workflow, "path_id", None)
            workflow_original_path_id = self._path_id_to_str(workflow_original_source)
            if global_info is not None:
                if global_original_path_id is not None:
                    self._set_path_attr(
                        global_info,
                        "original_path_id",
                        global_original_path_id,
                        writeback_failures,
                    )
                self._set_path_attr(
                    global_info,
                    "path_id",
                    canonical_path_id,
                    writeback_failures,
                )
                self._set_path_attr(
                    global_info,
                    "canonical_path_id",
                    canonical_path_id,
                    writeback_failures,
                )
            if workflow is not None:
                if workflow_original_path_id is not None:
                    self._set_path_attr(
                        workflow,
                        "original_path_id",
                        workflow_original_path_id,
                        writeback_failures,
                    )
                self._set_path_attr(
                    workflow,
                    "path_id",
                    canonical_path_id,
                    writeback_failures,
                )
                self._set_path_attr(
                    workflow,
                    "canonical_path_id",
                    canonical_path_id,
                    writeback_failures,
                )

            canonical_meta[id(path)] = {
                "canonical_path_id": canonical_path_id,
                "original_path_id": original_path_id,
                "raw_path_id": raw_path_id,
                "runtime_path_id": record.get("runtime_path_id"),
                "lineage_path_id": record.get("lineage_path_id"),
                "parent_path_id": record.get("parent_path_id"),
                "first_step_original_path_id": first_step_original_path_id,
                "last_step_original_path_id": last_step_original_path_id,
                "global_info_original_path_id": global_original_path_id,
                "workflow_original_path_id": workflow_original_path_id,
                "global_info_id": record.get("global_info_id"),
                "workflow_id": record.get("workflow_id"),
                "writeback_failures": writeback_failures,
            }
        return canonical_meta

    def _sampling_step_key(self, task_id, step):
        if not isinstance(step, dict):
            return f"{task_id}:unknown_path:unknown_step:unknown_action"
        return self._make_agent_call_judge_key_for_step(
            step.get("task_id", task_id),
            step,
        )

    def _sampling_original_step_key(self, task_id, step):
        if not isinstance(step, dict):
            return None
        self._normalize_step_execution_metadata(step)
        original_path_id = self._get_step_original_path_id(step)
        if original_path_id is None:
            return None
        return self._make_agent_call_judge_key(
            step.get("task_id", task_id),
            original_path_id,
            step.get("step_idx"),
            step.get("executed_action_name"),
            step_uid=self._get_step_uid(step),
        )

    def _record_finalize_task_call_probe(self, task_hash, raw_path_id, global_info, trajectory):
        try:
            path_id = str(raw_path_id)
            finalize_key = (task_hash, path_id)
            with self._lock:
                self.sampling_finalize_counts[finalize_key] += 1
                finalize_call_count = self.sampling_finalize_counts[finalize_key]
            workflow = getattr(global_info, "workflow", None)
            workflow_steps = list(getattr(workflow, "workflow", []) or [])
            workflow_len = len(workflow_steps)
            trajectory_len = len(trajectory) if isinstance(trajectory, list) else 0
            self._print_probe(
                "finalize_task_call",
                task_id=task_hash,
                path_id=path_id,
                original_path_id=path_id,
                canonical_path_id=None,
                path_id_source="original",
                workflow_len=workflow_len,
                trajectory_len=trajectory_len,
                global_info_id=id(global_info),
                path_object_id=id(workflow) if workflow is not None else None,
                finalize_call_index_for_path=finalize_call_count,
            )
            if finalize_call_count > 1:
                self._print_probe(
                    "duplicate_finalize_path",
                    task_id=task_hash,
                    path_id=path_id,
                    original_path_id=path_id,
                    canonical_path_id=None,
                    path_id_source="original",
                    finalize_call_count=finalize_call_count,
                    workflow_len=workflow_len,
                    trajectory_len=trajectory_len,
                )
        except Exception as exc:
            logger.warning("Sampling finalize integrity probe failed: %s", exc)

    def _emit_sampling_integrity_probes(self, task_hash, trajectories, canonical_meta=None):
        try:
            trajectories = trajectories if isinstance(trajectories, list) else []
            canonical_meta = canonical_meta if isinstance(canonical_meta, dict) else {}
            with self._lock:
                finalize_counts = dict(self.sampling_finalize_counts)
            path_ids = []
            original_path_ids = []
            num_steps_per_path = {}
            all_step_keys = []
            all_original_step_keys = []
            path_id_counts = {}
            original_path_id_counts = {}
            num_missing_path_id = 0
            num_missing_step_idx = 0
            num_missing_action = 0
            num_missing_executed_action_name = 0
            num_non_monotonic_step_idx = 0

            for path_index, path in enumerate(trajectories):
                steps = self._trajectory_steps(path)
                if not isinstance(steps, list):
                    continue
                meta = canonical_meta.get(id(path), {})
                first_step = steps[0] if steps and isinstance(steps[0], dict) else {}
                path_id = (
                    meta.get("canonical_path_id")
                    or first_step.get("canonical_path_id")
                    or first_step.get("path_id")
                )
                if path_id is None:
                    num_missing_path_id += 1
                    path_id = f"missing_path_{path_index}"
                path_id = str(path_id)
                path_ids.append(path_id)
                path_id_counts[path_id] = path_id_counts.get(path_id, 0) + 1
                num_steps_per_path[path_id] = len(steps)

                original_path_id = (
                    meta.get("original_path_id")
                    or first_step.get("original_path_id")
                    or meta.get("raw_path_id")
                )
                if original_path_id is not None:
                    original_path_id = str(original_path_id)
                    original_path_ids.append(original_path_id)
                    original_path_id_counts[original_path_id] = (
                        original_path_id_counts.get(original_path_id, 0) + 1
                    )

                step_idx_sequence = []
                step_action_sequence = []
                raw_executed_action_sequence = []
                executed_action_sequence = []
                executed_action_name_source_sequence = []
                executed_action_name_inferred_count = 0
                missing_executed_action_name_after_normalize = 0
                step_uid_sequence = []
                path_step_keys = []
                path_original_step_keys = []
                path_seen = set()
                path_original_seen = set()
                duplicate_step_keys = []
                duplicate_original_step_keys = []
                for step in steps:
                    if not isinstance(step, dict):
                        continue
                    raw_executed_action_sequence.append(
                        step.get("raw_executed_action_name", step.get("executed_action_name"))
                    )
                    self._normalize_step_execution_metadata(step)
                    if step.get("path_id") is None:
                        num_missing_path_id += 1
                    if step.get("step_idx") is None:
                        num_missing_step_idx += 1
                    if not step.get("action"):
                        num_missing_action += 1
                    if not step.get("executed_action_name"):
                        num_missing_executed_action_name += 1
                        missing_executed_action_name_after_normalize += 1
                    step_idx_sequence.append(step.get("step_idx"))
                    step_action_sequence.append(step.get("action"))
                    executed_action_sequence.append(step.get("executed_action_name"))
                    executed_action_name_source_sequence.append(
                        step.get("executed_action_name_source")
                    )
                    if step.get("executed_action_name_inferred"):
                        executed_action_name_inferred_count += 1
                    step_uid = self._get_step_uid(step)
                    if step_uid is not None:
                        step_uid_sequence.append(step_uid)
                    step_key = self._sampling_step_key(task_hash, step)
                    path_step_keys.append(step_key)
                    all_step_keys.append(step_key)
                    if step_key in path_seen:
                        duplicate_step_keys.append(step_key)
                    path_seen.add(step_key)
                    original_step_key = self._sampling_original_step_key(task_hash, step)
                    if original_step_key is not None:
                        path_original_step_keys.append(original_step_key)
                        all_original_step_keys.append(original_step_key)
                        if original_step_key in path_original_seen:
                            duplicate_original_step_keys.append(original_step_key)
                        path_original_seen.add(original_step_key)

                numeric_step_indices = [
                    int(value)
                    for value in step_idx_sequence
                    if isinstance(value, int) or (isinstance(value, str) and value.isdigit())
                ]
                non_monotonic = any(
                    current <= previous
                    for previous, current in zip(numeric_step_indices, numeric_step_indices[1:])
                )
                if non_monotonic:
                    num_non_monotonic_step_idx += 1

                finalize_lookup_path_id = meta.get("raw_path_id") or original_path_id or path_id
                finalize_call_count = finalize_counts.get((task_hash, finalize_lookup_path_id), 0)
                workflow_action_sequence = []
                workflow_id = meta.get("workflow_id")
                for record in self._get_sampling_path_records(task_hash):
                    if record.get("workflow_id") != workflow_id:
                        continue
                    workflow = record.get("workflow")
                    for action in list(getattr(workflow, "workflow", []) or []):
                        payload = getattr(action, "action", None)
                        payload = payload if isinstance(payload, dict) else {}
                        workflow_action_sequence.append(payload.get("action"))
                    break
                self._print_probe(
                    "sampling_path_integrity",
                    task_id=task_hash,
                    path_id=path_id,
                    canonical_path_id=path_id,
                    original_path_id=original_path_id,
                    raw_path_id=meta.get("raw_path_id"),
                    path_length=len(steps),
                    step_idx_sequence=step_idx_sequence,
                    step_action_sequence=step_action_sequence,
                    action_sequence=step_action_sequence,
                    workflow_action_sequence=workflow_action_sequence
                    if workflow_action_sequence
                    else None,
                    raw_executed_action_sequence=raw_executed_action_sequence,
                    executed_action_sequence=executed_action_sequence,
                    executed_action_name_source_sequence=executed_action_name_source_sequence,
                    executed_action_name_inferred_count=executed_action_name_inferred_count,
                    missing_executed_action_name_after_normalize=missing_executed_action_name_after_normalize,
                    step_key_sequence=path_step_keys,
                    original_step_key_sequence=path_original_step_keys
                    if path_original_step_keys
                    else None,
                    duplicate_step_keys=duplicate_step_keys,
                    duplicate_original_step_keys=duplicate_original_step_keys,
                    non_monotonic_step_idx=non_monotonic,
                    finalize_call_count=finalize_call_count,
                    step_uid_sequence=step_uid_sequence if step_uid_sequence else None,
                    canonical_writeback_failures=meta.get("writeback_failures") or None,
                )

            seen_step_keys = set()
            duplicate_step_keys = []
            for step_key in all_step_keys:
                if step_key in seen_step_keys:
                    duplicate_step_keys.append(step_key)
                seen_step_keys.add(step_key)
            seen_original_step_keys = set()
            duplicate_original_step_keys = []
            for step_key in all_original_step_keys:
                if step_key in seen_original_step_keys:
                    duplicate_original_step_keys.append(step_key)
                seen_original_step_keys.add(step_key)
            duplicate_finalize_paths = [
                (task_id, path_id)
                for (task_id, path_id), count in finalize_counts.items()
                if task_id == task_hash and count > 1
            ]
            path_id_collision = sum(max(count - 1, 0) for count in path_id_counts.values())
            original_path_id_collision = sum(
                max(count - 1, 0) for count in original_path_id_counts.values()
            )
            self._print_probe(
                "sampling_integrity_summary",
                task_id=task_hash,
                num_paths=len(path_ids),
                path_ids=path_ids,
                original_path_ids=original_path_ids if original_path_ids else None,
                num_steps_per_path=num_steps_per_path,
                num_unique_step_keys=len(seen_step_keys),
                num_duplicate_step_keys=len(duplicate_step_keys),
                num_duplicate_original_step_keys=len(duplicate_original_step_keys),
                num_finalize_calls=sum(
                    count
                    for (task_id, _), count in finalize_counts.items()
                    if task_id == task_hash
                ),
                num_duplicate_finalize_path=len(duplicate_finalize_paths),
                num_non_monotonic_step_idx=num_non_monotonic_step_idx,
                num_path_id_collision=path_id_collision,
                num_original_path_id_collision=original_path_id_collision,
                num_missing_path_id=num_missing_path_id,
                num_missing_step_idx=num_missing_step_idx,
                num_missing_action=num_missing_action,
                num_missing_executed_action_name=num_missing_executed_action_name,
            )
        except Exception as exc:
            logger.warning("Sampling integrity probes failed: %s", exc)

    def _cleanup_sampling_integrity_task_state(self, task_hash):
        try:
            with self._lock:
                for key in [
                    key for key in self.sampling_finalize_counts if key[0] == task_hash
                ]:
                    self.sampling_finalize_counts.pop(key, None)
                self.sampling_path_records.pop(task_hash, None)
        except Exception as exc:
            logger.warning("Sampling integrity cleanup failed: %s", exc)

    def _cleanup_runtime_path_state(self, task_hash):
        with self._agent_call_judge_pending_lock:
            self.canonical_positive_monotonic_pending.pop(task_hash, None)
            self.canonical_positive_monotonic_submitted_uids.pop(
                task_hash,
                None,
            )
            for key in [
                key
                for key in self.canonical_positive_monotonic_path_tails
                if isinstance(key, tuple) and key and key[0] == task_hash
            ]:
                self.canonical_positive_monotonic_path_tails.pop(key, None)
        with self._lock:
            self._runtime_path_uid_counter.pop(task_hash, None)
            self._agent_call_judge_step_uid_counter.pop(task_hash, None)
            self._runtime_fork_event_counter.pop(task_hash, None)
            self._allocated_runtime_path_ids.pop(task_hash, None)
            self._initial_runtime_path_ids.pop(task_hash, None)
            self._pending_child_runtime_path_ids.pop(task_hash, None)
            for key in [
                key
                for key in self._agent_call_judge_positive_path_budget_used
                if isinstance(key, tuple) and key and key[0] == task_hash
            ]:
                self._agent_call_judge_positive_path_budget_used.pop(key, None)
            for key in [
                key
                for key in self._agent_call_judge_initial_weak_used
                if isinstance(key, tuple) and key and key[0] == task_hash
            ]:
                self._agent_call_judge_initial_weak_used.pop(key, None)
            for key in [
                key
                for key in self._agent_call_judge_conclude_positive_count
                if isinstance(key, tuple) and key and key[0] == task_hash
            ]:
                self._agent_call_judge_conclude_positive_count.pop(key, None)
            for key in [
                key
                for key in self._pending_child_runtime_path_ids
                if isinstance(key, tuple) and key and key[0] == task_hash
            ]:
                self._pending_child_runtime_path_ids.pop(key, None)
        with self._policy_runtime_state_lock:
            for key in [
                key
                for key in self.policy_runtime_states
                if isinstance(key, tuple) and key and key[0] == task_hash
            ]:
                self.policy_runtime_states.pop(key, None)

    def finalize_task(self, transition, global_info):
        raw_path_id = transition.get("path_id")
        if raw_path_id is None:
            raw_path_id = (
                getattr(global_info, "runtime_path_id", None)
                or getattr(global_info, "path_id", None)
            )
        raw_path_id = str(raw_path_id)
        task_hash = self._get_task_hash(global_info)
        key = self._get_buffer_key(global_info, raw_path_id)
        lineage_path_id = (
            self._path_id_to_str(getattr(global_info, "lineage_path_id", None))
            or self._path_id_to_str(getattr(global_info, "original_path_id", None))
            or raw_path_id
        )
        parent_path_id = self._path_id_to_str(getattr(global_info, "parent_path_id", None))

        with self._lock:
            if key not in self.trajectory_buffer:
                logger.error("[Finalize Error] Key %s not found in active buffer!", key)
                return
            trajectory = self.trajectory_buffer[key]
        self._record_sampling_path_metadata(task_hash, raw_path_id, global_info, trajectory)
        self._record_finalize_task_call_probe(task_hash, raw_path_id, global_info, trajectory)

        for index, action in enumerate(global_info.workflow.workflow):
            if index >= len(trajectory):
                break
            step = trajectory[index]
            self._attach_action_result_to_step(step, action)
            penalty = self._compute_execution_cost_penalty(action.cost)
            if penalty > 0:
                step["execution_cost_penalty"] = penalty
                step["cost_penalty"] = self._to_float(step.get("cost_penalty")) + penalty
                step["step_reward"] = self._to_float(step.get("step_reward", step.get("reward"))) - penalty
                step["reward"] = step["step_reward"]
                step["final_reward_after_shaping"] = step["reward"]
        if trajectory:
            raw_reward = self._to_float(transition.get("reward", 0))
            terminator_role = self.agent_role_list[self.end_action_idx]
            last_step = trajectory[-1]
            print(f"\033[1;33m[Finalize] Raw Reward: {raw_reward}\033[0m")

            if last_step.get("action") == terminator_role:
                terminal_components = self._compose_terminal_reward(
                    raw_reward=raw_reward,
                    step_reward=last_step.get("reward"),
                    state_quality=last_step.get("state_quality"),
                    trajectory=trajectory[:-1],
                )
                last_step.setdefault("task_id", task_hash)
                self._set_step_runtime_path_metadata(
                    last_step,
                    raw_path_id,
                    original_path_id=lineage_path_id,
                    lineage_path_id=lineage_path_id,
                    parent_path_id=parent_path_id,
                )
                last_step.setdefault("step_idx", max(len(trajectory) - 1, 0))
                self._terminal_update_fields(
                    last_step,
                    transition,
                    global_info,
                    terminal_components,
                    natural=True,
                )
                terminal_step = last_step
            else:
                state_cpu, rew_val, messages, persona_cpu, outputs = self._run_rollout_policy(
                    global_info, forced_termination=True
                )
                reward_components = self._compose_step_reward(
                    action_idx=self.end_action_idx,
                    step_idx=len(trajectory),
                    current_quality=self._estimate_state_quality(rew_val),
                    trajectory=trajectory,
                )
                terminal_components = self._compose_terminal_reward(
                    raw_reward=raw_reward,
                    step_reward=reward_components["step_reward"],
                    state_quality=reward_components["state_quality"],
                    trajectory=trajectory,
                )
                old_log_prob = outputs["behavior_dist"].log_prob(self.end_action.view(1)).detach().cpu().item()
                terminal_step = self._build_step_data(
                    task_hash=task_hash,
                    path_id=str(raw_path_id),
                    step_idx=len(trajectory),
                    action_idx=self.end_action_idx,
                    actor_prob=outputs["actor_probs"][0, self.end_action_idx].detach().cpu().item(),
                    behavior_prob=outputs["behavior_probs"][0, self.end_action_idx].detach().cpu().item(),
                    old_log_prob=old_log_prob,
                    entropy=0.0,
                    state_cpu=state_cpu,
                    persona_cpu=persona_cpu,
                    state_identifier=transition.get("state", global_info.workflow.state),
                    reward_model=rew_val,
                    reward_components=reward_components,
                    value_pred=outputs["value_pred"].detach().cpu().item(),
                    messages=messages,
                    runtime_path_id=raw_path_id,
                    original_path_id=lineage_path_id,
                    lineage_path_id=lineage_path_id,
                    parent_path_id=parent_path_id,
                    action_mask=outputs["action_mask"],
                    policy_runtime_readiness_before_action=outputs.get(
                        "policy_runtime_readiness_before_action"
                    ),
                )
                process_card = {
                    "role_goal": "Forced termination appended by policy",
                    "used_evidence": [],
                    "new_contribution": "The path reached forced termination.",
                    "remaining_risk": "Forced termination was not selected by the agent.",
                    "ready_to_terminate": "yes",
                }
                terminal_step["executed_agent_role"] = terminator_role
                terminal_step["executed_action_name"] = "forced_terminate"
                terminal_step["agent_output_text"] = ""
                terminal_step["raw_agent_output_text"] = ""
                terminal_step["process_card"] = process_card
                terminal_step["process_card_parse_ok"] = True
                terminal_step["process_card_raw_text"] = json.dumps(process_card, ensure_ascii=False)
                terminal_step["has_process_card"] = True
                self._print_probe(
                    "process_card",
                    task_id=terminal_step.get("task_id"),
                    path_id=self._get_step_canonical_path_id(terminal_step),
                    canonical_path_id=terminal_step.get("canonical_path_id"),
                    original_path_id=terminal_step.get("original_path_id"),
                    path_id_source="canonical"
                    if terminal_step.get("canonical_path_id") is not None
                    else "original",
                    step_idx=terminal_step.get("step_idx"),
                    action=terminal_step.get("action"),
                    executed_action_name=terminal_step.get("executed_action_name"),
                    has_process_card=terminal_step.get("has_process_card"),
                    process_card_parse_ok=terminal_step.get("process_card_parse_ok"),
                    role_goal=process_card.get("role_goal"),
                    new_contribution=process_card.get("new_contribution"),
                    remaining_risk=process_card.get("remaining_risk"),
                    ready_to_terminate=process_card.get("ready_to_terminate"),
                )
                self._terminal_update_fields(
                    terminal_step,
                    transition,
                    global_info,
                    terminal_components,
                    natural=False,
                )
                trajectory.append(terminal_step)

            self._attach_main_path_usage_to_trajectory(trajectory, global_info)
            self._print_probe(
                "termination_behavior",
                task_id=task_hash,
                path_id=str(raw_path_id),
                original_path_id=lineage_path_id,
                canonical_path_id=terminal_step.get("canonical_path_id"),
                path_id_source="canonical"
                if terminal_step.get("canonical_path_id") is not None
                else "original",
                path_length=len(trajectory),
                is_natural_terminate=terminal_step.get("is_natural_terminate"),
                actor_prob=terminal_step.get("actor_prob"),
                behavior_prob=terminal_step.get("behavior_prob"),
                old_log_prob=terminal_step.get("old_log_prob"),
                value_pred=terminal_step.get("value_pred"),
                final_reward=terminal_step.get("reward"),
                raw_reward=terminal_step.get("raw_reward"),
                state_quality=terminal_step.get("state_quality"),
                progress=terminal_step.get("progress"),
                recent_process_mean=terminal_step.get("recent_process_mean"),
                is_low_quality_stop=terminal_step.get("is_low_quality_stop"),
                done=terminal_step.get("done"),
            )
            self._emit_rollout_probes(terminal_step)

            if self.canonical_positive_monotonic_online_enabled:
                self._submit_canonical_positive_monotonic_missing_steps(
                    task=getattr(global_info, "task", {}),
                    task_hash=task_hash,
                    runtime_path_id=raw_path_id,
                    trajectory=trajectory,
                )
            elif self._is_agent_call_judge_path_finalize_mode():
                self._submit_agent_call_judges_path_finalize_mode(
                    task_hash,
                    getattr(global_info, "task", {}),
                    trajectory,
                    raw_path_id,
                )
            elif self._is_agent_call_judge_action_complete_mode():
                self._submit_agent_call_judges_action_complete_fallback(
                    task_hash,
                    getattr(global_info, "task", {}),
                    trajectory,
                    raw_path_id,
                )

        with self._lock:
            self.rewards_history.append(transition.get("reward", 0))
            self.task_aggregation.setdefault(task_hash, []).append(trajectory)
            del self.trajectory_buffer[key]

    def _annotate_canonical_positive_monotonic_online(
        self,
        task_hash,
        task,
        trajectories,
    ):
        runtime = self.canonical_positive_monotonic_online
        if not self.canonical_positive_monotonic_online_enabled:
            return
        if runtime is None:
            raise RuntimeError("Canonical Positive Monotonic runtime is not initialized")

        self._append_agent_call_judge_probe_payload(
            {
                "record_type": "canonical_task_data",
                "task_id": task_hash,
                "task": task,
                "num_trajectories": len(trajectories),
            }
        )
        collect_started = time.monotonic()
        with self._agent_call_judge_pending_lock:
            pending = list(
                self.canonical_positive_monotonic_pending.get(task_hash, [])
            )
        results = []
        future_to_item = {
            item["future"]: item
            for item in pending
        }
        remaining = set(future_to_item)
        while remaining:
            completed, remaining = concurrent.futures.wait(
                remaining,
                timeout=30.0,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not completed:
                self._print_probe(
                    "canonical_positive_monotonic_collect_wait",
                    task_id=task_hash,
                    pending_edges=len(remaining),
                    completed_edges=len(results),
                    collect_elapsed_seconds=(
                        time.monotonic() - collect_started
                    ),
                    pending_step_uids=sorted(
                        str(future_to_item[future].get("step_uid"))
                        for future in remaining
                    ),
                )
                continue
            for future in completed:
                item = future_to_item[future]
                result = future.result()
                result = result if isinstance(result, dict) else {
                    "complete": False,
                    "error": {
                        "stage": "worker",
                        "message": "invalid result",
                    },
                }
                result.setdefault("step_uid", item.get("step_uid"))
                result.setdefault(
                    "runtime_path_id",
                    item.get("runtime_path_id"),
                )
                result.setdefault("step_idx", item.get("step_idx"))
                results.append(result)
        parallel_delta_mode = bool(
            getattr(
                self,
                "canonical_positive_monotonic_parallel_delta_enabled",
                False,
            )
        )
        failures = [result for result in results if not result.get("complete")]
        for result in failures:
            self._append_agent_call_judge_probe_payload(
                {
                    "record_type": "canonical_path_failure",
                    "task_id": task_hash,
                    "path_result": result,
                }
            )
        if failures and not parallel_delta_mode:
            raise RuntimeError(
                "Canonical Positive Monotonic path evaluation failed: "
                + json.dumps(failures, ensure_ascii=False)
            )
        result_by_uid = {
            str(result["step_uid"]): result
            for result in results
            if result.get("step_uid") not in (None, "")
        }
        path_results = []
        for trajectory in trajectories:
            steps = self._trajectory_steps(trajectory)
            if not steps:
                continue
            canonical_path_id = self._get_step_canonical_path_id(
                steps[0],
                fallback_path_id=steps[0].get("path_id"),
            )
            ordered_results = []
            for step in steps:
                step_uid = self._get_step_uid(step)
                result = result_by_uid.get(str(step_uid))
                if result is None:
                    raise RuntimeError(
                        "Missing Canonical Positive Monotonic result for "
                        f"task={task_hash} path={canonical_path_id} "
                        f"step_uid={step_uid}"
                    )
                ordered_results.append(result)
            fallback_count = 0
            if parallel_delta_mode:
                reduced_path = runtime.reduce_parallel_delta_path(
                    task_id=task_hash,
                    path_id=canonical_path_id,
                    task=task,
                    delta_results=ordered_results,
                )
                if not reduced_path.get("complete"):
                    self._append_agent_call_judge_probe_payload(
                        {
                            "record_type": "canonical_path_failure",
                            "task_id": task_hash,
                            "path_result": reduced_path,
                        }
                    )
                    raise RuntimeError(
                        "Canonical parallel delta reduction failed: "
                        + json.dumps(reduced_path, ensure_ascii=False)
                    )
                ordered_results = reduced_path["results"]
                fallback_count = int(
                    reduced_path.get("fallback_count") or 0
                )
            verified_candidate = (
                self.agent_call_judge_reward_mapping_version
                == VERIFIED_PROGRESS_MAPPING_VERSION
            )
            mapped = (
                map_verified_progress_path(
                    [
                        result["verified_transition"]
                        for result in ordered_results
                    ],
                    process_weight=self.agent_call_judge_reward_weight,
                    apply_to_ppo=True,
                )
                if verified_candidate
                else map_gain_preserving_positive_path(
                    [result["transition"] for result in ordered_results],
                    process_weight=self.agent_call_judge_reward_weight,
                    apply_to_ppo=True,
                )
            )
            for step, result, reward in zip(steps, ordered_results, mapped):
                baseline = self._to_float(
                    step.get("reward", step.get("step_reward", 0.0))
                )
                step.setdefault("reward_without_process", baseline)
                step["canonical_positive_monotonic_transition"] = copy.deepcopy(
                    result[
                        "verified_transition"
                        if verified_candidate
                        else "transition"
                    ]
                )
                if verified_candidate:
                    step["verified_progress_transition"] = copy.deepcopy(
                        result["verified_transition"]
                    )
                    step["termination_readiness_after"] = copy.deepcopy(
                        result.get("termination_readiness_after")
                    )
                step["canonical_positive_monotonic_mapping"] = dict(reward)
                inject_monotonic_positive_step_reward(step, reward)
                step["final_reward_after_shaping"] = step["reward"]
                step[
                    "judge_process_reward_added_to_step_reward"
                ] = reward["added_to_step_reward"]
                step[
                    "agent_call_judge_reward_mapping_version"
                ] = reward["mapping_version"]
                self._append_agent_call_judge_probe_payload(
                    {
                        "record_type": "canonical_edge_reward_probe",
                        "judge_model": (
                            self.canonical_positive_monotonic_online_model
                        ),
                        "task_id": task_hash,
                        "path_id": canonical_path_id,
                        "runtime_path_id": result.get("runtime_path_id"),
                        "step_idx": step.get("step_idx"),
                        "step_uid": self._get_step_uid(step),
                        "action": result.get("action"),
                        "agent_output": result.get("agent_output"),
                        "builder_update": result.get("builder_update"),
                        "builder_call": result.get("builder_call"),
                        "parallel_delta": result.get("parallel_delta"),
                        "parallel_delta_call": result.get(
                            "parallel_delta_call"
                        ),
                        "parallel_delta_ambiguous_reasons": result.get(
                            "parallel_delta_ambiguous_reasons"
                        ),
                        "parallel_delta_fallback_used": result.get(
                            "parallel_delta_fallback_used"
                        ),
                        "edge_judge_shadow": result.get(
                            "edge_judge_shadow"
                        ),
                        "transition": result.get("transition"),
                        "verified_transition": result.get(
                            "verified_transition"
                        ),
                        "termination_readiness_after": result.get(
                            "termination_readiness_after"
                        ),
                        "mapping": reward,
                        "reward_without_process": step.get(
                            "reward_without_process"
                        ),
                        "reward_with_process": step.get("reward"),
                        "raw_outcome_reward": step.get("raw_reward"),
                        "done": bool(step.get("done", False)),
                    }
                )
            process_l1 = sum(
                reward["added_to_step_reward"] for reward in mapped
            )
            path_results.append(
                {
                    "num_edges": len(mapped),
                    "positive_edges": sum(
                        reward["added_to_step_reward"] > 0
                        for reward in mapped
                    ),
                    "process_l1": process_l1,
                    "budget_violation": (
                        process_l1
                        > CANONICAL_POSITIVE_MONOTONIC_PATH_BUDGET
                        * self.agent_call_judge_reward_weight
                        + 1e-12
                    ),
                    "edge_shadow_parse_failures": sum(
                        result["edge_judge_shadow"].get("failure_kind")
                        == "parse_validation"
                        for result in ordered_results
                    ),
                    "edge_shadow_transport_failures": sum(
                        result["edge_judge_shadow"].get("failure_kind")
                        == "transport_or_api"
                        for result in ordered_results
                    ),
                    "parallel_delta_fallbacks": fallback_count,
                }
            )
        first_submit = min(
            (item.get("submit_time", collect_started) for item in pending),
            default=collect_started,
        )
        summary = {
            "task_id": task_hash,
            "complete": True,
            "pipeline_mode": (
                "action_complete_all_edge_parallel_delta_local_reduce"
                if parallel_delta_mode
                else "action_complete_state_chain_shadow_parallel"
            ),
            "paths": len(path_results),
            "edges": sum(result["num_edges"] for result in path_results),
            "unique_edges_evaluated": len(results),
            "positive_edges": sum(result["positive_edges"] for result in path_results),
            "positive_paths": sum(
                result["positive_edges"] > 0 for result in path_results
            ),
            "process_l1": sum(result["process_l1"] for result in path_results),
            "max_process_per_path": max(
                (result["process_l1"] for result in path_results),
                default=0.0,
            ),
            "budget_violations": sum(
                result["budget_violation"] for result in path_results
            ),
            "edge_shadow_parse_failures": sum(
                result["edge_shadow_parse_failures"] for result in path_results
            ),
            "edge_shadow_transport_failures": sum(
                result["edge_shadow_transport_failures"] for result in path_results
            ),
            "parallel_delta_fallbacks": sum(
                result.get("parallel_delta_fallbacks", 0)
                for result in path_results
            ),
            "parallel_delta_fallback_rate": (
                sum(
                    result.get("parallel_delta_fallbacks", 0)
                    for result in path_results
                )
                / sum(result["num_edges"] for result in path_results)
                if sum(result["num_edges"] for result in path_results)
                else 0.0
            ),
            "delta_model_fallback_used": sum(
                bool((result.get("delta_call") or {}).get("fallback_used"))
                for result in results
            ),
            "delta_model_fallback_successes": sum(
                bool(
                    (result.get("delta_call") or {}).get(
                        "fallback_success"
                    )
                )
                for result in results
            ),
            "delta_primary_hard_timeouts": sum(
                bool(
                    (
                        (result.get("delta_call") or {}).get(
                            "primary_call"
                        )
                        or {}
                    ).get("hard_timed_out")
                )
                for result in results
            ),
            "delta_fallback_hard_timeouts": sum(
                bool(
                    (
                        (result.get("delta_call") or {}).get(
                            "fallback_call"
                        )
                        or {}
                    ).get("hard_timed_out")
                )
                for result in results
            ),
            "builder_cache_hits": sum(
                bool((result.get("builder_call") or {}).get("cache_hit"))
                for result in results
            ),
            "edge_cache_hits": sum(
                bool(
                    (result.get("edge_judge_shadow") or {}).get(
                        "cache_hit"
                    )
                )
                for result in results
            ),
            "new_builder_tokens": sum(
                int(
                    (result.get("builder_call") or {})
                    .get("usage", {})
                    .get("total_tokens")
                    or 0
                )
                for result in results
                if not (result.get("builder_call") or {}).get("cache_hit")
            ),
            "new_delta_tokens": sum(
                int(
                    (result.get("delta_call") or {})
                    .get("usage", {})
                    .get("total_tokens")
                    or 0
                )
                for result in results
                if not (result.get("delta_call") or {}).get("cache_hit")
            ),
            "new_edge_tokens": sum(
                int(
                    (result.get("edge_judge_shadow") or {})
                    .get("usage", {})
                    .get("total_tokens")
                    or 0
                )
                for result in results
                if not (result.get("edge_judge_shadow") or {}).get(
                    "cache_hit"
                )
            ),
            "collect_wait_seconds": time.monotonic() - collect_started,
            "elapsed_seconds": time.monotonic() - first_submit,
        }
        self.canonical_positive_monotonic_online_task_metrics.append(summary)
        self._append_agent_call_judge_probe_payload(
            {
                "record_type": "canonical_task_summary",
                **summary,
            }
        )
        self._print_probe("canonical_positive_monotonic_task", **summary)

    def _write_canonical_positive_monotonic_online_metrics(
        self,
        *,
        update_result=None,
    ):
        if not self.canonical_positive_monotonic_online_enabled:
            return
        runtime = self.canonical_positive_monotonic_online
        tasks = self.canonical_positive_monotonic_online_task_metrics
        process_l1 = sum(item["process_l1"] for item in tasks)
        positive_edges = sum(item["positive_edges"] for item in tasks)
        edges = sum(item["edges"] for item in tasks)
        positive_paths = sum(item["positive_paths"] for item in tasks)
        paths = sum(item["paths"] for item in tasks)
        update_result = update_result if isinstance(update_result, dict) else {}
        finite_update = bool(update_result) and all(
            math.isfinite(float(value))
            for value in update_result.values()
            if isinstance(value, (int, float))
        )
        payload = {
            "schema_version": "canonical_positive_monotonic_online_smoke_v1",
            "requested_candidate": self.agent_call_judge_requested_candidate_name,
            "resolved_candidate": self.agent_call_judge_resolved_candidate_name,
            "mapping": self.agent_call_judge_reward_mapping_version,
            "process_weight": self.agent_call_judge_reward_weight,
            "path_budget": CANONICAL_POSITIVE_MONOTONIC_PATH_BUDGET,
            "negative_ppo_reward": "OFF",
            "global_realtime_judge": "OFF",
            "task_metrics": tasks,
            "aggregate": {
                "tasks": len(tasks),
                "paths": paths,
                "edges": edges,
                "positive_edges": positive_edges,
                "positive_edge_coverage": (
                    positive_edges / edges if edges else 0.0
                ),
                "positive_paths": positive_paths,
                "positive_path_coverage": (
                    positive_paths / paths if paths else 0.0
                ),
                "process_l1": process_l1,
                "max_process_per_path": max(
                    (item["max_process_per_path"] for item in tasks),
                    default=0.0,
                ),
                "budget_violations": sum(
                    item["budget_violations"] for item in tasks
                ),
                "edge_shadow_parse_failures": sum(
                    item["edge_shadow_parse_failures"] for item in tasks
                ),
                "edge_shadow_transport_failures": sum(
                    item["edge_shadow_transport_failures"] for item in tasks
                ),
                "builder_api_attempts": (
                    runtime.builder_caller.api_attempts if runtime else 0
                ),
                "edge_api_attempts": (
                    runtime.edge_caller.api_attempts if runtime else 0
                ),
                "delta_api_attempts": (
                    runtime.delta_caller.api_attempts if runtime else 0
                ),
                "delta_fallback_api_attempts": (
                    runtime.delta_fallback_caller.api_attempts
                    if runtime and runtime.delta_fallback_caller
                    else 0
                ),
                "builder_cache_hits": (
                    runtime.builder_caller.cache_hits if runtime else 0
                ),
                "edge_cache_hits": (
                    runtime.edge_caller.cache_hits if runtime else 0
                ),
                "delta_cache_hits": (
                    runtime.delta_caller.cache_hits if runtime else 0
                ),
                "delta_fallback_cache_hits": (
                    runtime.delta_fallback_caller.cache_hits
                    if runtime and runtime.delta_fallback_caller
                    else 0
                ),
                "judge_failures": (
                    runtime.builder_caller.failures
                    + runtime.edge_caller.failures
                    + runtime.delta_caller.failures
                    + (
                        runtime.delta_fallback_caller.failures
                        if runtime.delta_fallback_caller
                        else 0
                    )
                    if runtime
                    else 0
                ),
            },
            "gae": dict(self.canonical_positive_monotonic_online_gae_metrics),
            "ppo": {
                "update_completed": bool(update_result),
                "finite": finite_update,
                **update_result,
            },
        }
        gates = {
            "candidate_resolve_correct": online_candidate_contract_is_valid(
                payload["requested_candidate"],
                payload["resolved_candidate"],
                payload["mapping"],
            ),
            "positive_reward_nonzero": process_l1 > 0.0,
            "reward_entered_step_reward": positive_edges > 0,
            "return_changed": bool(
                payload["gae"].get("return_changed_count", 0)
            ),
            "gae_changed": bool(payload["gae"].get("gae_changed_count", 0)),
            "ppo_update_completed": bool(update_result),
            "no_nan": finite_update,
            "reward_budget_invariant": (
                payload["aggregate"]["budget_violations"] == 0
                and payload["aggregate"]["max_process_per_path"]
                <= CANONICAL_POSITIVE_MONOTONIC_PATH_BUDGET
                * self.agent_call_judge_reward_weight
                + 1e-12
            ),
            "no_api_cache_concurrency_bug": (
                runtime.builder_caller.failures == 0
                and payload["aggregate"]["edge_shadow_transport_failures"] == 0
                if runtime
                else False
            ),
            "edge_shadow_fail_open_observable": all(
                "edge_shadow_parse_failures" in item for item in tasks
            ),
        }
        payload["gates"] = gates
        payload["passed"] = all(gates.values())
        self._append_agent_call_judge_probe_payload(
            {
                "record_type": "canonical_online_metrics",
                "metrics": payload,
            }
        )
        output = (
            "results/canonical_positive_monotonic_online/"
            "online_smoke_metrics.json"
        )
        os.makedirs(os.path.dirname(output), exist_ok=True)
        with open(output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    def collect_and_package_task(self, task):
        question = task.get("Question", "default_task")
        task_hash = hashlib.md5(question.encode("utf-8")).hexdigest()[:8]
        with self._lock:
            trajectories = self.task_aggregation.pop(task_hash, None)

        if trajectories:
            canonical_meta = {}
            try:
                canonicalize_start = time.monotonic()
                canonical_meta = self._canonicalize_task_paths(task_hash, trajectories)
                self._record_agent_call_judge_task_timing(
                    task_hash,
                    "canonicalize_wall_secs",
                    time.monotonic() - canonicalize_start,
                )
                self._emit_sampling_integrity_probes(task_hash, trajectories, canonical_meta)
                self._annotate_canonical_positive_monotonic_online(
                    task_hash,
                    task,
                    trajectories,
                )
                self._annotate_agent_call_judges(task_hash, task, trajectories)
            finally:
                if (
                    self._is_agent_call_judge_path_finalize_mode()
                    or self._is_agent_call_judge_action_complete_mode()
                ):
                    self._cleanup_agent_call_judge_task_state(task_hash)
                self._cleanup_sampling_integrity_task_state(task_hash)
                self._cleanup_runtime_path_state(task_hash)
            with self._lock:
                self._calibrate_task_process_signals(task_hash, trajectories)
                self.finished_episodes.append(trajectories)
                print(
                    f"\033[1;32m[Sync Package] Task {task_hash} collected {len(trajectories)} paths.\033[0m"
                )
            self._write_canonical_positive_monotonic_online_metrics()

    def calculate_returns(self, trajectory):
        returns = []
        running = 0.0
        for step in reversed(trajectory):
            running = step.get("reward", 0) + self.gamma * running
            returns.insert(0, running)
        return torch.tensor(returns, device=self.device)

    def _policy_controlled_steps(self, trajectory):
        return [
            step
            for step in self._trajectory_steps(trajectory)
            if isinstance(step, dict) and "state_tensor" in step
        ]

    def _annotate_path_process_advantages(self, batch_episodes):
        config = self._agent_call_judge_reward_config()
        path_infos = []
        path_step_map = {}
        for trajectories in batch_episodes:
            for trajectory in trajectories:
                steps = self._trajectory_steps(trajectory)
                if not steps or not steps[-1].get("finalized", False):
                    continue
                policy_steps = self._policy_controlled_steps(steps)
                first_step = steps[0]
                path_id = self._get_step_canonical_path_id(first_step)
                task_key_info = agent_call_judge_resolve_path_process_task_key(
                    first_step,
                    fallback=path_id,
                )
                task_key = task_key_info["task_key"]
                path_key = (task_key, path_id, id(trajectory))
                final_step = steps[-1]
                path_final_01_reward = self._to_nullable_float(
                    final_step.get("path_final_01_reward")
                )
                if path_final_01_reward is None:
                    for step in reversed(steps):
                        path_final_01_reward = self._to_nullable_float(
                            step.get("path_final_01_reward")
                        )
                        if path_final_01_reward is not None:
                            break
                if path_final_01_reward is None and (
                    final_step.get("done") or final_step.get("finalized")
                ):
                    path_final_01_reward = self._to_nullable_float(
                        final_step.get(
                            "final_01_reward",
                            self._step_final_01_reward(final_step),
                        )
                    )
                components = []
                step_score_by_id = {}
                step_components_by_id = {}
                score = 0.0
                for step in steps:
                    step_score, step_components = agent_call_judge_path_process_score_for_step(
                        step,
                        config,
                    )
                    enriched_step_components = [
                        {
                            **component,
                            "step_idx": step.get("step_idx"),
                            "action": step.get("executed_action_name"),
                        }
                        for component in step_components
                    ]
                    step_score_by_id[id(step)] = step_score
                    step_components_by_id[id(step)] = enriched_step_components
                    score += step_score
                    components.extend(enriched_step_components)
                score = min(
                    score,
                    agent_call_judge_path_process_adv_config(config)[
                        "positive_path_budget_raw"
                    ],
                )
                path_infos.append(
                    {
                        "task_key": task_key,
                        "task_key_source": task_key_info["task_key_source"],
                        "unknown_task_key": task_key_info["unknown_task_key"],
                        "path_key": path_key,
                        "score": score,
                        "components": components,
                        "num_policy_steps": len(policy_steps) or len(steps) or 1,
                        "path_final_01_reward": path_final_01_reward,
                        "steps": steps,
                    }
                )
                path_step_map[path_key] = (
                    steps,
                    policy_steps,
                    step_score_by_id,
                    step_components_by_id,
                )

        adv_by_path = compute_agent_call_judge_path_process_advantages(path_infos, config)
        for path_key, (
            steps,
            policy_steps,
            step_score_by_id,
            step_components_by_id,
        ) in path_step_map.items():
            path_adv = adv_by_path.get(path_key)
            if path_adv is None:
                path_adv = {
                    "path_process_score": 0.0,
                    "path_process_score_components": [],
                    "path_process_adv_enabled": self.agent_call_judge_path_process_adv_enabled,
                    "path_process_adv_mode": self.agent_call_judge_path_process_adv_mode,
                    "path_process_adv_score_norm": self.agent_call_judge_path_process_adv_score_norm,
                    "path_process_adv_score_delta": 0.0,
                    "path_process_adv_scaled_delta": 0.0,
                    "path_process_adv_raw": 0.0,
                    "path_process_adv_clipped": 0.0,
                    "path_process_adv_weight": self.agent_call_judge_path_process_adv_weight,
                    "path_process_adv_apply_negative": self.agent_call_judge_path_process_adv_apply_negative,
                    "path_process_adv_bonus": 0.0,
                    "path_process_adv_step_bonus": 0.0,
                    "path_process_adv_outcome_gate_enabled": self.agent_call_judge_path_process_adv_outcome_gate_enabled,
                    "path_process_adv_outcome_gate_allowed": True,
                    "path_process_adv_outcome_gate_block_reason": None,
                    "path_process_adv_final_reward_used": None,
                    "path_process_adv_sibling_mean": 0.0,
                    "path_process_adv_sibling_std": 0.0,
                    "path_process_adv_rank_in_task": None,
                    "path_process_adv_initial_reasoning_multiplier": (
                        self.agent_call_judge_path_process_adv_initial_reasoning_multiplier
                    ),
                    "path_process_adv_initial_summarize_multiplier": (
                        self.agent_call_judge_path_process_adv_initial_summarize_multiplier
                    ),
                    "path_process_adv_high_precision_component_count": 0,
                    "path_process_adv_weak_component_count": 0,
                    "path_process_adv_initial_component_count": 0,
                }
            path_len = len(steps)
            for step in steps:
                step.update(path_adv)
                step["path_len"] = path_len
                step["is_len1_path"] = path_len == 1
                step["path_final_01_reward"] = path_adv.get(
                    "path_process_adv_final_reward_used",
                    step.get("path_final_01_reward"),
                )
                step["path_process_score_step_contribution"] = step_score_by_id.get(
                    id(step),
                    0.0,
                )
                step["path_process_score_step_components"] = step_components_by_id.get(
                    id(step),
                    [],
                )
                step.setdefault("path_process_adv_step_bonus", 0.0)
            annotate_agent_call_judge_success_onset_for_path(
                steps,
                config,
                path_final_01_reward=path_adv.get("path_process_adv_final_reward_used"),
            )
            if not self.agent_call_judge_path_process_adv_distribute_over_steps:
                continue
            policy_step_ids = {id(step) for step in policy_steps}
            non_policy_steps = [step for step in steps if id(step) not in policy_step_ids]
            for step in non_policy_steps:
                step["path_process_adv_step_bonus"] = 0.0
        annotate_agent_call_judge_success_support_for_paths(
            path_infos,
            config,
            update_stage=True,
        )
        if (
            config.get("agent_call_judge_reward_mapping_version")
            == BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED
        ):
            annotate_agent_call_judge_preanswer_support_v1_1_for_paths(
                path_infos,
                config,
                update_stage=True,
            )
        else:
            annotate_agent_call_judge_baseline_anchored_support_for_paths(
                path_infos,
                config,
                update_stage=True,
            )
        unknown_task_key_count = sum(
            1 for info in path_infos if info.get("unknown_task_key")
        )
        for steps, _policy_steps, _step_scores, _step_components in path_step_map.values():
            for step in steps:
                step["unknown_task_key_count"] = unknown_task_key_count
        if (
            self.agent_call_judge_path_process_adv_enabled
            and unknown_task_key_count > 0
        ):
            raise RuntimeError(
                "agent_call_judge_path_process_adv unknown_task_key_count="
                f"{unknown_task_key_count}; fix task/question ids before online training"
            )

    def _normalize_advantage_tensor(self, tensor):
        if tensor.numel() == 0:
            return tensor
        mean = tensor.mean()
        std = tensor.std(unbiased=False)
        return (tensor - mean) / (std + 1e-8) if std > 1e-5 else tensor - mean

    def calculate_gae_targets(self, trajectory, reward_field="reward"):
        if not trajectory:
            empty = torch.tensor([], device=self.device, dtype=torch.float32)
            return empty, empty
        try:
            rewards = [
                float(step.get(reward_field, step.get("reward", 0.0)))
                for step in trajectory
            ]
            dones = [1.0 if step.get("done", False) else 0.0 for step in trajectory]
            values = [float(step.get("value_pred", 0.0)) for step in trajectory]
            advantages = [0.0] * len(trajectory)
            gae = 0.0
            for index in reversed(range(len(trajectory))):
                next_value = values[index + 1] if index + 1 < len(trajectory) else 0.0
                delta = rewards[index] + self.gamma * next_value * (1.0 - dones[index]) - values[index]
                gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[index]) * gae
                advantages[index] = gae
            adv = torch.tensor(advantages, device=self.device, dtype=torch.float32)
            values_tensor = torch.tensor(values, device=self.device, dtype=torch.float32)
            return adv, adv + values_tensor
        except Exception as exc:
            logger.warning("GAE failed, falling back to returns-based targets: %s", exc)
            rewards = [
                float(step.get(reward_field, step.get("reward", 0.0)))
                for step in trajectory
            ]
            running = 0.0
            fallback_returns = []
            for reward in reversed(rewards):
                running = reward + self.gamma * running
                fallback_returns.append(running)
            returns = torch.tensor(
                list(reversed(fallback_returns)),
                device=self.device,
                dtype=torch.float32,
            )
            values = torch.tensor(
                [float(step.get("value_pred", 0.0)) for step in trajectory],
                device=self.device,
                dtype=torch.float32,
            )
            return returns - values, returns

    def _prepare_training_batch(self, batch_episodes):
        self._annotate_path_process_advantages(batch_episodes)
        lists = {
            "states": [],
            "personas": [],
            "actions": [],
            "old_log_probs": [],
            "value_preds": [],
            "value_targets": [],
            "shadow_value_targets": [],
            "advantages": [],
            "shadow_advantages": [],
            "process_advantages": [],
            "returns": [],
            "prior_probs": [],
            "action_names": [],
            "action_masks": [],
        }
        step_refs = []

        for trajectories in batch_episodes:
            for trajectory in trajectories:
                if not trajectory or not trajectory[-1].get("finalized", False):
                    continue
                repaired_mapping = (
                    self.agent_call_judge_reward_mapping_version
                    in REPAIRED_PROCESS_MAPPING_VERSIONS
                )
                if repaired_mapping:
                    apply_repaired_process_path_budget(
                        trajectory,
                        self._agent_call_judge_reward_config(),
                        apply_to_rewards=(
                            self.agent_call_judge_reward_mapping_version
                            != NO_JUDGE_PROCESS_REWARD_MATCHED_CONTROL
                            and self.agent_call_judge_reward_apply_to_ppo
                        ),
                    )
                traj_advantages, value_targets = self.calculate_gae_targets(trajectory)
                shadow_advantages, shadow_value_targets = self.calculate_gae_targets(
                    trajectory,
                    reward_field="reward_without_process",
                )
                returns = self.calculate_returns(trajectory).to(torch.float32)
                values = [float(step.get("value_pred", 0.0)) for step in trajectory]
                self._print_probe(
                    "critic_quality",
                    task_id=trajectory[0].get("task_id", "unknown_task"),
                    path_id=trajectory[0].get("path_id", "unknown_path"),
                    num_steps=len(trajectory),
                    value_pred_mean=sum(values) / len(values) if values else 0.0,
                    value_target_mean=value_targets.mean().item(),
                    return_mean=returns.mean().item(),
                    advantage_mean=traj_advantages.mean().item(),
                    advantage_abs_mean=traj_advantages.abs().mean().item(),
                    done_ratio=sum(1.0 if s.get("done", False) else 0.0 for s in trajectory) / len(trajectory),
                )
                for step, traj_adv, shadow_adv, value_target, shadow_value_target, ret in zip(
                    trajectory,
                    traj_advantages,
                    shadow_advantages,
                    value_targets,
                    shadow_value_targets,
                    returns,
                ):
                    if "state_tensor" not in step:
                        continue
                    self._ensure_process_signal_fields(step)
                    lists["states"].append(step["state_tensor"])
                    persona_tensor = step.get("persona_tensor")
                    if persona_tensor is None:
                        persona_tensor = self.persona_embedding_matrix.detach().cpu()
                    lists["personas"].append(persona_tensor.unsqueeze(0))
                    lists["actions"].append(int(step["action_index"]))
                    old_log_prob = step.get("old_log_prob", step.get("log_prob"))
                    if old_log_prob is None:
                        old_log_prob = math.log(
                            max(float(step.get("behavior_prob", step.get("prob", 1e-8))), 1e-8)
                        )
                    lists["old_log_probs"].append(float(old_log_prob))
                    process_adv = self._to_float(step.get("calibrated_process_signal"))
                    lists["value_preds"].append(float(step.get("value_pred", 0.0)))
                    lists["value_targets"].append(float(value_target.item()))
                    lists["shadow_value_targets"].append(
                        float(shadow_value_target.item())
                    )
                    lists["advantages"].append(float(traj_adv.item()))
                    lists["shadow_advantages"].append(float(shadow_adv.item()))
                    lists["process_advantages"].append(process_adv)
                    lists["returns"].append(float(ret.item()))
                    lists["prior_probs"].append(float(step.get("prior_prob") or 0.0))
                    lists["action_names"].append(
                        str(step.get("executed_action_name") or "other").strip().lower()
                    )
                    lists["action_masks"].append(
                        torch.as_tensor(
                            step.get(
                                "action_mask",
                                torch.ones(self.actions_dim, dtype=torch.bool),
                            ),
                            dtype=torch.bool,
                        )
                    )
                    step["trajectory_advantage_raw"] = float(traj_adv.item())
                    step["gae_with_process"] = float(traj_adv.item())
                    step["gae_without_process"] = float(shadow_adv.item())
                    step["process_gae_delta"] = float(
                        traj_adv.item() - shadow_adv.item()
                    )
                    step["process_direct_reward_step"] = self._to_float(
                        step.get("judge_process_reward_final"), 0.0
                    )
                    step["process_propagated_advantage_step"] = (
                        step["process_gae_delta"]
                        - step["process_direct_reward_step"]
                    )
                    step["process_advantage_raw"] = process_adv
                    step_refs.append(step)

        if not lists["states"]:
            return None
        batch = {
            "states": torch.cat(lists["states"], dim=0),
            "personas": torch.cat(lists["personas"], dim=0),
            "actions": torch.tensor(lists["actions"], dtype=torch.long),
            "old_log_probs": torch.tensor(lists["old_log_probs"], dtype=torch.float32),
            "value_preds": torch.tensor(lists["value_preds"], dtype=torch.float32),
            "value_targets": torch.tensor(lists["value_targets"], dtype=torch.float32),
            "shadow_value_targets": torch.tensor(
                lists["shadow_value_targets"], dtype=torch.float32
            ),
            "advantages": torch.tensor(lists["advantages"], dtype=torch.float32),
            "shadow_advantages": torch.tensor(
                lists["shadow_advantages"], dtype=torch.float32
            ),
            "trajectory_advantages": torch.tensor(lists["advantages"], dtype=torch.float32),
            "process_advantages": torch.tensor(lists["process_advantages"], dtype=torch.float32),
            "returns": torch.tensor(lists["returns"], dtype=torch.float32),
            "prior_probs": torch.tensor(lists["prior_probs"], dtype=torch.float32),
            "action_names": lists["action_names"],
            "action_masks": torch.stack(lists["action_masks"], dim=0),
        }
        if self.canonical_positive_monotonic_online_enabled:
            gae_delta = batch["advantages"] - batch["shadow_advantages"]
            target_delta = (
                batch["value_targets"] - batch["shadow_value_targets"]
            )
            self.canonical_positive_monotonic_online_gae_metrics = {
                "num_policy_steps": int(gae_delta.numel()),
                "gae_changed_count": int(
                    (gae_delta.abs() > 1e-12).sum().item()
                ),
                "return_changed_count": int(
                    (target_delta.abs() > 1e-12).sum().item()
                ),
                "gae_delta_l1": float(gae_delta.abs().sum().item()),
                "gae_delta_max_abs": float(gae_delta.abs().max().item()),
                "sign_flip_count": int(
                    (
                        (batch["advantages"] * batch["shadow_advantages"] < 0)
                        & (gae_delta.abs() > 1e-12)
                    ).sum().item()
                ),
            }
            for index, step in enumerate(step_refs):
                self._append_agent_call_judge_probe_payload(
                    {
                        "record_type": "canonical_gae_probe",
                        "task_id": step.get("task_id"),
                        "path_id": self._get_step_canonical_path_id(step),
                        "step_idx": step.get("step_idx"),
                        "executed_action_name": step.get(
                            "executed_action_name"
                        ),
                        "reward_without_process": step.get(
                            "reward_without_process"
                        ),
                        "reward_with_process": step.get("reward"),
                        "weighted_process_reward": step.get(
                            "weighted_process_reward"
                        ),
                        "gae_without_process": float(
                            batch["shadow_advantages"][index].item()
                        ),
                        "gae_with_process": float(
                            batch["advantages"][index].item()
                        ),
                        "gae_delta": float(gae_delta[index].item()),
                        "value_target_without_process": float(
                            batch["shadow_value_targets"][index].item()
                        ),
                        "value_target_with_process": float(
                            batch["value_targets"][index].item()
                        ),
                        "done": bool(step.get("done", False)),
                    }
                )
        batch["normalized_trajectory_advantages"] = self._normalize_advantage_tensor(
            batch["trajectory_advantages"]
        )
        batch["normalized_advantages_without_process"] = self._normalize_advantage_tensor(
            batch["shadow_advantages"]
        )
        batch["normalized_advantages_with_process"] = batch[
            "normalized_trajectory_advantages"
        ]
        batch["normalized_process_advantages"] = self._normalize_advantage_tensor(
            batch["process_advantages"]
        )
        batch["normalized_advantages"] = (
            (1.0 - self.process_advantage_alpha) * batch["normalized_trajectory_advantages"]
            + self.process_advantage_alpha * batch["normalized_process_advantages"]
        )
        config = self._agent_call_judge_reward_config()
        if self.agent_call_judge_reward_mapping_version in REPAIRED_PROCESS_MAPPING_VERSIONS:
            # Repaired v1 has exactly one shaping path: step reward -> GAE ->
            # batch normalization -> PPO.  All post-normalization residuals are bypassed.
            batch["normalized_advantages"] = batch[
                "normalized_advantages_with_process"
            ]
            batch["process_normalized_advantage_deltas"] = (
                batch["normalized_advantages_with_process"]
                - batch["normalized_advantages_without_process"]
            )
            batch["final_advantages"] = batch["normalized_advantages"]
            action_stats = defaultdict(
                lambda: {
                    "direct_process_reward_count": 0,
                    "direct_positive_process_reward_mass": 0.0,
                    "direct_negative_process_reward_mass": 0.0,
                    "process_induced_gae_positive_mass": 0.0,
                    "process_induced_gae_negative_mass": 0.0,
                    "process_induced_normalized_advantage_l1": 0.0,
                    "process_induced_normalized_advantage_signed_sum": 0.0,
                }
            )
            for index, step in enumerate(step_refs):
                direct = self._to_float(step.get("judge_process_reward_final"), 0.0)
                gae_delta = self._to_float(step.get("process_gae_delta"), 0.0)
                with_norm = float(
                    batch["normalized_advantages_with_process"][index].item()
                )
                without_norm = float(
                    batch["normalized_advantages_without_process"][index].item()
                )
                norm_delta = with_norm - without_norm
                step["normalized_advantage_without_process"] = without_norm
                step["normalized_advantage_with_process"] = with_norm
                step["process_normalized_advantage_delta"] = norm_delta
                step["trajectory_advantage"] = with_norm
                step["final_advantage"] = with_norm
                action = str(
                    step.get("executed_action_name") or "other"
                ).strip().lower()
                if action == "python":
                    action = "run_python"
                if action not in {
                    "reasoning", "summarize", "run_python", "planning", "modify",
                    "reflect", "critique", "question", "conclude", "terminate",
                    "forced_terminate",
                }:
                    action = "other"
                stats = action_stats[action]
                if direct:
                    stats["direct_process_reward_count"] += 1
                if direct > 0.0:
                    stats["direct_positive_process_reward_mass"] += direct
                elif direct < 0.0:
                    stats["direct_negative_process_reward_mass"] += -direct
                if gae_delta > 0.0:
                    stats["process_induced_gae_positive_mass"] += gae_delta
                elif gae_delta < 0.0:
                    stats["process_induced_gae_negative_mass"] += -gae_delta
                stats["process_induced_normalized_advantage_l1"] += abs(norm_delta)
                stats["process_induced_normalized_advantage_signed_sum"] += norm_delta
            batch["judge_process_action_diagnostics"] = dict(action_stats)
            self._print_probe(
                "judge_process_action_diagnostics",
                mapping_version=self.agent_call_judge_reward_mapping_version,
                action_stats=dict(action_stats),
            )
            return batch
        for index, step in enumerate(step_refs):
            base_advantage = float(batch["normalized_advantages"][index].item())
            path_bonus = self._to_float(step.get("path_process_adv_step_bonus"), 0.0)
            after_process_adv = base_advantage + path_bonus
            early_diag = agent_call_judge_early_stop_prior_diagnostics(
                step,
                config,
                path_len=step.get("path_len", step.get("path_length")),
            )
            step.update(early_diag)
            early_penalty = (
                self._to_float(
                    early_diag.get("early_stop_prior_applied_penalty"),
                    0.0,
                )
                if early_diag.get("early_stop_prior_applied")
                else 0.0
            )
            after_early_stop = after_process_adv + early_penalty
            success_bonus = (
                self._to_float(step.get("success_onset_applied_bonus"), 0.0)
                if step.get("success_onset_applied")
                else 0.0
            )
            support_bonus = (
                self._to_float(step.get("success_support_path_bonus"), 0.0)
                if step.get("success_support_applied")
                else 0.0
            )
            after_success_onset = after_early_stop + success_bonus
            final_advantage = after_success_onset + support_bonus
            step["final_advantage_before_process_adv"] = base_advantage
            step["final_advantage_after_process_adv"] = after_process_adv
            step["final_advantage_before_early_stop_prior"] = after_process_adv
            step["final_advantage_after_early_stop_prior"] = after_early_stop
            step["final_advantage_delta_from_early_stop_prior"] = early_penalty
            step["final_advantage_before_success_onset_bonus"] = after_early_stop
            step["final_advantage_after_success_onset_bonus"] = after_success_onset
            step["final_advantage_delta_from_success_onset_bonus"] = success_bonus
            step["final_advantage_before_success_support"] = after_success_onset
            step["final_advantage_after_success_support"] = final_advantage
            step["final_advantage_delta_from_success_support"] = support_bonus
            step["final_advantage_after_all_process_shaping"] = final_advantage
            step["final_advantage_final_after_all_process_shaping"] = final_advantage
            step["advantage_before_residual"] = final_advantage

        residual_paths = {}
        for step in step_refs:
            task_key = step.get("path_process_adv_task_key", step.get("task_id"))
            path_key = self._get_step_canonical_path_id(step)
            key = (task_key, path_key)
            record = residual_paths.setdefault(
                key,
                {
                    "task_key": task_key,
                    "path_key": path_key,
                    "path_final_01_reward": step.get(
                        "success_onset_path_final_reward",
                        step.get("path_process_adv_final_reward_used"),
                    ),
                    "steps": [],
                },
            )
            record["steps"].append(step)
        annotate_agent_call_judge_mixed_core_residual_for_paths(
            list(residual_paths.values()),
            config,
            advantage_field="advantage_before_residual",
            update_stage=True,
        )
        for step in step_refs:
            before_residual = self._to_float(step.get("advantage_before_residual"), 0.0)
            residual_bonus = (
                self._to_float(step.get("residual_bonus"), 0.0)
                if step.get("mixed_core_residual_applied")
                else 0.0
            )
            after_residual = before_residual + residual_bonus
            step["advantage_before_residual"] = before_residual
            step["residual_bonus"] = residual_bonus
            step["advantage_after_residual"] = after_residual
            step["residual_advantage_delta"] = residual_bonus
            step["advantage_before_preanswer_support"] = after_residual
        if (
            config.get("agent_call_judge_reward_mapping_version")
            == BASELINE_ANCHORED_PREANSWER_SUPPORT_V1_1_CALIBRATED
        ):
            apply_agent_call_judge_preanswer_support_v1_1_residual(
                list(residual_paths.values()),
                config,
                advantage_field="advantage_before_preanswer_support",
            )
        else:
            apply_agent_call_judge_baseline_anchored_support_residual(
                list(residual_paths.values()),
                config,
                advantage_field="advantage_before_preanswer_support",
            )
        shaped_advantages = []
        for step in step_refs:
            final_advantage = self._to_float(
                step.get("advantage_after_preanswer_support"),
                self._to_float(step.get("advantage_after_residual"), 0.0),
            )
            step["final_advantage_after_all_process_shaping"] = final_advantage
            step["final_advantage_final_after_all_process_shaping"] = final_advantage
            shaped_advantages.append(final_advantage)
        old_advantages = batch["normalized_advantages"]
        batch["normalized_advantages"] = torch.as_tensor(
            shaped_advantages,
            dtype=old_advantages.dtype,
            device=old_advantages.device,
        )
        batch["final_advantages"] = batch["normalized_advantages"]
        advantage_device = str(batch["normalized_advantages"].device)
        advantage_dtype = str(batch["normalized_advantages"].dtype)
        advantage_device_match = (
            batch["normalized_advantages"].device == old_advantages.device
        )

        for step, traj_adv, process_adv, final_adv in zip(
            step_refs,
            batch["normalized_trajectory_advantages"].tolist(),
            batch["normalized_process_advantages"].tolist(),
            batch["normalized_advantages"].tolist(),
        ):
            step["trajectory_advantage"] = float(traj_adv)
            step["process_advantage"] = float(process_adv)
            step["final_advantage"] = float(final_adv)
            step["path_process_adv_advantage_device"] = advantage_device
            step["path_process_adv_advantage_dtype"] = advantage_dtype
            step["path_process_adv_device_match"] = advantage_device_match
            self._print_probe(
                "final_advantage",
                task_id=step.get("task_id", "unknown_task"),
                path_id=step.get("path_id", "unknown_path"),
                step_idx=step.get("step_idx"),
                trajectory_advantage=traj_adv,
                process_advantage=process_adv,
                path_process_score=step.get("path_process_score"),
                path_process_adv_enabled=step.get("path_process_adv_enabled"),
                path_process_adv_raw=step.get("path_process_adv_raw"),
                path_process_adv_clipped=step.get("path_process_adv_clipped"),
                path_process_adv_step_bonus=step.get("path_process_adv_step_bonus"),
                path_process_adv_task_key=step.get("path_process_adv_task_key"),
                path_process_adv_task_key_source=step.get(
                    "path_process_adv_task_key_source"
                ),
                path_process_adv_sibling_count=step.get(
                    "path_process_adv_sibling_count"
                ),
                path_process_adv_unknown_task_key=step.get(
                    "path_process_adv_unknown_task_key"
                ),
                unknown_task_key_count=step.get("unknown_task_key_count"),
                path_process_adv_advantage_device=advantage_device,
                path_process_adv_advantage_dtype=advantage_dtype,
                path_process_adv_device_match=advantage_device_match,
                early_stop_prior_candidate_name=step.get(
                    "early_stop_prior_candidate_name"
                ),
                early_stop_prior_candidate=step.get("early_stop_prior_candidate"),
                early_stop_prior_structural_candidate=step.get(
                    "early_stop_prior_structural_candidate"
                ),
                early_stop_prior_eligible=step.get("early_stop_prior_eligible"),
                early_stop_prior_applied=step.get("early_stop_prior_applied"),
                early_stop_prior_configured_penalty=step.get(
                    "early_stop_prior_configured_penalty"
                ),
                early_stop_prior_applied_penalty=step.get(
                    "early_stop_prior_applied_penalty"
                ),
                early_stop_prior_apply_block_reason=step.get(
                    "early_stop_prior_apply_block_reason"
                ),
                final_advantage_before_process_adv=step.get(
                    "final_advantage_before_process_adv"
                ),
                final_advantage_after_process_adv=step.get(
                    "final_advantage_after_process_adv"
                ),
                final_advantage_after_early_stop_prior=step.get(
                    "final_advantage_after_early_stop_prior"
                ),
                success_onset_bonus_enabled=step.get("success_onset_bonus_enabled"),
                success_onset_require_final_correct=step.get(
                    "success_onset_require_final_correct"
                ),
                success_onset_base_bonus=step.get("success_onset_base_bonus"),
                success_onset_action_multiplier=step.get(
                    "success_onset_action_multiplier"
                ),
                success_onset_applied_bonus=step.get("success_onset_applied_bonus"),
                success_onset_structural_candidate=step.get(
                    "success_onset_structural_candidate"
                ),
                success_onset_eligible=step.get("success_onset_eligible"),
                success_onset_applied=step.get("success_onset_applied"),
                success_onset_block_reason=step.get("success_onset_block_reason"),
                success_onset_is_first_answer_onset=step.get(
                    "success_onset_is_first_answer_onset"
                ),
                success_onset_first_answer_onset_step_idx=step.get(
                    "success_onset_first_answer_onset_step_idx"
                ),
                success_onset_seen_prior_answer_evidence_in_path=step.get(
                    "success_onset_seen_prior_answer_evidence_in_path"
                ),
                success_onset_once_per_path=step.get("success_onset_once_per_path"),
                success_onset_max_step_idx=step.get("success_onset_max_step_idx"),
                success_onset_action_allowed=step.get("success_onset_action_allowed"),
                success_onset_excluded_terminal=step.get(
                    "success_onset_excluded_terminal"
                ),
                success_onset_excluded_planning_like=step.get(
                    "success_onset_excluded_planning_like"
                ),
                success_onset_path_final_reward=step.get(
                    "success_onset_path_final_reward"
                ),
                success_onset_path_final_correct=step.get(
                    "success_onset_path_final_correct"
                ),
                final_advantage_before_success_onset_bonus=step.get(
                    "final_advantage_before_success_onset_bonus"
                ),
                final_advantage_after_success_onset_bonus=step.get(
                    "final_advantage_after_success_onset_bonus"
                ),
                final_advantage_delta_from_success_onset_bonus=step.get(
                    "final_advantage_delta_from_success_onset_bonus"
                ),
                final_advantage_final_after_all_process_shaping=step.get(
                    "final_advantage_final_after_all_process_shaping"
                ),
                final_advantage=final_adv,
            )
            self._write_agent_call_judge_pathadv_probe(step)
        return batch

    def run_policy_phase(self, batch_data):
        self.policy_network.train()
        self.value_network.train()
        states = batch_data["states"]
        personas = batch_data["personas"]
        actions = batch_data["actions"]
        old_log_probs = batch_data["old_log_probs"]
        advantages = batch_data["normalized_advantages"]
        value_targets = batch_data["value_targets"]
        priors = batch_data["prior_probs"]
        action_names = batch_data.get("action_names", ["other"] * states.shape[0])
        action_masks = batch_data.get(
            "action_masks",
            torch.ones(
                (states.shape[0], self.actions_dim), dtype=torch.bool
            ),
        )
        process_advantage_deltas = batch_data.get(
            "process_normalized_advantage_deltas",
            torch.zeros_like(advantages),
        )

        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "prior_kl_loss": 0.0}
        steps = 0
        for epoch_idx in range(self.ppo_epochs):
            permutation = torch.randperm(states.shape[0])
            for mini_batch_idx, start_idx in enumerate(range(0, states.shape[0], self.mini_batch_size)):
                idx = permutation[start_idx:start_idx + self.mini_batch_size]
                b_states = states[idx].to(self.device)
                b_personas = personas[idx].to(self.device)
                b_actions = actions[idx].to(self.device)
                b_old_log_probs = old_log_probs[idx].to(self.device)
                b_advantages = advantages[idx].to(self.device)
                b_targets = value_targets[idx].to(self.device)
                b_priors = priors[idx].to(self.device)
                b_process_deltas = process_advantage_deltas[idx].to(self.device)
                selected_indices = idx.detach().cpu().tolist()
                b_action_names = [action_names[i] for i in selected_indices]
                b_action_masks = action_masks[idx].to(self.device)

                self.policy_optimizer.zero_grad()
                actor_probs = self.policy_network.get_actor_probs(b_states, b_personas)
                actor_probs = apply_action_mask(actor_probs, b_action_masks)
                dist = torch.distributions.Categorical(actor_probs)
                new_log_probs = dist.log_prob(b_actions)
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_log_probs - b_old_log_probs)
                policy_loss = -torch.min(
                    ratio * b_advantages,
                    torch.clamp(ratio, 1.0 - self.ppo_clip_eps, 1.0 + self.ppo_clip_eps)
                    * b_advantages,
                ).mean()

                selected_probs = actor_probs.gather(1, b_actions.unsqueeze(1)).squeeze(1)
                has_prior = (b_priors > 0).float()
                prior_kl = b_priors * (
                    torch.log(b_priors + 1e-10) - torch.log(selected_probs + 1e-10)
                )
                prior_kl_loss = self.lambda_kl_loss * (
                    (prior_kl * has_prior).sum() / has_prior.sum().clamp_min(1.0)
                )
                (policy_loss + prior_kl_loss - self.entropy_coef * entropy).backward()
                torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=1.0)
                self.policy_optimizer.step()

                self.value_optimizer.zero_grad()
                value_preds = self.value_network(b_states).squeeze(-1)
                value_loss = F.mse_loss(value_preds, b_targets)
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), max_norm=1.0)
                self.value_optimizer.step()

                totals["policy_loss"] += policy_loss.detach().item()
                totals["value_loss"] += value_loss.detach().item()
                totals["entropy"] += entropy.detach().item()
                totals["prior_kl_loss"] += prior_kl_loss.detach().item()
                steps += 1
                self.policy_update_count += 1
                self._print_probe(
                    "ppo_dynamics",
                    epoch_idx=epoch_idx,
                    mini_batch_idx=mini_batch_idx,
                    ratio_mean=ratio.mean().detach().item(),
                    ratio_std=ratio.std(unbiased=False).detach().item(),
                    ratio_p90=torch.quantile(ratio.detach(), 0.90).item(),
                    ratio_p95=torch.quantile(ratio.detach(), 0.95).item(),
                    ratio_max=ratio.max().detach().item(),
                    clip_frac=(torch.abs(ratio - 1.0) > self.ppo_clip_eps).float().mean().detach().item(),
                    action_entropy=entropy.detach().item(),
                    kl_old_policy_current_policy=(
                        b_old_log_probs - new_log_probs
                    ).mean().detach().item(),
                    policy_loss=policy_loss.detach().item(),
                    value_loss=value_loss.detach().item(),
                    entropy=entropy.detach().item(),
                    prior_kl_loss=prior_kl_loss.detach().item(),
                    advantage_mean=b_advantages.mean().detach().item(),
                    advantage_abs_mean=b_advantages.abs().mean().detach().item(),
                    action_distribution={
                        action: b_action_names.count(action) / max(len(b_action_names), 1)
                        for action in sorted(set(b_action_names))
                    },
                    action_diagnostics={
                        action: {
                            "old_log_prob_mean": b_old_log_probs[
                                torch.tensor(
                                    [i for i, name in enumerate(b_action_names) if name == action],
                                    device=self.device,
                                )
                            ].mean().detach().item(),
                            "new_log_prob_mean": new_log_probs[
                                torch.tensor(
                                    [i for i, name in enumerate(b_action_names) if name == action],
                                    device=self.device,
                                )
                            ].mean().detach().item(),
                            "log_prob_delta": (
                                new_log_probs[
                                    torch.tensor(
                                        [i for i, name in enumerate(b_action_names) if name == action],
                                        device=self.device,
                                    )
                                ]
                                - b_old_log_probs[
                                    torch.tensor(
                                        [i for i, name in enumerate(b_action_names) if name == action],
                                        device=self.device,
                                    )
                                ]
                            ).mean().detach().item(),
                            "positive_normalized_advantage_mass": b_advantages[
                                torch.tensor(
                                    [i for i, name in enumerate(b_action_names) if name == action],
                                    device=self.device,
                                )
                            ].clamp_min(0).sum().detach().item(),
                            "negative_normalized_advantage_mass": -b_advantages[
                                torch.tensor(
                                    [i for i, name in enumerate(b_action_names) if name == action],
                                    device=self.device,
                                )
                            ].clamp_max(0).sum().detach().item(),
                            "net_normalized_advantage_mass": b_advantages[
                                torch.tensor(
                                    [i for i, name in enumerate(b_action_names) if name == action],
                                    device=self.device,
                                )
                            ].sum().detach().item(),
                            "process_induced_advantage_mass": b_process_deltas[
                                torch.tensor(
                                    [i for i, name in enumerate(b_action_names) if name == action],
                                    device=self.device,
                                )
                            ].sum().detach().item(),
                        }
                        for action in sorted(set(b_action_names))
                    },
                )
                torch.cuda.empty_cache()
        return {key: value / max(steps, 1) for key, value in totals.items()}

    def run_auxiliary_phase(self, states, personas, value_targets, reference_policy_probs):
        if states.numel() == 0:
            return {}
        self.policy_network.train()
        totals = {"auxiliary_loss": 0.0, "auxiliary_value_loss": 0.0, "auxiliary_kl_loss": 0.0}
        steps = 0
        for aux_epoch_idx in range(self.auxiliary_epochs):
            permutation = torch.randperm(states.shape[0])
            for mini_batch_idx, start_idx in enumerate(range(0, states.shape[0], self.mini_batch_size)):
                idx = permutation[start_idx:start_idx + self.mini_batch_size]
                b_states = states[idx].to(self.device)
                b_personas = personas[idx].to(self.device)
                b_targets = value_targets[idx].to(self.device)
                b_reference = reference_policy_probs[idx].to(self.device)

                self.policy_optimizer.zero_grad()
                current_probs = self.policy_network.get_actor_probs(b_states, b_personas)
                aux_values = self.policy_network.get_aux_value(b_states, b_personas).squeeze(-1)
                aux_value_loss = F.mse_loss(aux_values, b_targets)
                kl_loss = F.kl_div(
                    torch.log(current_probs + 1e-10),
                    b_reference,
                    reduction="batchmean",
                )
                aux_loss = aux_value_loss + self.auxiliary_beta * kl_loss
                aux_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=1.0)
                self.policy_optimizer.step()

                totals["auxiliary_loss"] += aux_loss.detach().item()
                totals["auxiliary_value_loss"] += aux_value_loss.detach().item()
                totals["auxiliary_kl_loss"] += kl_loss.detach().item()
                steps += 1
                self.aux_update_count += 1
                self._print_probe(
                    "auxiliary_effect",
                    aux_epoch_idx=aux_epoch_idx,
                    mini_batch_idx=mini_batch_idx,
                    aux_value_loss=aux_value_loss.detach().item(),
                    aux_kl_loss=kl_loss.detach().item(),
                    aux_total_loss=aux_loss.detach().item(),
                )
                torch.cuda.empty_cache()
        return {key: value / max(steps, 1) for key, value in totals.items()}

    def get_state_representation(self, global_info):
        messages = [{"role": "user", "content": f"Task: {global_info.task.get('Question', '')}"}]
        for action in global_info.workflow.workflow:
            assistant_msg = f"Agent {action.agent_role} executed {action.action.get('action', '')}"
            param = action.action.get("parameter", "")
            if param:
                assistant_msg += f" with parameter: {str(param)}"
            messages.append({"role": "assistant", "content": assistant_msg})
            result = action.result.get("step_data", "") or action.result.get("answer")
            messages.append({"role": "user", "content": f"Result: {str(result)}"})

        max_turns = 15
        if len(messages) > max_turns:
            messages = [messages[0]] + messages[-(max_turns - 1):]
        state, reward = self.state_representation(messages)
        return state, reward, messages

    def _empty_persona_snapshot_meta(self):
        return {
            "pending_snapshot_episode_count": 0,
            "pending_snapshot_trajectory_count": 0,
            "pending_snapshot_step_count": 0,
        }

    def _snapshot_float(self, value, default=0.0):
        return self._to_float(value, default=default)

    def _snapshot_int(self, value, default=0):
        try:
            return int(round(float(value)))
        except (TypeError, ValueError):
            return int(default)

    def _looks_like_persona_optimizer_trajectory(self, value):
        return (
            isinstance(value, list)
            and bool(value)
            and isinstance(value[0], dict)
            and ("action" in value[0] or "path_id" in value[0] or "task_id" in value[0])
        )

    def _iter_persona_optimizer_trajectories(self, episodes):
        if not isinstance(episodes, list):
            return
        for item in episodes:
            if self._looks_like_persona_optimizer_trajectory(item):
                yield item
            elif isinstance(item, list):
                for trajectory in item:
                    if self._looks_like_persona_optimizer_trajectory(trajectory):
                        yield trajectory

    def _normalize_persona_snapshot_text(self, text, limit=160):
        if text is None:
            return ""
        text = re.sub(r"\s+", " ", str(text)).strip()
        if not text:
            return ""
        return text if len(text) <= limit else text[: max(limit - 3, 0)].rstrip() + "..."

    def _strip_persona_snapshot_prefix(self, text):
        text = self._normalize_persona_snapshot_text(text, limit=400)
        match = re.match(
            r"^(result|answer|final answer)\s*:\s*(.*)$",
            text,
            flags=re.IGNORECASE,
        )
        return self._normalize_persona_snapshot_text(match.group(2), limit=160) if match else self._normalize_persona_snapshot_text(text, limit=160)

    def _extract_persona_evidence_text(self, step):
        if not isinstance(step, dict):
            return ""
        for key in ("compact_result_text", "persona_evidence_text", "result_text", "answer"):
            text = self._strip_persona_snapshot_prefix(step.get(key))
            if text:
                return text
        context = step.get("context_text")
        if isinstance(context, str):
            return self._strip_persona_snapshot_prefix(context)
        if not isinstance(context, list):
            return ""
        fallback_user = ""
        fallback_any = ""
        for message in reversed(context):
            if not isinstance(message, dict):
                continue
            content = self._normalize_persona_snapshot_text(message.get("content"), limit=400)
            if not content:
                continue
            role = str(message.get("role") or "").lower()
            stripped = self._strip_persona_snapshot_prefix(content)
            if content.lower().startswith(("result:", "answer:", "final answer:")) and stripped:
                return stripped
            if role == "user" and stripped:
                fallback_user = stripped
                break
            if not fallback_any and role != "assistant" and " executed " not in content.lower() and stripped:
                fallback_any = stripped
        return fallback_user or fallback_any

    def _sanitize_persona_snapshot_metric_value(self, value, depth=0):
        if isinstance(value, bool):
            return bool(value)
        if isinstance(value, (int, float)):
            number = self._snapshot_float(value)
            return int(round(number)) if isinstance(value, int) and not isinstance(value, bool) else number
        if isinstance(value, str):
            return self._normalize_persona_snapshot_text(value, limit=80)
        if depth >= 2:
            return None
        if isinstance(value, dict):
            result = {}
            for idx, (key, item) in enumerate(value.items()):
                if idx >= 6:
                    break
                compact_key = self._normalize_persona_snapshot_text(key, limit=40)
                compact_value = self._sanitize_persona_snapshot_metric_value(item, depth + 1)
                if compact_key and compact_value not in (None, "", [], {}):
                    result[compact_key] = compact_value
            return result
        if isinstance(value, (list, tuple)):
            result = []
            for item in list(value)[:6]:
                compact_value = self._sanitize_persona_snapshot_metric_value(item, depth + 1)
                if compact_value not in (None, "", [], {}):
                    result.append(compact_value)
            return result
        return self._normalize_persona_snapshot_text(value, limit=80)

    def _sanitize_persona_snapshot_metrics(self, metrics):
        if not isinstance(metrics, dict):
            return {}
        result = {}
        for idx, (key, value) in enumerate(metrics.items()):
            if idx >= 8:
                break
            compact_key = self._normalize_persona_snapshot_text(key, limit=40)
            compact_value = self._sanitize_persona_snapshot_metric_value(value)
            if compact_key and compact_value not in (None, "", [], {}):
                result[compact_key] = compact_value
        return result

    def _build_persona_optimizer_snapshot(self, batch_episodes):
        raw_episode_count = len(batch_episodes) if isinstance(batch_episodes, list) else 0
        raw_trajectories = list(self._iter_persona_optimizer_trajectories(batch_episodes))
        snapshot_episodes = []
        snapshot_step_count = 0
        for trajectory in raw_trajectories:
            snapshot_trajectory = []
            for step in trajectory:
                if not isinstance(step, dict):
                    continue
                is_natural = bool(step.get("is_natural_terminate", False))
                done = bool(step.get("done", False))
                snapshot_step = {
                    "task_id": str(step.get("task_id") or "unknown_task"),
                    "path_id": str(step.get("path_id") or "unknown_path"),
                    "step_idx": self._snapshot_int(step.get("step_idx"), len(snapshot_trajectory)),
                    "action": str(step.get("action") or "Unknown"),
                    "action_index": self._snapshot_int(step.get("action_index"), -1),
                    "reward": self._snapshot_float(step.get("reward")),
                    "final_reward_after_shaping": self._snapshot_float(
                        step.get("final_reward_after_shaping", step.get("reward"))
                    ),
                    "state_quality": self._snapshot_float(step.get("state_quality")),
                    "delta": self._snapshot_float(step.get("delta", step.get("improvement", step.get("progress", 0.0)))),
                    "improvement": self._snapshot_float(step.get("improvement", step.get("delta", step.get("progress", 0.0)))),
                    "progress": self._snapshot_float(step.get("progress", step.get("delta", step.get("improvement", 0.0)))),
                    "local_process_signal": self._snapshot_float(
                        step.get("local_process_signal", step.get("progress_reward", step.get("step_reward", 0.0)))
                    ),
                    "recent_process_mean": self._snapshot_float(
                        step.get("recent_process_mean", step.get("local_process_signal", step.get("progress_reward", step.get("step_reward", 0.0))))
                    ),
                    "is_low_quality_stop": bool(step.get("is_low_quality_stop", False)),
                    "is_natural_terminate": is_natural,
                    "termination_mode": str(step.get("termination_mode") or ("natural" if is_natural else ("forced" if done else ""))),
                    "finalized": bool(step.get("finalized", done)),
                    "done": done,
                    "total_cost": self._snapshot_float(step.get("total_cost")),
                    "total_tokens": self._snapshot_int(step.get("total_tokens")),
                    "metrics": self._sanitize_persona_snapshot_metrics(step.get("metrics")),
                    "compact_result_text": self._extract_persona_evidence_text(step),
                }
                if "raw_reward" in step:
                    snapshot_step["raw_reward"] = self._snapshot_float(
                        step.get("raw_reward"),
                        default=snapshot_step["reward"],
                    )
                snapshot_trajectory.append(snapshot_step)
            if snapshot_trajectory:
                snapshot_episodes.append(snapshot_trajectory)
                snapshot_step_count += len(snapshot_trajectory)
        return snapshot_episodes, {
            "raw_episode_count": raw_episode_count,
            "raw_trajectory_count": len(raw_trajectories),
            "snapshot_trajectory_count": len(snapshot_episodes),
            "snapshot_step_count": snapshot_step_count,
        }

    def _accumulate_persona_snapshots(self, batch_episodes):
        snapshots, meta = self._build_persona_optimizer_snapshot(batch_episodes)
        self.pending_persona_episodes.extend(snapshots)
        self.pending_persona_snapshot_stats["pending_snapshot_episode_count"] += meta.get("raw_episode_count", 0)
        self.pending_persona_snapshot_stats["pending_snapshot_trajectory_count"] += meta.get("snapshot_trajectory_count", 0)
        self.pending_persona_snapshot_stats["pending_snapshot_step_count"] += meta.get("snapshot_step_count", 0)
        return meta

    def _maybe_optimize_personas(self, batch_episodes):
        if not (self.enable_persona_optimization and self.persona_optimizer is not None):
            return
        self._accumulate_persona_snapshots(batch_episodes)
        if self.update_counter % self.optimize_frequency != 0:
            return
        if not self.pending_persona_episodes:
            logger.info("Persona optimizer triggered with no pending snapshots.")
            return
        result = self.persona_optimizer.optimize_from_trajectories(
            self.pending_persona_episodes,
            metadata=dict(self.pending_persona_snapshot_stats),
        )
        if result.get("updated", False):
            logger.info(
                "Persona optimization updated %s. Refreshing embeddings.",
                result.get("updated_personas", []),
            )
            self._refresh_persona_embedding()
        logger.info(
            "Persona optimization finished. updated=%s stats=%s run_record=%s",
            result.get("updated", False),
            result.get("stats", {}),
            result.get("run_record_path"),
        )
        self.pending_persona_episodes = []
        self.pending_persona_snapshot_stats = self._empty_persona_snapshot_meta()

    def update(self):
        if not self.training:
            with self._lock:
                self.trajectory_buffer = {}
                self.finished_episodes = []
                self.entropy_history = []
                self.action_probs_history = []
            return {}

        if len(self.finished_episodes) < self.sample_size:
            return {}

        print("--------UPDATE-------")
        print("Finished Episodes: ", len(self.finished_episodes))
        print("Sample Size: ", self.sample_size)
        self.update_counter += 1
        current_batch = self.finished_episodes[: self.sample_size]
        self._maybe_optimize_personas(current_batch)

        with self._inference_lock:
            batch_data = self._prepare_training_batch(current_batch)
            if batch_data is None:
                return {}
            self.policy_phase_counter += 1
            policy_stats = self.run_policy_phase(batch_data)
            auxiliary_stats = {}
            if (
                self.auxiliary_interval > 0
                and self.policy_phase_counter % self.auxiliary_interval == 0
            ):
                with torch.no_grad():
                    reference_policy_probs = self.policy_network.get_actor_probs(
                        batch_data["states"].to(self.device),
                        batch_data["personas"].to(self.device),
                    ).detach().cpu()
                auxiliary_stats = self.run_auxiliary_phase(
                    batch_data["states"],
                    batch_data["personas"],
                    batch_data["value_targets"],
                    reference_policy_probs,
                )

        with self._lock:
            self.finished_episodes = self.finished_episodes[self.sample_size :]
            self.entropy_history = []
            self.action_probs_history = []
            self.reward_from_rm = []
            self.llm_action_probs_history = []

        result = {
            "policy_loss": policy_stats["policy_loss"],
            "value_loss": policy_stats["value_loss"],
            "entropy": policy_stats["entropy"],
            "prior_kl_loss": policy_stats["prior_kl_loss"],
            "mean_reward": batch_data["returns"].float().mean().item(),
        }
        result.update(auxiliary_stats)
        self._write_canonical_positive_monotonic_online_metrics(
            update_result=result
        )
        return result

    def save_model(self, path=None, tag=None):
        path = self.config["paths"]["checkpoint_path"]
        os.makedirs(path, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"policy_net_{timestamp}" + (f"_{tag}" if tag else "") + ".pt"
        save_path = os.path.join(path, filename)
        checkpoint = {
            "model_state_dict": self.policy_network.state_dict(),
            "value_network_state_dict": self.value_network.state_dict(),
            "optimizer_state_dict": self.policy_optimizer.state_dict(),
            "policy_optimizer_state_dict": self.policy_optimizer.state_dict(),
            "value_optimizer_state_dict": self.value_optimizer.state_dict(),
            "state_dim": self.policy_network.state_dim,
            "persona_dim": self.policy_network.persona_dim,
            "persona_embed_dim": self.policy_network.persona_embed_dim,
            "output_dim": self.policy_network.output_dim,
            "timestamp": timestamp,
            "config": self.config,
            "metadata": {"tag": tag, "version": "1.4_lightweight_ppg_style_slim"},
        }
        try:
            torch.save(checkpoint, save_path)
            print(f"Model saved successfully to {save_path}")
            return save_path
        except Exception as exc:
            print(f"Error saving model: {str(exc)}")
            return None

    def select_agents_by_threshold(self, action_probs, threshold=0.1):
        if (
            self.agent_call_judge_reward_mapping_version
            == VERIFIED_PROGRESS_MAPPING_VERSION
        ):
            count = min(
                self.verified_progress_requested_siblings,
                self.max_path,
            )
            # Requested siblings are trajectory requests, not unique actions.
            # Repeated samples deliberately remain distinct trajectories.
            return sample_requested_siblings(action_probs, count)
        threshold = 2 / self.agent_graph.num
        selected = torch.nonzero(action_probs[0] > threshold).squeeze(1)
        if len(selected) == 0:
            count = min(self.max_path, self.max_num_agents)
            return torch.multinomial(action_probs, count, replacement=False)
        probs = action_probs[0][selected]
        selected = selected[torch.argsort(probs, descending=True)]
        count = min(len(selected), self.max_path, self.max_num_agents)
        return selected[:count].unsqueeze(0)

    def load_model(self, path, strict=True):
        try:
            if not path or not os.path.exists(path):
                return False
            checkpoint = torch.load(path, map_location=self.device)
            if (
                "persona_embed_dim" in checkpoint
                and checkpoint["persona_embed_dim"] != self.policy_network.persona_embed_dim
            ):
                logger.warning("Model dimension mismatch. Skipping load.")
                return False

            load_result = self.policy_network.load_state_dict(
                checkpoint["model_state_dict"],
                strict=False,
            )
            if load_result.missing_keys or load_result.unexpected_keys:
                logger.warning(
                    "Policy checkpoint partial match. missing=%s unexpected=%s",
                    load_result.missing_keys,
                    load_result.unexpected_keys,
                )
            value_state = checkpoint.get("value_network_state_dict")
            if value_state:
                value_load = self.value_network.load_state_dict(value_state, strict=False)
                if value_load.missing_keys or value_load.unexpected_keys:
                    logger.warning(
                        "Value checkpoint partial match. missing=%s unexpected=%s",
                        value_load.missing_keys,
                        value_load.unexpected_keys,
                    )
            policy_optimizer_state = checkpoint.get("policy_optimizer_state_dict") or checkpoint.get("optimizer_state_dict")
            if policy_optimizer_state:
                try:
                    self.policy_optimizer.load_state_dict(policy_optimizer_state)
                except Exception as exc:
                    logger.warning("Skipping policy optimizer state load: %s", exc)
            value_optimizer_state = checkpoint.get("value_optimizer_state_dict")
            if value_optimizer_state:
                try:
                    self.value_optimizer.load_state_dict(value_optimizer_state)
                except Exception as exc:
                    logger.warning("Skipping value optimizer state load: %s", exc)
            if "config" in checkpoint:
                self.config.update({k: v for k, v in checkpoint["config"].items() if k not in self.config})
            return True
        except Exception as exc:
            logger.error("Error loading model: %s", exc)
            return False

    def get_latest_model_path(self):
        try:
            path = self.model_path
            if os.path.exists(path) and os.path.isfile(path):
                return path
            checkpoint_path = self.config["paths"]["checkpoint_path"]
            if not os.path.exists(checkpoint_path):
                return None
            model_files = [f for f in os.listdir(checkpoint_path) if f.endswith(".pt")]
            if not model_files:
                return None
            latest = max(
                model_files,
                key=lambda name: os.path.getctime(os.path.join(checkpoint_path, name)),
            )
            return os.path.join(checkpoint_path, latest)
        except Exception:
            return None
