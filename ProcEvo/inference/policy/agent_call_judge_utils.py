import json
import math
import re
from collections import Counter


V1_JUDGE_SCHEMA_FIELDS = (
    "necessary",
    "role_aligned",
    "evidence_grounded",
    "new_contribution",
    "termination_safe",
    "verdict",
    "issue_type",
)

V2_JUDGE_SCHEMA_FIELDS = (
    "verdict",
    "necessity",
    "role_aligned",
    "evidence_grounded",
    "outcome_contribution",
    "error_risk",
    "finalization_readiness",
    "issue_type",
    "confidence",
    "rationale",
)

JUDGE_SCHEMA_FIELDS = V1_JUDGE_SCHEMA_FIELDS

RECOGNIZED_JUDGE_FIELDS = set(V1_JUDGE_SCHEMA_FIELDS) | set(V2_JUDGE_SCHEMA_FIELDS) | {
    "grounded",
    "contribution",
    "issue",
    "termination_readiness",
}

V1_ISSUE_TYPES = (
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
)

V2_ISSUE_TYPES = (
    "none",
    "unsupported_claim",
    "contradiction",
    "no_progress",
    "role_mismatch",
    "premature_finalization",
    "unsafe_finalization",
    "format_or_constraint_error",
    "other",
)

ISSUE_TYPES = tuple(dict.fromkeys(V1_ISSUE_TYPES + V2_ISSUE_TYPES))

ERROR_ISSUE_TYPES = (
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

SCHEMA_TEXT = (
    "{\"necessary\": true, \"role_aligned\": true, "
    "\"evidence_grounded\": true, \"new_contribution\": \"good\", "
    "\"termination_safe\": null, \"verdict\": \"neutral\", "
    "\"issue_type\": \"none\"}"
)

ISSUE_TYPE_TEXT = (
    "issue_type in none, role_mismatch, ungrounded, no_contribution, "
    "weak_contribution, unnecessary_call, unsafe_termination, "
    "premature_termination, format_error, unclear."
)

ONLINE_FULL_RUBRIC = (
    "Classify the local agent-call using the schema below. "
    "Fill booleans and labels only. "
    "necessary means reasonable to call now; role_aligned means fits selected role; "
    "evidence_grounded means supported by prior work, Process Card, candidate answers, "
    "tool results, or task constraints; new_contribution is good/weak/none; "
    "termination_safe applies only for final/conclude/terminate or ready_to_terminate=yes; "
    "verdict is good/neutral/bad. "
    f"{ISSUE_TYPE_TEXT} "
    "Return strict JSON only."
)

ONLINE_COMPACT_RUBRIC = (
    "Classify the local agent-call using the schema below. "
    "Fill booleans and labels only. "
    f"{ISSUE_TYPE_TEXT} Return strict JSON only."
)

REPLAY_GUARDRAILS = (
    "You are NOT solving the task. "
    "You are NOT allowed to restate, translate, complete, or generate a programming problem. "
    "Only judge whether the local agent-call was useful and role-aligned. "
    "Return exactly one JSON object and nothing else."
)

REPLAY_SYSTEM_PROMPT = (
    "You are a JSON classifier for one local multi-agent call. "
    "Fill the JSON fields only. Do not solve the task. Do not reason. "
    "No markdown. No explanation."
)


def to_float(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def truncate_text(text, limit):
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    limit = max(int(limit), 0)
    if len(text) <= limit:
        return text
    return text[: max(limit - 3, 0)].rstrip() + "..."


def estimate_tokens_from_text(text):
    return max(1, int(math.ceil(len(str(text or "")) / 4.0)))


def estimate_cost_from_tokens(prompt_tokens, completion_tokens, input_price, output_price):
    return (
        to_float(prompt_tokens, 0.0) / 1000.0 * input_price
        + to_float(completion_tokens, 0.0) / 1000.0 * output_price
    )


def get_step_process_card(step):
    card = step.get("process_card") if isinstance(step, dict) else {}
    return card if isinstance(card, dict) else {}


def format_process_card_for_judge(step):
    card = get_step_process_card(step)
    if not card:
        return "No valid process card."
    return json.dumps(card, ensure_ascii=False)


def get_agent_role_contract(step):
    if not isinstance(step, dict):
        return "Classify whether the output helps downstream collaboration."
    if step.get("role_contract"):
        return str(step.get("role_contract"))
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


def get_task_text_for_agent_call_judge(task, limit=1600):
    limit = max(int(limit), 0)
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


def build_agent_call_judge_prompt(
    task,
    trajectory,
    step,
    *,
    prompt_template=None,
    prompt_nonce=None,
    max_input_chars=1600,
    step_chars=400,
    include_guardrails=False,
    path_length=None,
    is_final_step=None,
):
    trajectory = trajectory if isinstance(trajectory, list) else []
    step = step if isinstance(step, dict) else {}
    path_length = len(trajectory) if path_length is None else path_length
    is_final_step = bool(trajectory and step is trajectory[-1]) if is_final_step is None else bool(is_final_step)
    step_idx = step.get("step_idx")
    if step_idx is None and trajectory:
        try:
            step_idx = trajectory.index(step)
        except ValueError:
            step_idx = None
    process_card_text = format_process_card_for_judge(step)
    if prompt_template:
        # Use literal placeholder replacement only. Do not use str.format here:
        # prompt templates intentionally contain ordinary JSON braces.
        values = {
            "task_text": get_task_text_for_agent_call_judge(task, max_input_chars),
            "step_idx": step_idx,
            "path_length": path_length,
            "is_final_step": is_final_step,
            "policy_action": step.get("action") or "",
            "executed_action_name": step.get("executed_action_name") or "",
            "executed_agent_role": step.get("executed_agent_role") or "",
            "role_contract": get_agent_role_contract(step),
            "process_card": process_card_text,
            "agent_output_text": step.get("agent_output_text")
            or step.get("raw_agent_output_text")
            or "",
            "previous_compact_context": step.get("previous_compact_context")
            or step.get("compact_context")
            or "",
            "candidate_answer": step.get("candidate_answer") or "",
            "final_answer": step.get("final_answer") or "",
            "judge_request_nonce": prompt_nonce or "",
        }
        step_values = {str(key): "" if value is None else value for key, value in step.items()}
        step_values.update(values)
        values = step_values
        prompt = str(prompt_template)
        for key, value in sorted(values.items(), key=lambda item: len(item[0]), reverse=True):
            prompt = prompt.replace("{" + key + "}", str(value))
        return prompt

    full_rubric = ONLINE_FULL_RUBRIC
    compact_rubric = ONLINE_COMPACT_RUBRIC
    if include_guardrails:
        full_rubric = f"{full_rubric}\n{REPLAY_GUARDRAILS}"
        compact_rubric = f"{compact_rubric}\n{REPLAY_GUARDRAILS}"

    task_limit = min(260, max(60, int(max_input_chars) // 8))
    output_limit = min(int(step_chars), 240)
    card_limit = min(360, max(120, int(max_input_chars) // 4))

    def compose(current_task_limit, current_output_limit, current_card_limit, rubric_text):
        task_text = get_task_text_for_agent_call_judge(task, current_task_limit)
        output_text = truncate_text(
            step.get("agent_output_text") or step.get("raw_agent_output_text") or "",
            current_output_limit,
        )
        current_card_text = truncate_text(process_card_text, current_card_limit)
        payload = {
            "task": task_text,
            "policy_action": step.get("action"),
            "executed_agent_role": step.get("executed_agent_role"),
            "executed_action_name": step.get("executed_action_name"),
            "role_contract": get_agent_role_contract(step),
            "process_card": current_card_text,
            "agent_output_text": output_text,
            "path_length": path_length,
            "step_idx": step_idx,
            "is_final_step": is_final_step,
            "raw_reward": to_float(step.get("raw_reward"), default=0.0),
            "delta": to_float(
                step.get("delta", step.get("improvement", step.get("progress", 0.0))),
                default=0.0,
            ),
            "state_quality": to_float(step.get("state_quality"), default=0.0),
        }
        return (
            f"{rubric_text}\nSchema: {SCHEMA_TEXT}\nData: "
            f"{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}"
        )

    prompt = compose(task_limit, output_limit, card_limit, full_rubric)
    max_chars = int(max_input_chars)
    while len(prompt) > max_chars and output_limit > 60:
        output_limit = max(60, int(output_limit * 0.65))
        prompt = compose(task_limit, output_limit, card_limit, full_rubric)
    while len(prompt) > max_chars and task_limit > 60:
        task_limit = max(60, int(task_limit * 0.65))
        prompt = compose(task_limit, output_limit, card_limit, full_rubric)
    while len(prompt) > max_chars and card_limit > 120:
        card_limit = max(120, int(card_limit * 0.65))
        prompt = compose(task_limit, output_limit, card_limit, full_rubric)
    if len(prompt) > max_chars:
        prompt = compose(task_limit, output_limit, card_limit, compact_rubric)
    while len(prompt) > max_chars and (task_limit > 40 or output_limit > 40 or card_limit > 80):
        task_limit = max(40, int(task_limit * 0.75))
        output_limit = max(40, int(output_limit * 0.75))
        card_limit = max(80, int(card_limit * 0.75))
        prompt = compose(task_limit, output_limit, card_limit, compact_rubric)
    return prompt


def eval_record_to_step(record):
    record = record if isinstance(record, dict) else {}
    step = {
        "task_id": record.get("task_id") or record.get("task_hash"),
        "runtime_path_id": record.get("runtime_path_id"),
        "canonical_path_id": record.get("canonical_path_id"),
        "original_path_id": record.get("original_path_id"),
        "lineage_path_id": record.get("lineage_path_id"),
        "step_uid": record.get("step_uid"),
        "step_idx": record.get("step_idx"),
        "action": record.get("policy_action") or record.get("action"),
        "executed_agent_role": record.get("executed_agent_role"),
        "executed_action_name": record.get("executed_action_name"),
        "process_card": record.get("process_card"),
        "process_card_parse_ok": record.get("process_card_parse_ok"),
        "agent_output_text": record.get("agent_output_text"),
        "raw_agent_output_text": record.get("raw_agent_output_text"),
        "cleaned_step_data": record.get("cleaned_step_data"),
    }
    if record.get("role_contract"):
        step["role_contract"] = record.get("role_contract")
    return step


def eval_record_template_values(record, prompt_nonce=None):
    record = record if isinstance(record, dict) else {}
    process_card = record.get("process_card")
    cleaned_step_data = record.get("cleaned_step_data")
    values = dict(record)
    values.update(
        {
            "task_text": record.get("task_text") or "",
            "task_digest": record.get("task_digest") or "",
            "policy_action": record.get("policy_action") or record.get("action") or "",
            "executed_agent_role": record.get("executed_agent_role") or "",
            "executed_action_name": record.get("executed_action_name") or "",
            "role_contract": record.get("role_contract") or "",
            "process_card": (
                json.dumps(process_card, ensure_ascii=False)
                if isinstance(process_card, (dict, list))
                else str(process_card or "")
            ),
            "agent_output_text": record.get("agent_output_text") or "",
            "raw_agent_output_text": record.get("raw_agent_output_text") or "",
            "cleaned_step_data": (
                json.dumps(cleaned_step_data, ensure_ascii=False)
                if isinstance(cleaned_step_data, (dict, list))
                else str(cleaned_step_data or "")
            ),
            "judge_request_nonce": prompt_nonce or "",
        }
    )
    return {str(key): "" if value is None else value for key, value in values.items()}


def build_agent_call_judge_prompt_from_eval_record(
    record,
    *,
    prompt_template=None,
    prompt_nonce=None,
    max_input_chars=1600,
    step_chars=400,
    include_guardrails=False,
):
    if prompt_template:
        # Use literal placeholder replacement only. Do not use str.format here:
        # prompt templates intentionally contain ordinary JSON braces.
        values = eval_record_template_values(record, prompt_nonce=prompt_nonce)
        prompt = str(prompt_template)
        for key, value in sorted(values.items(), key=lambda item: len(item[0]), reverse=True):
            prompt = prompt.replace("{" + key + "}", str(value))
        return prompt
    step = eval_record_to_step(record)
    if record.get("role_contract") and isinstance(step, dict):
        step["role_contract"] = record.get("role_contract")
    task = record.get("task_text") or record.get("task") or ""
    record_path_length = record.get("path_length")
    if record_path_length is None:
        step_idx = record.get("step_idx")
        record_path_length = int(step_idx) + 1 if isinstance(step_idx, int) else 0
    record_is_final_step = record.get("is_final_step")
    if record_is_final_step is None:
        record_is_final_step = False
    trajectory = [step]
    return build_agent_call_judge_prompt(
        task,
        trajectory,
        step,
        max_input_chars=max_input_chars,
        step_chars=step_chars,
        include_guardrails=include_guardrails,
        path_length=record_path_length,
        is_final_step=record_is_final_step,
    )


def normalize_judge_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "y", "1"):
            return True
        if lowered in ("false", "no", "n", "0"):
            return False
    return default


def normalize_nullable_judge_bool(value):
    return normalize_judge_bool(value, None)


def normalize_termination_safe(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("null", "none", "n/a", "na", ""):
            return None
        if lowered in ("true", "yes", "y", "1"):
            return True
        if lowered in ("false", "no", "n", "0"):
            return False
    return None


def first_present(parsed, names, default=None):
    for name in names:
        if name not in parsed:
            continue
        value = parsed.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        return value
    return default


def normalize_label(value, allowed, default):
    label = str(value or "").strip().lower()
    return label if label in allowed else default


def normalize_confidence(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    return max(0.0, min(1.0, confidence))


def extract_single_json_object(raw_content):
    text = "" if raw_content is None else str(raw_content).strip()
    decoder = json.JSONDecoder()
    objects = []
    non_object_values = []
    index = 0
    while index < len(text):
        object_start = text.find("{", index)
        array_start = text.find("[", index)
        starts = [start for start in (object_start, array_start) if start >= 0]
        if not starts:
            break
        start = min(starts)
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        else:
            non_object_values.append(value)
        index = max(end, start + 1)
    if len(objects) == 1 and not non_object_values:
        return objects[0], None
    if len(objects) + len(non_object_values) > 1:
        return None, "Multiple JSON values found in judge response."
    if non_object_values:
        return None, "Parsed JSON is not an object."
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return None, str(exc)
    if isinstance(value, dict):
        return value, None
    return None, "Parsed JSON is not an object."


def judge_schema_version(parsed):
    keys = set(parsed)
    v2_markers = {
        "necessity",
        "outcome_contribution",
        "error_risk",
        "finalization_readiness",
        "termination_readiness",
        "confidence",
        "rationale",
    }
    v1_markers = {"necessary", "new_contribution", "termination_safe"}
    if keys & v2_markers:
        return "v2"
    if keys & v1_markers:
        return "v1"
    return "unknown"


def v1_compatible_contribution(value):
    return {
        "strong": "good",
        "moderate": "good",
        "good": "good",
        "weak": "weak",
        "none": "none",
        "harmful": "none",
    }.get(value, "weak")


def normalize_issue_type(value, parsed):
    parsed = parsed if isinstance(parsed, dict) else {}
    issue_type = str(value or "").strip().lower()
    if issue_type in ISSUE_TYPES:
        return issue_type
    verdict = str(parsed.get("verdict", "neutral")).strip().lower()
    role_aligned = normalize_judge_bool(parsed.get("role_aligned"), False)
    evidence_grounded = normalize_judge_bool(parsed.get("evidence_grounded"), False)
    new_contribution = str(parsed.get("new_contribution", "weak")).strip().lower()
    termination_safe = normalize_termination_safe(parsed.get("termination_safe"))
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


def parse_agent_call_judge_response(raw_content):
    raw_content = "" if raw_content is None else str(raw_content).strip()
    original_content = raw_content
    parsed, parse_error = extract_single_json_object(raw_content)
    parse_ok = isinstance(parsed, dict)
    parsed = parsed if parse_ok else {}
    schema_ok = bool(parse_ok and set(parsed) & RECOGNIZED_JUDGE_FIELDS)
    schema_version = judge_schema_version(parsed) if schema_ok else "unknown"

    verdict = normalize_label(parsed.get("verdict"), {"good", "neutral", "bad"}, "neutral")
    necessity = normalize_nullable_judge_bool(
        first_present(parsed, ("necessity", "necessary"))
    )
    role_aligned = normalize_nullable_judge_bool(parsed.get("role_aligned"))
    evidence_grounded = normalize_nullable_judge_bool(
        first_present(parsed, ("evidence_grounded", "grounded"))
    )
    if schema_version == "v1":
        necessity = False if necessity is None else necessity
        role_aligned = False if role_aligned is None else role_aligned
        evidence_grounded = False if evidence_grounded is None else evidence_grounded
    outcome_contribution = normalize_label(
        first_present(
            parsed,
            ("outcome_contribution", "new_contribution", "contribution"),
        ),
        {"strong", "moderate", "good", "weak", "none", "harmful"},
        "weak",
    )
    new_contribution = v1_compatible_contribution(outcome_contribution)
    error_risk = normalize_label(
        parsed.get("error_risk"),
        {"none", "minor", "major"},
        "minor" if schema_version == "v2" else "none",
    )
    finalization_readiness = normalize_label(
        first_present(parsed, ("finalization_readiness", "termination_readiness")),
        {"ready", "not_ready", "not_applicable"},
        "",
    )
    termination_safe = normalize_termination_safe(parsed.get("termination_safe"))
    if not finalization_readiness:
        finalization_readiness = {
            True: "ready",
            False: "not_ready",
            None: "not_applicable",
        }[termination_safe]
    elif "termination_safe" not in parsed:
        termination_safe = {
            "ready": True,
            "not_ready": False,
            "not_applicable": None,
        }[finalization_readiness]
    raw_issue_type = first_present(parsed, ("issue_type", "issue"))
    if schema_version == "v1":
        issue_type = normalize_issue_type(raw_issue_type, parsed)
    else:
        issue_type = normalize_label(
            raw_issue_type,
            set(ISSUE_TYPES) | set(ERROR_ISSUE_TYPES),
            "none",
        )
    confidence = normalize_confidence(parsed.get("confidence"))
    rationale = truncate_text(first_present(parsed, ("rationale", "reason"), ""), 240)
    return {
        "schema_version": schema_version,
        "judge_schema_version": schema_version,
        "necessity": necessity,
        "necessary": necessity,
        "role_aligned": role_aligned,
        "evidence_grounded": evidence_grounded,
        "grounded": evidence_grounded,
        "outcome_contribution": outcome_contribution,
        "new_contribution": new_contribution,
        "error_risk": error_risk,
        "finalization_readiness": finalization_readiness,
        "termination_readiness": finalization_readiness,
        "termination_safe": termination_safe,
        "verdict": verdict,
        "issue_type": issue_type,
        "issue": issue_type,
        "confidence": confidence,
        "rationale": rationale,
        "reason": "",
        "parse_error": parse_error,
        "_parse_ok": parse_ok,
        "_schema_ok": schema_ok,
        "_parse_error": parse_error,
        "_original_content": original_content,
        "_parsed_json": parsed if parse_ok else None,
    }


def looks_like_json_object_text(text):
    text = str(text or "").lstrip()
    return bool(text.startswith("{"))


def is_provider_wrong_content(raw_content, response_format):
    if str(response_format or "").lower() != "json_object":
        return False
    text = str(raw_content or "").strip()
    if not text or looks_like_json_object_text(text):
        return False
    lowered = text.lower()
    wrong_prefixes = (
        "# ",
        "##",
        "```",
        "题目描述",
        "给定一个",
        "解题思路",
        "两数之和",
    )
    return any(lowered.startswith(prefix.lower()) for prefix in wrong_prefixes)


def prepare_agent_call_judge_request_kwargs(request_kwargs, model_name=None):
    request_kwargs = dict(request_kwargs)
    request_kwargs["response_format"] = {"type": "json_object"}
    return request_kwargs, None, "json_object"


def agent_call_judge_error_issue_type(error_type):
    if error_type in ERROR_ISSUE_TYPES:
        return error_type
    return "judge_error"


def counter_dict(values):
    return dict(Counter(str(value) for value in values if value is not None))


def percentile(values, q):
    values = sorted(float(value) for value in values if value is not None)
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * q
    lower = int(math.floor(pos))
    upper = int(math.ceil(pos))
    if lower == upper:
        return values[lower]
    weight = pos - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def timing_summary(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "max": max(values),
    }
