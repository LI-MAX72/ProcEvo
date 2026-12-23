import ast
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
POLICY_SOURCE = (
    REPO_ROOT / "inference" / "policy" / "procevo_policy.py"
)

VERIFIED_CANDIDATE = "checklist_verified_progress_credit_v1"
VERIFIED_MAPPING = "verified_progress_credit_v1"
CANONICAL_CANDIDATE = "checklist_canonical_gain_preserving_v1"
CANONICAL_MAPPING = "gain_preserving_edge_credit_v1"


def _load_gate_functions():
    tree = ast.parse(POLICY_SOURCE.read_text(encoding="utf-8"))
    names = {
        "expected_online_candidate_contract",
        "online_candidate_contract_is_valid",
    }
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in definitions} == names
    namespace = {
        "VERIFIED_PROGRESS_CANDIDATE": VERIFIED_CANDIDATE,
        "VERIFIED_PROGRESS_MAPPING_VERSION": VERIFIED_MAPPING,
        "CANONICAL_POSITIVE_MONOTONIC_CANDIDATE": CANONICAL_CANDIDATE,
        "CANONICAL_POSITIVE_MONOTONIC_MAPPING_VERSION": CANONICAL_MAPPING,
    }
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(POLICY_SOURCE), "exec"), namespace)
    return namespace["online_candidate_contract_is_valid"]


def test_verified_progress_candidate_and_mapping_pass_gate():
    gate = _load_gate_functions()

    assert gate(VERIFIED_CANDIDATE, VERIFIED_CANDIDATE, VERIFIED_MAPPING)


def test_legacy_canonical_candidate_and_mapping_still_pass_gate():
    gate = _load_gate_functions()

    assert gate(CANONICAL_CANDIDATE, CANONICAL_CANDIDATE, CANONICAL_MAPPING)


def test_crossed_or_unknown_candidate_contracts_fail_gate():
    gate = _load_gate_functions()

    assert not gate(VERIFIED_CANDIDATE, VERIFIED_CANDIDATE, CANONICAL_MAPPING)
    assert not gate(CANONICAL_CANDIDATE, VERIFIED_CANDIDATE, VERIFIED_MAPPING)
    assert not gate(VERIFIED_CANDIDATE, VERIFIED_CANDIDATE, "unknown_mapping")


def test_startup_validation_and_smoke_gate_share_one_validator():
    source = POLICY_SOURCE.read_text(encoding="utf-8")

    # One definition plus exactly two consumers: startup validation and
    # candidate_resolve_correct in the final smoke summary.
    assert source.count("online_candidate_contract_is_valid(") == 3
