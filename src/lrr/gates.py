from datetime import datetime, timezone

from .dataset import validate_dataset
from .storage import digest
from .verifier import grade

NAMES = ["infrastructure", "verifier", "rollouts", "activations", "labels",
         "pilot", "probes", "evidence", "reproducibility"]


def gate_path(n):
    return f"gates/G{n}_{NAMES[n]}.json"


def write_gate(store, n, checks, *, artifacts=(), resource=None, status=None):
    checks = {name: {"passed": ok, "expected": expected, "observed": observed}
              for name, (ok, expected, observed) in checks.items()}
    failed = [name for name, check in checks.items() if not check["passed"]]
    status = status or ("FAIL" if failed else "PASS")
    payload = dict(gate_id=f"G{n}", status=status, tests_executed=list(checks), checks=checks,
                   artifact_paths=list(artifacts), failure_reasons=failed, resource_usage=resource or {})
    if store.complete(gate_path(n)):
        old = store.read(gate_path(n))
        if {key: old.get(key) for key in payload} == payload:
            return old
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    store.json(gate_path(n), payload, replace=True)
    return payload


def require(store, *numbers):
    for n in numbers:
        if not store.complete(gate_path(n)) or store.read(gate_path(n))["status"] != "PASS":
            raise RuntimeError(f"G{n} must pass before this stage")


# Human-readable gold, response and expected grade. These fixtures are CPU checks only.
FIXTURES = [
    ("42", r"\boxed{42}", "CORRECT"),
    ("42", r"\boxed{41}", "INCORRECT"),
    (r"\frac{1}{2}", r"\boxed{0.5}", "CORRECT"),
    ("0.25", r"\boxed{\frac{1}{4}}", "CORRECT"),
    (r"\frac{2}{3}", r"\boxed{\frac{4}{6}}", "CORRECT"),
    (r"\frac{2}{3}", r"\boxed{\frac{4}{7}}", "INCORRECT"),
    ("0", r"\boxed{2-2}", "CORRECT"),
    ("-7", r"\boxed{-7}", "CORRECT"),
    ("-7", r"\boxed{7}", "INCORRECT"),
    (r"\sqrt{2}", r"\boxed{\frac{2}{\sqrt{2}}}", "CORRECT"),
    (r"\sqrt{2}", r"\boxed{\sqrt{3}}", "INCORRECT"),
    (r"\sqrt{12}", r"\boxed{2\sqrt{3}}", "CORRECT"),
    ("8", r"\boxed{2^3}", "CORRECT"),
    ("16", r"\boxed{4^2}", "CORRECT"),
    ("x^2-1", r"\boxed{(x-1)(x+1)}", "CORRECT"),
    ("x^2-1", r"\boxed{(x-1)^2}", "INCORRECT"),
    ("2x+2", r"\boxed{2(x+1)}", "CORRECT"),
    ("2x+2", r"\boxed{2(x-1)}", "INCORRECT"),
    (r"\pi/2", r"\boxed{\frac{\pi}{2}}", "CORRECT"),
    (r"\pi/2", r"\boxed{\pi}", "INCORRECT"),
    ("1", r"\boxed{\sin(\pi/2)}", "CORRECT"),
    ("0", r"\boxed{\cos(\pi/2)}", "CORRECT"),
    ("42", "Answer: 42", "CORRECT"),
    ("42", "Final answer is 17.", "INCORRECT"),
    ("42", "42", "CORRECT"),
    ("42", "", "NO_ANSWER"),
    ("42", "There is no way to solve this.", "NO_ANSWER"),
    ("42", r"<think>\boxed{42}", "NO_ANSWER"),
    ("42", r"<think>\boxed{42}</think> no solution given", "NO_ANSWER"),
    ("42", r"<think>\boxed{42}</think>\boxed{17}", "INCORRECT"),
    ("42", r"<think>\boxed{17}</think>\boxed{42}", "CORRECT"),
    ("42", r"First \boxed{17}. Finally \boxed{42}.", "CORRECT"),
    ("42", r"\boxed{}", "NO_ANSWER"),
]


def verify_dataset(config, store):
    rows = store.read("problems.parquet")
    splits = store.read("splits.json")
    validate_dataset(rows, splits)
    manifest = store.read("dataset_manifest.json")
    expected = digest(rows)
    # Parquet loads the same nested values with a potentially different key order.
    dataset_match = expected == manifest["content_sha256"] and manifest["revision"] == config.dataset_revision
    cases = {f"fixture_{i:02d}": (observed == status, status, observed)
             for i, (gold, text, status) in enumerate(FIXTURES, 1)
             for observed in [grade(text, gold, "eos")["verification_status"]]}
    error = grade(r"\boxed{42}", "", "eos")
    truncation = grade(r"\boxed{42}", "42", "length")
    checks = dict(cases, dataset=(dataset_match, manifest, {"content_sha256": expected, "rows": len(rows)}),
                  error_is_missing=(error["verification_status"] == "VERIFIER_ERROR" and error["reward"] is None,
                                    {"verification_status": "VERIFIER_ERROR", "reward": None}, error),
                  truncation=(truncation["verification_status"] == "TRUNCATED" and truncation["reward"] == 0,
                              {"verification_status": "TRUNCATED", "reward": 0}, truncation))
    return write_gate(store, 1, checks, artifacts=["problems.parquet", "splits.json", "dataset_manifest.json"])


def label_fixture():
    from .labels import aggregate

    answers = ["42"] * 3 + ["17"] * 4 + ["9"]
    prefix = dict(prefix_id="fixture", problem_id="fixture", split="train")
    observations = []
    from .verifier import equivalent

    for index, answer in enumerate(answers):
        result = grade(r"\boxed{" + answer + "}", "42", "eos")
        same = equivalent("17", result["extracted_answer"])
        observations.append({**result, "same_answer": same, "continuation_index": index,
                             "outcome_category": "correct" if result["reward"] else "same_incorrect" if same else "different_incorrect"})
    return aggregate(prefix, observations, 8)
