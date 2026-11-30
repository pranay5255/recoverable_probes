import pytest

from lrr.gates import FIXTURES
from lrr.verifier import grade


@pytest.mark.parametrize("gold,text,status", FIXTURES)
def test_fixed_grading_cases(gold, text, status):
    assert grade(text, gold, "eos")["verification_status"] == status


def test_missing_and_truncated_are_distinct():
    assert grade(r"\boxed{42}", "", "eos")["reward"] is None
    result = grade(r"<think>\boxed{42}", "42", "length")
    assert (result["verification_status"], result["reward"]) == ("TRUNCATED", 0)
