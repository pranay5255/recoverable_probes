from lrr.gates import label_fixture
from lrr.labels import aggregate


def test_joint_labels():
    fixture = label_fixture()
    assert (fixture["recoverability"], fixture["prefix_consistency"]) == (0.375, 0.5)
    assert all(not (a and b) for a, b in zip(fixture["recovery_outcomes"], fixture["consistency_outcomes"]))


def test_missing_outcomes_do_not_count_as_failures():
    p = dict(prefix_id="fixture", problem_id="fixture", split="train")
    missing = dict(reward=None, same_answer=None, continuation_index=1, outcome_category=None)
    correct = dict(reward=1, same_answer=False, continuation_index=0, outcome_category="correct")
    result = aggregate(p, [correct, missing], 2)
    assert (result["received"], result["recovery_n"], result["recoverability"], result["complete_recovery"]) == (2, 1, 1, False)
