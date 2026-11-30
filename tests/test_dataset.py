from lrr.dataset import normalize, split_problems, validate_dataset


def test_problem_split_deterministic_and_disjoint():
    rows = [dict(problem_id=str(i), problem=f"Problem {i}", answer="42",
                 subject=f"Subject {i % 7}", difficulty=i % 5 + 1) for i in range(500)]
    first = split_problems(rows, 42)
    assert first == split_problems(rows, 42)
    membership = {pid: split for split, ids in first.items() for pid in ids}
    for row in rows:
        row["split"] = membership[row["problem_id"]]
    validate_dataset(rows, first)
    assert normalize("x\n +  y") == "x + y"
