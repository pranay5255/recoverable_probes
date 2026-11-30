from collections import Counter, defaultdict

from .verifier import MISSING


def group_rollouts(rows, expected=4):
    groups = defaultdict(list)
    for row in rows:
        groups[row["problem_id"]].append(row)
    for group in groups.values():
        ids = {r["rollout_id"] for r in group}
        if len(ids) != len(group):
            raise ValueError("Duplicate rollout ID")
        if len({r["split"] for r in group}) != 1 or len(group) > expected:
            raise ValueError("Invalid rollout group")
    return groups


def select(rows, expected=4, smoke=False):
    selections, groups = [], []
    for pid, group in sorted(group_rollouts(rows, expected).items()):
        statuses = Counter(r["verification_status"] for r in group)
        complete = len(group) == expected and not (MISSING & statuses.keys())
        all_failed = complete and all(r["reward"] == 0 for r in group)
        groups.append(dict(problem_id=pid, split=group[0]["split"], complete=complete, all_failed=all_failed,
                           successes=statuses["CORRECT"] if complete else None, statuses=dict(statuses)))
        for row in group:
            incorrect = row["verification_status"] == "INCORRECT"
            # Truncated reasoning can exercise exact prefix handling without entering scientific cohorts.
            eligible = incorrect or (smoke and row["verification_status"] in {"CORRECT", "TRUNCATED", "NO_ANSWER"})
            cohort = "primary" if incorrect and all_failed else "secondary" if incorrect else "smoke" if eligible else None
            selections.append(dict(rollout_id=row["rollout_id"], problem_id=pid, split=row["split"],
                                   cohort=cohort, verification_status=row["verification_status"]))
    return selections, groups
