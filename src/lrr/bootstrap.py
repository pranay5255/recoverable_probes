import numpy as np
from scipy.stats import spearmanr

from .metrics import METRICS, ranking_pairs, ranking_values, score


def percentile(values):
    clean = [v for v in values if v is not None and np.isfinite(v)]
    return {"interval": [float(x) for x in np.percentile(clean, [2.5, 97.5])] if clean else None,
            "valid_iterations": len(clean)}


def paired(rows, s, n, probe, baseline, *, seed, iterations):
    groups = sorted({r["problem_id"] for r in rows})
    if not groups:
        return {}
    pos = {pid: i for i, pid in enumerate(groups)}
    mapping = np.array([pos[r["problem_id"]] for r in rows])
    pairs = ranking_pairs(rows, s, n)
    scores = [ranking_values(pairs, predictions) for predictions in (probe, baseline)]
    results = {key: {name: [] for name in METRICS} for key in ("probe", "baseline", "paired_delta")}
    relative = []
    random = np.random.default_rng(seed)
    for _ in range(iterations):
        multiplicity = random.multinomial(len(groups), np.full(len(groups), 1 / len(groups)))
        values = []
        for name, p, rankings in zip(("probe", "baseline"), (probe, baseline), scores, strict=True):
            indices = np.repeat(np.arange(len(rows)), multiplicity[mapping])
            sampled_ranks = [np.tile(ranks, multiplicity[pos[pid]]) for pid, ranks in rankings.items()
                             if multiplicity[pos[pid]]]
            result = score(s[indices], n[indices], p[indices],
                           pair_values=np.concatenate(sampled_ranks) if sampled_ranks else None)
            for key in METRICS:
                results[name][key].append(result[key])
            values.append(result)
        a, b = values
        for metric in METRICS:
            diff = None if a[metric] is None or b[metric] is None else a[metric] - b[metric]
            if metric in ("log_loss", "brier", "ece") and diff is not None:
                diff = -diff
            results["paired_delta"][metric].append(diff)
        relative.append((b["log_loss"] - a["log_loss"]) / b["log_loss"] if b["log_loss"] else None)
    results["paired_delta"]["relative_log_loss"] = relative
    return {name: {key: percentile(vals) for key, vals in data.items()} for name, data in results.items()}


def reliability(rows, seed, iterations):
    rows = [r for r in rows if r["complete"]]
    groups = {}
    for row in rows:
        groups.setdefault(row["problem_id"], []).append(row)
    if not groups:
        return {}

    def statistics(items):
        out = {}
        for name in ("recovery", "consistency"):
            a = np.array([r[f"{name}_8"] for r in items])
            b = np.array([r[f"{name}_32"] for r in items])
            out[f"{name}_spearman"] = float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None
            out[f"{name}_mean_absolute_delta"] = float(np.abs(a - b).mean())
        zero = [r for r in items if r["recovery_8"] == 0]
        out["zero_then_recovered"] = sum(r["recovery_32"] > 0 for r in zero) / len(zero) if zero else None
        return out

    observed = statistics(rows)
    samples = {name: [] for name in observed}
    rng = np.random.default_rng(seed)
    ids = sorted(groups)
    for _ in range(iterations):
        for name, value in statistics([r for pid in rng.choice(ids, size=len(ids)) for r in groups[pid]]).items():
            samples[name].append(value)
    return {"prefixes": len(rows), "problems": len(ids), "observed": observed,
            "bootstrap": {name: percentile(values) for name, values in samples.items()}}
