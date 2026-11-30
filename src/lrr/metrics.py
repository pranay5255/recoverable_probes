import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

METRICS = ("log_loss", "auroc", "auprc", "brier", "ece", "spearman", "ranking")


def ranking_pairs(rows, successes, counts):
    groups = {}
    for i, row in enumerate(rows):
        key = row["problem_id"], row["checkpoint_type"], row["checkpoint_value"]
        groups.setdefault(key, []).append(i)
    pairs = {}
    for (problem, _, _), indices in groups.items():
        for offset, i in enumerate(indices):
            for j in indices[offset + 1:]:
                direction = successes[i] * counts[j] - successes[j] * counts[i]
                if direction and rows[i]["rollout_id"] != rows[j]["rollout_id"]:
                    pairs.setdefault(problem, []).append((i, j) if direction > 0 else (j, i))
    return {pid: np.asarray(group, dtype=int) for pid, group in pairs.items()}


def binomial_loss(successes, counts, predictions):
    p = np.clip(predictions, 1e-9, 1 - 1e-9)
    return -successes * np.log(p) - (counts - successes) * np.log1p(-p)


def binary_observations(s, n, p, weights):
    return np.r_[np.ones(len(s)), np.zeros(len(s))], np.r_[p, p], np.r_[s * weights, (n-s) * weights]


def calibration(s, n, p, weights):
    bins = np.minimum((p * 10).astype(int), 9)
    denom = np.bincount(bins, weights=n * weights, minlength=10)
    observed = np.bincount(bins, weights=s * weights, minlength=10)
    predicted = np.bincount(bins, weights=n * p * weights, minlength=10)
    return [dict(bin=i, count=float(count), observed=float(observed[i] / count),
                 predicted=float(predicted[i] / count)) for i, count in enumerate(denom) if count]


def score(s, n, p, row_weights=None, pair_values=None, *, correlations=True):
    weights = np.ones(len(n)) if row_weights is None else np.asarray(row_weights)
    if not len(n) or not (weights * n).sum():
        return dict.fromkeys(METRICS)
    y, probability, outcome_weights = binary_observations(s, n, p, weights)
    two_classes = bool((s * weights).sum() and ((n - s) * weights).sum())
    calib = calibration(s, n, p, weights)
    total = float((weights * n).sum())
    indices = weights > 0
    rates = s[indices] / n[indices]
    rho = None
    if correlations and np.ptp(rates) and np.ptp(p[indices]):
        ranks = np.stack((rankdata(rates), rankdata(p[indices])))
        w = weights[indices] / weights[indices].sum()
        centered = ranks - (ranks @ w)[:, None]
        rho = float((w * centered[0] * centered[1]).sum() / np.sqrt((centered ** 2 @ w).prod()))
    return dict(
        log_loss=float(binomial_loss(s, n, p).dot(weights) / total),
        auroc=float(roc_auc_score(y, probability, sample_weight=outcome_weights)) if two_classes else None,
        auprc=float(average_precision_score(y, probability, sample_weight=outcome_weights)) if two_classes else None,
        brier=float((s * (1 - p) ** 2 + (n - s) * p ** 2).dot(weights) / total),
        ece=sum(r["count"] * abs(r["observed"] - r["predicted"]) for r in calib) / total,
        spearman=rho,
        ranking=float(np.mean(pair_values)) if pair_values is not None and len(pair_values) else None,
    )


def ranking_values(pairs, predictions):
    return {pid: np.sign(predictions[group[:, 0]] - predictions[group[:, 1]]) / 2 + 0.5
            for pid, group in pairs.items()}


def metrics(rows, s, n, p):
    pairs = ranking_values(ranking_pairs(rows, s, n), p)
    ids = [row["problem_id"] for row in rows]
    totals = {}
    for pid, count in zip(ids, n, strict=True):
        totals[pid] = totals.get(pid, 0) + count
    pair_flat = np.concatenate(list(pairs.values())) if pairs else None
    return {
        "continuation_weighted": score(s, n, p, pair_values=pair_flat),
        "problem_weighted": score(s, n, p, [1 / totals[pid] for pid in ids],
                                  [value.mean() for value in pairs.values()]),
        "n_problems": len(totals), "ranking_problems": len(pairs),
        "ranking_pairs": sum(map(len, pairs.values())),
    }


def curves(s, n, p):
    y, prob, weights = binary_observations(s, n, p, np.ones(len(n)))
    if not len(n) or s.sum() in (0, n.sum()):
        return {"roc": [], "pr": [], "calibration": calibration(s, n, p, np.ones(len(n)))}
    fpr, tpr, _ = roc_curve(y, prob, sample_weight=weights)
    precision, recall, _ = precision_recall_curve(y, prob, sample_weight=weights)
    return {"roc": [{"x": float(a), "y": float(b)} for a, b in zip(fpr, tpr)],
            "pr": [{"x": float(a), "y": float(b)} for a, b in zip(recall, precision)],
            "calibration": calibration(s, n, p, np.ones(len(n)))}
