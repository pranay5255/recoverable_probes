import warnings
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .activations import load_layer
from .config import PROMPT
from .features import CERTAINTY, CHEAP, ENTROPY, LIKELIHOOD, STRUCTURAL
from .gates import write_gate
from .metrics import binomial_loss, metrics, score
from .storage import digest, file_digest
from .telemetry import local_peak_bytes

CS = (0.0001, 0.001, 0.01, 0.1, 1, 10)
VARIANTS = {
    "B0": ([], False, False), "B1": (STRUCTURAL, False, False), "B2": (ENTROPY, False, False),
    "B3": (CERTAINTY, False, False), "B4": (LIKELIHOOD, False, False), "B5": ([], True, False),
    "B6": (CHEAP, False, False), "B7": (CHEAP, True, False), "P1": ([], False, True),
    "P2": (CHEAP, False, True), "P3": (CHEAP, True, True),
}
TARGETS = {
    "recovery": ("recovery_s", "recovery_n", "complete_recovery"),
    "consistency": ("consistency_s", "consistency_n", "complete_consistency"),
}
DECISION = dict(min_problems=20, min_outcome_problems=5, min_ranking_problems=10, min_ranking_pairs=20,
                auroc=0.75, relative_log_loss=0.05, ranking=0.55, ranking_delta=0.02,
                min_bootstrap_fraction=0.95, permutation_median_range=[0.4, 0.6], random_range=[0.35, 0.65])


def analysis_sources():
    source = Path(__file__).resolve().parent
    return {name: file_digest(source / f"{name}.py")
            for name in ("allocation", "bootstrap", "evaluation", "features", "metrics", "probes")}


def arrays(rows, target):
    s, n, _ = TARGETS[target]
    return np.array([r[s] for r in rows], dtype=int), np.array([r[n] for r in rows], dtype=int)


def joined(store, splits=("train", "validation", "test")):
    labels = {r["prefix_id"]: r for split in splits for r in store.read(f"labels/{split}.parquet")}
    return [{**p, **labels[p["prefix_id"]]} for p in store.read("prefix_index.parquet")
            if p["eligibility_status"] == "eligible" and p["prefix_id"] in labels]


def features(store, rows, layer, variant, *, random_seed=None):
    names, question, prefix = VARIANTS[variant]
    chunks = []
    if names:
        chunks.append(np.asarray([[r["features"][name] for name in names] for r in rows], dtype=np.float32))
    names = list(names)
    for include, field, label in [(question, "question_row_index", "question"), (prefix, "activation_row_index", "prefix")]:
        if include:
            matrix = load_layer(store.root, rows, layer, field)
            if random_seed is not None and label == "prefix":
                matrix = np.random.default_rng(random_seed).standard_normal(matrix.shape).astype(np.float32)
                label = "random"
            chunks.append(matrix)
            names.extend(f"{label}_{i}" for i in range(matrix.shape[1]))
    return np.column_stack(chunks) if chunks else np.empty((len(rows), 0), dtype=np.float32), names


def fit(x, successes, counts, c, seed, scaler=None):
    p = float(successes.sum() / counts.sum())
    if not x.shape[1] or p in (0, 1):
        return dict(base_rate=p, scaler=None, classifier=None, converged=(not x.shape[1]), iterations=0)
    if scaler is None:
        scaler = StandardScaler().fit(x)
    centered = scaler.transform(x)
    positive, negative = successes > 0, counts > successes
    y = np.r_[np.ones(positive.sum()), np.zeros(negative.sum())]
    weights = np.r_[successes[positive], (counts - successes)[negative]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=seed)
        classifier.fit(np.concatenate((centered[positive], centered[negative])), y, sample_weight=weights)
    return dict(base_rate=p, scaler=scaler, classifier=classifier,
                converged=not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                iterations=int(classifier.n_iter_[0]))


def predict(model, x):
    if model["classifier"] is None:
        return np.full(len(x), model["base_rate"], dtype=float)
    return model["classifier"].predict_proba(model["scaler"].transform(x))[:, 1]


def optimize(x, valid_x, rows, validation, target, variant, seed):
    s, n = arrays(rows, target)
    vs, vn = arrays(validation, target)
    scaler = StandardScaler().fit(x) if x.shape[1] else None
    diagnostics = []
    best = None
    for c in CS if variant != "B0" else (1,):
        model = fit(x, s, n, c, seed, scaler)
        predictions = predict(model, valid_x)
        loss = float(binomial_loss(vs, vn, predictions).sum() / vn.sum())
        diagnostics.append(dict(C=c, log_loss=loss, converged=model["converged"], iterations=model["iterations"]))
        result = (not model["converged"], loss, c)
        if best is None or result < best[0]:
            best = (result, model, predictions)
    return best[1], best[0][2], best[0][1], diagnostics, best[2]


def persist(store, key, model, names, row):
    path = f"probes/{key}"
    store.save(path + ".joblib", lambda file: joblib.dump(model, file))
    classifier, scaler = model["classifier"], model["scaler"]
    coefficients = classifier.coef_[0] if classifier else np.array([])
    intercept = float(classifier.intercept_[0]) if classifier else 0.0
    scales = scaler.scale_ if scaler else np.array([])
    means = scaler.mean_ if scaler else np.array([])
    original = coefficients / scales if len(scales) else np.array([])

    def save_array(file):
        with file.open("wb") as stream:
            np.savez(stream, coefficients=coefficients, intercept=intercept, scale=scales, mean=means,
                     original_coefficients=original, original_intercept=intercept - original.dot(means),
                     base_rate=model["base_rate"])

    store.save(path + ".npz", save_array)
    store.json(path + ".json", {**row, "feature_names": names, "config_hash": store.config_hash})
    return path + ".joblib"


def fit_controls(store, config, fitted, pieces, chosen):
    controls = []
    for target, alternatives in chosen.items():
        selected = alternatives.get("P3")
        if not selected:
            continue
        item = fitted[selected]
        group = (item["checkpoint_type"], item["checkpoint"])
        train, validation = pieces[target][group]
        x, names = features(store, train, item["layer"], "P3")
        s, n = arrays(train, target)
        rng = np.random.default_rng(config.seed)
        for i in range(20):
            order = rng.permutation(len(train))
            record = fit(x, s[order], n[order], item["C"], config.seed)
            key = f"{target}_perm_{i:02d}"
            path = persist(store, key, record, names, {**item, "control": "permutation", "control_index": i})
            controls.append(dict(key=key, path=path, kind="permutation", target=target, source=selected))
        control_seed = config.seed + 300
        x, names = features(store, train, item["layer"], "P1", random_seed=control_seed)
        record = fit(x, s, n, item["C"], config.seed)
        key = f"{target}_random"
        path = persist(store, key, record, names, {**item, "control": "random_features"})
        controls.append(dict(key=key, path=path, kind="random_features", target=target, source=selected,
                             test_seed=control_seed + 1))
    return controls


def fit_consistency_adjustment(store, config, fitted, chosen, dev):
    selected = chosen.get("recovery", {}).get("P3")
    if not selected:
        return {}
    item = fitted[selected]
    group = f'fixed_{item["checkpoint"]:g}'
    layer = item["layer"]
    keys = [f"{target}_{group}_{variant}_{layer}"
            for target, variant in (("recovery", "B7"), ("recovery", "P3"), ("consistency", "P3"))]
    if not all(key in fitted for key in keys):
        return {}
    train = [r for r in dev if r["split"] == "train" and r["checkpoint_type"] == "fixed"
             and r["checkpoint_value"] == item["checkpoint"] and r["complete_recovery"] and r["complete_consistency"]]
    groups = [r["problem_id"] for r in train]
    folds = min(len(set(groups)), 5)
    if folds < 3:
        return {}
    held_out_scores = np.empty((len(train), 3), dtype=float)
    for i, key in enumerate(keys):
        model = fitted[key]
        x, _ = features(store, train, layer, model["variant"])
        s, n = arrays(train, model["target"])
        for a, b in GroupKFold(n_splits=folds).split(x, groups=groups):
            held_out_scores[b, i] = predict(fit(x[a], s[a], n[a], model["C"], config.seed), x[b])
    s, n = arrays(train, "recovery")
    paths = []
    for name, columns in (("baseline", [0, 2]), ("activation", [1, 2])):
        key = f"consistency_adjusted_{name}"
        model = fit(held_out_scores[:, columns], s, n, 1, config.seed)
        paths.append(persist(store, key, model, ["recovery_probability", "consistency_probability"],
                             {**item, "control": key, "C": 1, "folds": folds, "train_prefixes": len(train)}))
    return {"inputs": keys, "paths": paths, "training": "Out-of-fold scores grouped by training problem"}


def development_pieces(store):
    dataset = store.read("splits.json")
    train_ids, validation_ids, test_ids = [set(dataset[name]) for name in ("train", "validation", "test")]
    if train_ids & test_ids or validation_ids & test_ids or train_ids & validation_ids:
        raise ValueError("Problem split overlap")
    candidates = joined(store, ("train", "validation"))
    if any(r["problem_id"] not in {"train": train_ids, "validation": validation_ids, "test": test_ids}[r["split"]]
           for r in candidates):
        raise ValueError("Prefix split disagrees with frozen dataset split")
    return [r for r in candidates if r["split"] != "test" and r["cohort"] == "primary"]


@threadpool_limits.wrap(limits=2)
def train_probes(config, store):
    if config.profile != "full":
        return pilot_probes(config, store)
    if store.complete("analysis_manifest.json"):
        return store.read("analysis_manifest.json")
    dev = development_pieces(store)
    structure = store.read("model_architecture.json")
    layers = structure["layers"]
    fitted, pieces, chosen = {}, {}, {}
    for target, (_, _, complete) in TARGETS.items():
        strata = defaultdict(list)
        for row in dev:
            if row[complete]:
                strata[row["checkpoint_type"], row["checkpoint_value"]].append(row)
        pieces[target], chosen[target] = {}, {}
        for (kind, checkpoint), population in sorted(strata.items()):
            train, val = ([r for r in population if r["split"] == split] for split in ("train", "validation"))
            if not train or not val:
                continue
            pieces[target][kind, checkpoint] = (train, val)
            print({"target": target, "checkpoint_type": kind, "checkpoint": checkpoint,
                   "train": len(train), "validation": len(val)}, flush=True)
            for variant, (_, question, prefix) in VARIANTS.items():
                for layer in range(layers) if question or prefix else (None,):
                    x, names = features(store, train, layer, variant)
                    vx, _ = features(store, val, layer, variant)
                    model, c, loss, diagnostics, _ = optimize(x, vx, train, val, target, variant, config.seed)
                    key = f"{target}_{kind}_{checkpoint:g}_{variant}_{layer if layer is not None else 'base'}"
                    record = dict(target=target, variant=variant, layer=layer, checkpoint=checkpoint, checkpoint_type=kind,
                                  C=c, validation_log_loss=loss, convergence=model["converged"], diagnostics=diagnostics,
                                  train_prefixes=len(train), train_problems=len({r["problem_id"] for r in train}),
                                  train_observations=int(arrays(train, target)[1].sum()), validation_prefixes=len(val))
                    record["path"] = persist(store, key, model, names, record)
                    fitted[key] = record
                    if kind == "fixed" and model["converged"]:
                        previous = fitted.get(chosen[target].get(variant))
                        if previous is None or loss < previous["validation_log_loss"]:
                            chosen[target][variant] = key
    controls = fit_controls(store, config, fitted, pieces, chosen)
    consistency_adjustment = fit_consistency_adjustment(store, config, fitted, chosen, dev)
    # The held-out stage verifies these hashes and reconstructs the feature columns from the frozen spec.
    artifact_paths = [p for p in store.root.glob("probes/*") if not p.name.endswith(".meta.json")]
    hashes = {p.relative_to(store.root).as_posix(): file_digest(p) for p in sorted(artifact_paths)}
    store.json("analysis_manifest.json", dict(config_hash=store.config_hash, decision_thresholds=DECISION,
               primary="P3 vs B7 at the validation-selected P3 checkpoint and layer",
               selection=chosen, models=fitted, controls=controls, model_artifacts=hashes,
               consistency_adjustment=consistency_adjustment,
               dataset_split_sha256=digest(store.read("splits.json")), lock_sha256=file_digest(Path("uv.lock")),
               analysis_sources=analysis_sources(),
               bootstrap_iterations=config.bootstrap_iterations, prompt=PROMPT,
               dev_problem_ids={split: sorted({r["problem_id"] for r in dev if r["split"] == split})
                                for split in ("train", "validation")}))
    result = store.read("analysis_manifest.json")
    checks = probe_checks(config.seed)
    checks["frozen_development_selection"] = (True, "Training and validation IDs only", result["dev_problem_ids"])
    checks["convergence"] = (all(set(chosen.get(t, {})) == set(VARIANTS) for t in TARGETS),
                             "All 11 variants converged on validation data for both targets",
                             {t: sorted(v) for t, v in chosen.items()})
    write_gate(store, 6, checks, artifacts=["analysis_manifest.json", "probes"],
               resource={"local_peak_bytes": local_peak_bytes()})
    return result


def probe_checks(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2400, 2))
    y = (x[:, 0] - x[:, 1] > 0).astype(int)
    n = np.ones(1200, dtype=int)
    train = fit(x[:1200], y[:1200], n, 1, seed)
    heldout = predict(train, x[1200:])
    separable = score(y[1200:], n, heldout)["auroc"]
    independent = rng.integers(0, 2, size=2400)
    random = fit(x[:1200], independent[:1200], n, 1, seed)
    random_auc = score(independent[1200:], n, predict(random, x[1200:]))["auroc"]
    sx = x[:10]
    successes, counts = np.arange(10) % 4, np.full(10, 4)
    aggregated = fit(sx, successes, counts, 0.1, seed)
    expanded_y = np.concatenate([np.r_[np.ones(s), np.zeros(4-s)] for s in successes])
    expanded = fit(np.repeat(sx, counts, axis=0), expanded_y, np.ones(40), 0.1, seed, aggregated["scaler"])
    error = float(np.max(np.abs(predict(aggregated, sx) - predict(expanded, sx))))
    scale_error = float(np.max(np.abs(train["scaler"].mean_ - x[:1200].mean(axis=0))))
    return {
        "weighted_equals_expanded": (error < 1e-7, "<1e-7 prediction error", error),
        "train_only_scaling": (scale_error < 1e-12, "scaler means equal training means", scale_error),
        "linearly_separable": (separable >= 0.98, "AUROC >= .98", separable),
        "random_label": (0.44 <= random_auc <= 0.56, "AUROC in [.44,.56]", random_auc),
        "finite_probabilities": (bool(np.isfinite(heldout).all() and ((heldout >= 0) & (heldout <= 1)).all()),
                                 "Finite probabilities", len(heldout)),
    }


def pilot_probes(config, store):
    rows = [r for r in joined(store, ("train",)) if r["split"] == "train" and r["cohort"] == "primary"
            and r["checkpoint_type"] == "fixed" and r["checkpoint_value"] == 256 and r["complete_recovery"]]
    groups = [r["problem_id"] for r in rows]
    n_groups = len(set(groups))
    result = []
    if n_groups >= 3:
        s, n = arrays(rows, "recovery")
        layer = store.read("model_architecture.json")["layers"] // 2
        splits = list(GroupKFold(n_splits=min(n_groups, 5)).split(rows, groups=groups))
        for variant in ("B6", "B7", "P1", "P3"):
            x, _ = features(store, rows, layer, variant)
            predictions = np.full(len(rows), np.nan)
            for train, test in splits:
                assert not (set(np.asarray(groups)[train]) & set(np.asarray(groups)[test]))
                predictions[test] = predict(fit(x[train], s[train], n[train], 0.01, config.seed), x[test])
            result.append(dict(variant=variant, checkpoint=256, layer=layer, C=0.01,
                               **metrics(rows, s, n, predictions)))
    store.json("pilot_grouped_cv.json", {"problems": n_groups, "grouped_cv": result,
                                       "exploratory": True, "local_peak_bytes": local_peak_bytes()}, replace=True)
    return result
