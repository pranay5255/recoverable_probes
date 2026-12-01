from collections import Counter
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from jinja2 import BaseLoader, Environment, select_autoescape
from markdown_it import MarkdownIt

from .bootstrap import reliability as reliability_summary
from .cohorts import select
from .evaluation import reliability_data
from .gates import gate_path, write_gate
from .metrics import metrics
from .pilot import budget_pairs, matched_cohort_counts, records
from .storage import file_digest
from .telemetry import local_peak_bytes, packages

PRIMARY_FIGURES = (
    "trajectory_length", "recoverability", "consistency", "joint_outcomes", "continuation_composition",
    "reliability", "within_problem_variance", "recovery_auroc", "recovery_log_loss",
    "consistency_auroc", "consistency_log_loss", "layers", "paired_comparison", "precision_recall", "roc",
    "calibration", "ranking", "regularization",
)


def table(rows):
    if not rows:
        return "No observations available."
    names = list(rows[0])

    def format_value(value):
        if value is None or pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.5g}"
        return str(value).replace("|", r"\|").replace("\n", " ")

    return "\n".join([
        "| " + " | ".join(names) + " |",
        "| " + " | ".join(["---"] * len(names)) + " |",
        *["| " + " | ".join(format_value(row.get(key)) for key in names) + " |" for row in rows],
    ])


def csv(store, name, rows):
    frame = pd.DataFrame(rows)
    store.save(f"plot_data/{name}.csv", lambda p: frame.to_csv(p, index=False), replace=True)
    return frame


def figure(store, name, frame, draw):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    if frame.empty:
        ax.text(0.5, 0.5, "No eligible observations", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
    else:
        draw(ax, frame)
    store.save(f"figures/{name}.png", lambda path: fig.savefig(path, format="png", dpi=140), replace=True)
    plt.close(fig)
    return not frame.empty


def plot_prefixes(store, rows):
    frame = csv(store, "prefix_outcomes", [{key: r[key] for key in ("prefix_id", "problem_id", "split", "checkpoint_value",
                "cohort", "recoverability", "prefix_consistency")} for r in rows])
    plots = {}
    for name, xlabel in (("recoverability", "recoverability"), ("consistency", "prefix_consistency")):
        data = frame.dropna(subset=[xlabel]) if not frame.empty else frame
        plots[name] = figure(store, name, data, lambda ax, d: sns.histplot(
            data=d, x=xlabel, hue="checkpoint_value", bins=np.linspace(0, 1, 10), element="step", ax=ax))
    both = frame.dropna(subset=["recoverability", "prefix_consistency"]) if not frame.empty else frame
    plots["joint_outcomes"] = figure(store, "joint_outcomes", both, lambda ax, d: sns.scatterplot(
        data=d, x="recoverability", y="prefix_consistency", hue="checkpoint_value", alpha=0.5, ax=ax))
    rows_by_checkpoint = Counter((r["checkpoint_value"], category or "missing")
                                 for r in rows for category in r["outcome_categories"])
    comp = csv(store, "continuation_composition", [{"checkpoint": c, "outcome": category, "count": count}
                                                   for (c, category), count in sorted(rows_by_checkpoint.items())])
    plots["continuation_composition"] = figure(store, "continuation_composition", comp, lambda ax, d: sns.barplot(
        data=d, x="checkpoint", y="count", hue="outcome", ax=ax))
    var = (frame.groupby(["problem_id", "checkpoint_value"])["recoverability"].var().dropna()
           .rename("variance").reset_index() if not frame.empty else frame)
    csv(store, "within_problem_variance", var)
    plots["within_problem_variance"] = figure(store, "within_problem_variance", var, lambda ax, d: sns.boxplot(
        data=d, x="checkpoint_value", y="variance", ax=ax))
    data = csv(store, "reliability", reliability_data(store))
    data = data[data["complete"]] if not data.empty else data

    def draw(ax, d):
        ax.scatter(d["recovery_8"], d["recovery_32"], alpha=0.6, label="Recoverability")
        ax.scatter(d["consistency_8"], d["consistency_32"], alpha=0.6, label="Consistency")
        ax.plot([0, 1], [0, 1], color="grey", lw=1)
        ax.set(xlabel="K = 8", ylabel="K = 32")
        ax.legend()

    plots["reliability"] = figure(store, "reliability", data, draw)
    return plots, both


def plot_probes(store, evaluation, model_metrics):
    rows = [{**{k: r[k] for k in ("cohort", "target", "variant", "checkpoint_type", "checkpoint", "layer", "key", "chosen")},
             **r["continuation_weighted"]} for r in model_metrics]
    frame = csv(store, "metrics", rows)
    plots = {}
    heat = frame[(frame["cohort"] == "primary") & (frame["variant"] == "P3")
                 & (frame["checkpoint_type"] == "fixed")] if not frame.empty else frame
    for target in ("recovery", "consistency"):
        for metric in ("auroc", "log_loss"):
            name = f"{target}_{metric}"
            data = heat[heat["target"] == target].dropna(subset=[metric]) if not heat.empty else heat
            plots[name] = figure(store, name, data, lambda ax, d: sns.heatmap(
                d.pivot(index="layer", columns="checkpoint", values=metric), ax=ax, cbar_kws={"label": metric}))
    plots["layers"] = figure(store, "layers", heat, lambda ax, d: sns.lineplot(
        data=d, x="layer", y="auroc", hue="target", style="checkpoint", ax=ax))
    selected = frame[(frame["cohort"] == "primary") & frame["chosen"]] if not frame.empty else frame
    ranking = selected.dropna(subset=["ranking"]) if not selected.empty else selected
    plots["ranking"] = figure(store, "ranking", ranking, lambda ax, d: sns.barplot(
        data=d, x="variant", y="ranking", hue="target", ax=ax))
    ci_rows = []
    for target, result in evaluation.get("comparisons", {}).items():
        for which in ("baseline", "probe"):
            interval = result["bootstrap"][which]["log_loss"]["interval"]
            if interval:
                ci_rows.append(dict(target=target, series=which, log_loss=result[which]["log_loss"],
                                    lower=interval[0], upper=interval[1]))
    ci = csv(store, "paired_comparison", ci_rows)

    def ci_draw(ax, data):
        for i, row in enumerate(data.to_dict("records")):
            ax.plot([row["lower"], row["upper"]], [i, i], lw=2)
            ax.scatter(row["log_loss"], i)
        ax.set_yticks(range(len(data)), data["target"] + " " + data["series"])
        ax.set_xlabel("Held-out log loss and problem-clustered 95% interval")

    plots["paired_comparison"] = figure(store, "paired_comparison", ci, ci_draw)
    curves = csv(store, "curves", store.read("curve_data.parquet") if store.complete("curve_data.parquet") else [])
    for name, key in (("precision_recall", "pr"), ("roc", "roc"), ("calibration", "calibration")):
        subset = curves[(curves["curve"] == key) & curves["variant"].isin(["B7", "P1", "P3"])] if not curves.empty else curves

        def draw(ax, data):
            x, y = ("predicted", "observed") if key == "calibration" else ("x", "y")
            if key != "pr":
                ax.plot([0, 1], [0, 1], color="grey", ls="--")
            sns.lineplot(data=data, x=x, y=y, hue="variant", style="target", estimator=None, sort=False, ax=ax)
            ax.set(xlabel={"pr": "Recall", "roc": "False positive rate", "calibration": "Predicted probability"}[key],
                   ylabel={"pr": "Precision", "roc": "True positive rate", "calibration": "Observed rate"}[key])

        plots[name] = figure(store, name, subset, draw)
    probes = store.read("analysis_manifest.json")["models"] if store.complete("analysis_manifest.json") else {}
    diagnostics = csv(store, "regularization", [{"key": key, "variant": p["variant"], "target": p["target"], **d}
                                                for key, p in probes.items() for d in p["diagnostics"]])
    primary_diagnostics = diagnostics[diagnostics["variant"].isin(["P1", "P3", "B7"])] if not diagnostics.empty else diagnostics
    plots["regularization"] = figure(store, "regularization", primary_diagnostics, lambda ax, d: (
        sns.lineplot(data=d, x="C", y="log_loss", hue="variant", style="converged", ax=ax), ax.set_xscale("log")
    ))
    return plots, selected


def qualitative(store, problems, rollouts):
    if not store.complete("qualitative_candidates.parquet"):
        return "No held-out trajectories have been evaluated."
    candidates = sorted(store.read("qualitative_candidates.parquet"), key=lambda r: r["prefix_id"])
    entropy_midpoint = np.median([r["entropy"] for r in candidates]) if candidates else 0
    cases = {
        "High recovery and low consistency": lambda r: r["recovery"] >= 0.5 and r["consistency"] is not None and r["consistency"] <= 0.25,
        "Low recovery and high consistency": lambda r: r["recovery"] <= 0.125 and r["consistency"] is not None and r["consistency"] >= 0.5,
        "Low recovery and low consistency": lambda r: r["recovery"] <= 0.125 and r["consistency"] is not None and r["consistency"] <= 0.25,
        "Confident prediction followed by no recovery": lambda r: r["recovery_prediction"] >= 0.5 and r["recovery"] == 0,
        "Recovery underestimated": lambda r: r["recovery"] - r["recovery_prediction"] >= 0.25,
        "Entropy and activation probe disagree": lambda r: (r["entropy"] <= entropy_midpoint) != (r["recovery_prediction"] >= 0.5),
    }
    lines = []
    for category, eligible in cases.items():
        lines.append(f"### {category}")
        row = next((r for r in candidates if eligible(r)), None)
        if row is None:
            lines.append("No held-out example met the predefined criterion.")
            continue
        lines.append(f'Checkpoint {row["checkpoint"]:g} · outcome sequence {", ".join(str(v) for v in row["outcomes"])}')
        lines.append(table([{k: row[k] for k in ("recovery", "consistency", "recovery_prediction", "consistency_prediction",
                                                 "entropy", "self_certainty", "baseline_prediction")}]))
        full = "Problem\n" + problems[row["problem_id"]]["problem"] + "\n\nOriginal trajectory\n" + rollouts[row["rollout_id"]]["generated_text"]
        lines.append("<details><summary>Problem and original trajectory</summary><pre>" + escape(full) + "</pre></details>")
    return "\n\n".join(lines)


def recompute_metrics(store, model_metrics):
    prefix = {r["prefix_id"]: r for r in store.read("prefix_index.parquet")}
    labels = {r["prefix_id"]: r for r in store.read("labels.parquet")}
    grouped = {}
    for row in store.read("predictions.parquet"):
        key = row["key"], row["cohort"]
        grouped.setdefault(key, []).append(row)
    if not model_metrics or len(grouped) != len(model_metrics):
        return False
    for entry in model_metrics:
        rows = grouped[entry["key"], entry["cohort"]]
        target = "recovery" if entry["target"] == "recovery" else "consistency"
        s = np.array([labels[r["prefix_id"]][f"{target}_s"] for r in rows])
        n = np.array([labels[r["prefix_id"]][f"{target}_n"] for r in rows])
        p = np.array([r["probability"] for r in rows])
        if not np.array_equal(s, [r["successes"] for r in rows]) or not np.array_equal(n, [r["observations"] for r in rows]):
            return False
        scored = metrics([prefix[r["prefix_id"]] for r in rows], s, n, p)
        for weighting in ("continuation_weighted", "problem_weighted"):
            for metric, value in scored[weighting].items():
                expected = entry[weighting][metric]
                if (value is None) != (expected is None) or (value is not None and not np.isclose(value, expected)):
                    return False
    return True


def images(names):
    return "\n\n".join(f"![{name.replace('_', ' ').capitalize()}](figures/{name}.png)" for name in names)


def report(config, store):
    evaluation = store.read("evaluation.json") if store.complete("evaluation.json") else {}
    dataset = store.read("dataset_manifest.json")
    arch = store.read("model_architecture.json") if store.complete("model_architecture.json") else {}
    problems = {r["problem_id"]: r for r in store.read("problems.parquet")}
    rollouts = {r["rollout_id"]: r for r in store.shards("rollouts")}
    if store.complete("groups.parquet") and store.complete("cohort.parquet"):
        groups, cohort_rows = store.read("groups.parquet"), store.read("cohort.parquet")
    else:
        cohort_rows, groups = select(rollouts.values(), config.rollouts, smoke=config.profile == "smoke")
    model_metrics = store.read("metrics.parquet") if store.complete("metrics.parquet") else []
    roll = csv(store, "rollouts", [{**{k: r[k] for k in ("split", "problem_id", "reward", "verification_status",
                                                         "generated_token_count")},
                                    **{k: problems[r["problem_id"]][k] for k in ("subject", "difficulty")}}
                                   for r in rollouts.values()])
    figure(store, "trajectory_length", roll, lambda ax, d: sns.histplot(data=d, x="generated_token_count", ax=ax))
    acc = (roll.groupby(["subject", "difficulty"], as_index=False, dropna=False)["reward"].agg(["count", "mean"])
           .reset_index(drop=True).to_dict("records") if not roll.empty else [])
    prefixes = store.read("prefix_index.parquet") if store.complete("prefix_index.parquet") else []
    by_id = {r["prefix_id"]: r for r in prefixes}
    label_rows = store.read("labels.parquet") if store.complete("labels.parquet") else []
    primary_labels = [{**r, **by_id[r["prefix_id"]]} for r in label_rows
                      if by_id[r["prefix_id"]]["cohort"] == "primary" and by_id[r["prefix_id"]]["checkpoint_type"] == "fixed"]
    plots, paired_labels = plot_prefixes(store, primary_labels)
    plots["trajectory_length"] = not roll.empty
    probe_plots, selected = plot_probes(store, evaluation, model_metrics)
    plots.update(probe_plots)
    manifest = store.read("analysis_manifest.json") if store.complete("analysis_manifest.json") else {}
    telemetry = records(store)
    gpu_hours = sum(r["wall_seconds"] for r in telemetry) / 3600
    storage = sum(p.stat().st_size for p in store.root.rglob("*")
                  if p.is_file() and p.name.startswith("shard_") and not p.name.endswith(".meta.json"))
    estimated = sum(r["estimated_usd"] for r in telemetry)
    local_peak = max(local_peak_bytes(), evaluation.get("local_peak_bytes", 0))
    decision = evaluation.get("decision", "INCONCLUSIVE")
    variants = selected[["target", "variant", "checkpoint", "layer", "log_loss", "auroc", "auprc", "brier", "ranking"]].to_dict("records") if not selected.empty else []
    comparisons = []
    for target, item in evaluation.get("comparisons", {}).items():
        for baseline, comparison in [("B7", item), ("B6", item.get("matched_b6")),
                                     (item.get("strongest_relevant_baseline"), item.get("matched_strongest"))]:
            if comparison is None:
                continue
            boot = comparison["bootstrap"]["paired_delta"]
            comparisons.append(dict(target=target, baseline=baseline, probe_log_loss=comparison["probe"]["log_loss"],
                                    baseline_log_loss=comparison["baseline"]["log_loss"],
                                    relative_log_loss_ci=str(boot["relative_log_loss"]["interval"]),
                                    ranking_delta_ci=str(boot["ranking"]["interval"])))
    weights = [{k: r[k] for k in ("target", "variant", "cohort", "checkpoint", "layer")} | r["problem_weighted"]
               for r in model_metrics if r["chosen"]]
    checks = [{"gate": f"G{n}", "status": store.read(gate_path(n))["status"] if store.complete(gate_path(n)) else "PENDING"}
              for n in range(8)]
    joint = []
    if not paired_labels.empty:
        r, c = paired_labels["recoverability"], paired_labels["prefix_consistency"]
        joint = [dict(prefixes=len(r), spearman=r.corr(c, method="spearman") if r.nunique() > 1 and c.nunique() > 1 else None,
                      high_consistency_low_recovery=float(((c >= .5) & (r <= .125)).mean()),
                      low_consistency_low_recovery=float(((c <= .25) & (r <= .125)).mean()),
                      low_consistency_high_recovery=float(((c <= .25) & (r >= .5)).mean()))]
    layers = []
    for target, chosen in manifest.get("selection", {}).items():
        if "P3" in chosen:
            m = manifest["models"][chosen["P3"]]
            layers.append(dict(target=target, layer=m["layer"], checkpoint=m["checkpoint"], validation_log_loss=m["validation_log_loss"]))
    resources = [{"gpu_hours": gpu_hours, "est_gpu_usd": estimated,
                  "peak_cuda_allocated_bytes": max((r["peak_allocated"] for r in telemetry), default=0),
                  "peak_cuda_reserved_bytes": max((r["peak_reserved"] for r in telemetry), default=0),
                  "local_peak_bytes": local_peak, "storage_bytes": storage}]
    stages = [dict(stage=stage, generated_tokens=sum(r["generated_tokens"] for r in telemetry if r["stage"] == stage),
                   prefill_tokens=sum(r["prefill_tokens"] for r in telemetry if r["stage"] == stage),
                   seconds=sum(r["wall_seconds"] for r in telemetry if r["stage"] == stage))
              for stage in sorted({r["stage"] for r in telemetry})]
    actual = store.read("billed_cost.json") if store.complete("billed_cost.json") else None
    support = evaluation.get("support", {})
    status_counts = Counter(r["verification_status"] for r in rollouts.values())
    cohort_exclusions = Counter(r["verification_status"] for r in cohort_rows if r["cohort"] is None)
    group_counts = Counter(g["successes"] if g["complete"] else "incomplete" for g in groups)
    prefix_counts = Counter((r["checkpoint_type"], r["checkpoint_value"], r["eligibility_status"], r["cohort"])
                            for r in prefixes)
    runtime_versions = packages(["modal", "numpy", "scipy", "scikit-learn", "datasets", "math-verify", "pyarrow"])
    if store.complete("qualification.json"):
        runtime_versions.update(store.read("qualification.json")["packages"])
    elif store.complete("gpu_infrastructure.json"):
        runtime_versions.update(store.read("gpu_infrastructure.json")["packages"])
    pilot = store.read("pilot_summary.json") if store.complete("pilot_summary.json") else {}
    grouped_pilot = store.read("pilot_grouped_cv.json") if store.complete("pilot_grouped_cv.json") else {}
    pilot_cv = [{**{k: r[k] for k in ("variant", "layer", "checkpoint")}, **r["continuation_weighted"]}
                for r in grouped_pilot.get("grouped_cv", [])]
    pilot_gate = store.read(gate_path(5)) if store.complete(gate_path(5)) else {}
    pilot_failures = [{"criterion": name.replace("_", " "), "expected": str(item["expected"]),
                       "observed": str(item["observed"])} for name, item in pilot_gate.get("checks", {}).items()
                      if not item["passed"]]
    budget_comparison = ""
    if store.complete("calibration_comparison.json"):
        comparison = store.read("calibration_comparison.json")
        budget_comparison = (
            "\n\n### Capped development comparison\n\n"
            f"{comparison['paired_rollouts']} rollout pairs share their problem, prompt, and seed. "
            f"{comparison['matching_thinking_prefixes']} pairs generated identical thinking tokens up to their shared cutoff. "
            f"Selected run {comparison['selected_run'] or 'none'}.\n\n"
            + table(comparison["arms"])
        )
    if store.complete("development_truncation_evidence.json"):
        evidence = store.read("development_truncation_evidence.json")
        pairs = budget_pairs(config, store, rollouts.values())
        csv(store, "development_budget_pairs", pairs)
        transitions = Counter((row["baseline_status"], row["longer_status"]) for row in pairs)
        budget_comparison = (
            "\n\n### Development token-budget comparison\n\n"
            f"{len(pairs)} of {evidence['planned_earlier_rollouts']} planned rollout pairs have completed shards for both budgets. "
            f"Pairs share the training problem, prompt, rollout index, and seed. "
            f"These observations compare {evidence['earlier_budget']} and {evidence['comparison_budget']} token caps. "
            f"The longer-budget rollout reproduced the entire earlier token sequence in "
            f"{sum(row['baseline_tokens_reproduced'] for row in pairs)} of {len(pairs)} pairs.\n\n"
            + table([dict(earlier_status=a, longer_status=b, paired_rollouts=n) for (a, b), n in sorted(transitions.items())])
            + "\n\nMatched cohort counts use problems with all four verified outcomes at both budgets.\n\n"
            + table(matched_cohort_counts(pairs, config.rollouts))
        )
    reliability_results = evaluation.get("reliability")
    if reliability_results is None:
        reliability_results = reliability_summary(reliability_data(store), config.seed, config.bootstrap_iterations)
    sections = [
        "# LRR-001 · Latent reasoning recoverability",
        f"**Decision · {decision}**  \nRun `{store.run_id}` · profile `{config.profile}`",
        "## A. Experimental setup\n\n"
        "H1 tests linear decodability. H2 tests incremental prediction beyond entropy, self-certainty, and problem-level features. "
        "H3 tests within-problem discrimination. H4 tests variation by layer and reasoning depth.\n\n"
        f"Model `{config.model}` at `{config.model_revision}`. Dataset `{config.dataset}` at `{dataset['revision']}`. "
        f"Split sizes {dataset['sizes']}. Runtime dependencies {runtime_versions}. Model architecture {arch}. "
        f"Hardware observed {sorted({r['gpu'] for r in telemetry})}.\n\n"
        f"Sampling uses {config.sampling}, native thinking mode, a {config.max_new_tokens}-token limit, "
        f"checkpoints {config.fixed_checkpoints}, and {config.continuations} continuations.\n\n"
        + (f"The thinking cap is {config.thinking_tokens} tokens. The final-answer cap is "
           f"{config.answer_tokens} tokens. At the thinking cap the sampler forces the final-answer phase.\n\n"
           if config.capped else "")
        + f"```text\n{config.prompt}\n```\n\n"
        f"Recorded configuration deviations {list(config.deviations) or 'none'}. "
        "Smoke includes completed and truncated trajectories to exercise the pipeline. Relative checkpoint analyses are retrospective.\n\n" + table(checks),
        "## B. Rollouts and selection\n\n"
        f"{len(rollouts)} rollouts across {len(groups)} groups. Original statuses {dict(status_counts)}. "
        f"Rollouts excluded from the analyzed cohorts by status {dict(cohort_exclusions)}.\n\n"
        + table([{"successes_per_four": k, "groups": group_counts[k]} for k in [0, 1, 2, 3, 4, "incomplete"]])
        + "\n\n### Accuracy by subject and difficulty\n\n" + table(acc)
        + "\n\n### Prefix eligibility and exclusions\n\n"
        + table([dict(checkpoint_type=kind, checkpoint=checkpoint, eligibility=status, cohort=cohort, count=count)
                 for (kind, checkpoint, status, cohort), count in sorted(prefix_counts.items())])
        + "\n\n" + images(PRIMARY_FIGURES[:1]) + budget_comparison,
        "## C. Prefix outcomes\n\n"
        "Observed fractions estimate per-continuation probabilities from finite samples. A zero count leaves uncertainty about recovery.\n\n"
        + (f"The calibration sampled {len(label_rows)} distinct primary prefixes. "
           f"Recovered continuations {sum(row['recovery_s'] for row in label_rows)} of "
           f"{sum(row['recovery_n'] for row in label_rows)} graded attempts.\n\n"
           if config.calibration_levels is not None else "")
        + table(joint) + "\n\n"
        + (f"K=8 versus K=32 reliability, including problem-clustered confidence intervals {reliability_results}.\n\n"
           if config.calibration_levels is None else "")
        + images(PRIMARY_FIGURES[1:7]),
        "## D. Linear probes\n\n"
        "The primary comparison is P3 versus B7 at the P3 checkpoint and layer selected on validation. "
        "The all-layer test heatmaps and all-incorrect cohort are exploratory. Layer indices are zero-based.\n\n"
        + table(variants) + "\n\n" + table(comparisons)
        + "\n\n### Problem-weighted metrics\n\n" + table(weights)
        + "\n\n### Validation-selected P3 layers and checkpoints\n\n" + table(layers)
        + ("\n\n### Exploratory pilot grouped cross-validation\n\n"
           + (table(pilot_cv) if pilot_cv else
              f"The eligible problem count at checkpoint 256 was {grouped_pilot['problems']}. "
              "Grouped cross-validation requires at least three.") if grouped_pilot else "")
        + "\n\n" + images(PRIMARY_FIGURES[7:])
        + "\n\nCross-target exploratory metrics " + str(evaluation.get("cross_target", {})),
        "## E. Qualitative trajectories\n\n" + qualitative(store, problems, rollouts),
        "## F. Compute and inference allocation\n\n"
        + table(resources) + "\n\n" + table(stages)
        + f"\n\nEstimated GPU charges use ${config.gpu_usd_hour:g} per GPU-hour. "
        + f"Billed expenditure {actual if actual is not None else 'unavailable'}. "
        "Offline replay charges every generated token and truncates its final draw to enforce an identical budget. "
        "Activation prefill and prediction overhead are reported separately.\n\n"
        + table([{k: v for k, v in row.items() if k != "activation_overhead"} for row in evaluation.get("allocation", [])])
        + f"\n\nActivation overhead {next((r['activation_overhead'] for r in evaluation.get('allocation', []) if r['activation_overhead']), {})}.",
        "## G. Research decision\n\n"
        + (f"**{decision}**. Held-out evidence support {support}. Negative controls "
           f"{'passed' if evaluation.get('controls_valid') else 'did not pass'}. "
           "The recoverability and consistency metrics, matched baseline intervals, within-problem ranking, "
           "validation-selected layers and inference replay above quantify the seven research questions. "
           + ("The decision supports designing a controlled causal steering study." if decision == "GO"
              else "The current evidence does not meet the criteria for a causal steering study.")
           if evaluation else
           "**INCONCLUSIVE**. "
           + ("Pilot feasibility gate G5 failed. The observed values and acceptance criteria are below.\n\n"
              + table(pilot_failures) + "\n\n" if pilot_failures else "")
           + "Held-out evaluation is pending. The current run provides no held-out evidence about "
           "decodability, gains over baseline, trajectory specificity, layer or depth effects, or inference allocation.")
        + "\n\nFinite K, mathematical grading, all-failed cohort selection, and model- and dataset-specific coverage limit generalization. "
          "Offline allocation is observational and the measured effects alone do not establish causality."
        + (f"\n\nThe pilot observed {pilot['all_failed_problems']} all-failed problems, {pilot['primary_prefixes']} primary "
           f"prefixes, {pilot['successes']} recovered continuations, and a {pilot['truncation_rate']:.1%} rollout truncation rate. "
           f"The pilot projected ${pilot['projected_full_gpu_usd']:.2f} in full-run GPU charges, scaling the core workload "
           "by problem count and accounting separately for reliability and allocation."
           if pilot else ""),
    ]
    markdown = "\n\n".join(sections) + "\n"
    store.save("report.md", lambda p: p.write_text(markdown), replace=True)
    content = MarkdownIt("commonmark", {"html": True}).enable("table").render(markdown)
    template = Environment(loader=BaseLoader(), autoescape=select_autoescape(default_for_string=True)).from_string(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        "<title>LRR-001 report</title><style>body{max-width:1000px;margin:3rem auto;padding:0 1rem;font:16px/1.55 system-ui}"
        "img{max-width:100%;height:auto}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:.4rem}"
        "pre{white-space:pre-wrap}details{margin-block:1rem}</style><main>{{ content | safe }}</main></html>"
    )
    store.save("report.html", lambda p: p.write_text(template.render(content=content)), replace=True)
    all_gates = all(store.complete(gate_path(n)) for n in range(8))
    current_lock = file_digest(Path("uv.lock")) if Path("uv.lock").is_file() else None
    data_recomputes = bool(evaluation and recompute_metrics(store, model_metrics))
    return write_gate(store, 8, {
        "preceding_reports": (all_gates, "G0–G7 JSON reports", checks),
        "revision_and_lock": (bool(current_lock and dataset["revision"] and config.model_revision
                                  and manifest.get("lock_sha256") == current_lock and arch),
                              "Pinned versions and frozen lock checksum", current_lock),
        "required_tables_and_plots": (bool(len(variants) == 22 and all(plots.values())),
                                      {"chosen_model_rows": 22, "populated_plots": len(PRIMARY_FIGURES)},
                                      {"chosen_model_rows": len(variants), "plots": plots}),
        "metrics_from_stored_predictions": (data_recomputes, True, data_recomputes),
        "resource_metadata": (bool(telemetry and stages), "Stored usage records", len(telemetry)),
        "report_regeneration": (store.complete("report.md") and store.complete("report.html"),
                                "Both reports and plot data generated from stored artifacts", True),
    }, artifacts=["report.md", "report.html", "figures", "plot_data"],
       resource={"local_peak_bytes": local_peak}, status=None if config.profile == "full" else "INCONCLUSIVE")
