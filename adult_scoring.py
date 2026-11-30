"""Adult confirmation scoring and independent metric checks."""

from itertools import combinations, groupby
import math
import statistics

from adult_source import label
from runtime import require

METRIC_ABS_TOL = 1e-12


def metrics(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

    return dict(roc_auc=float(roc_auc_score(y, p)), average_precision=float(average_precision_score(y, p)),
                brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p)), prevalence=float(y.mean()))


def scores(labels, probabilities):
    pairs = sorted(zip(probabilities, labels, strict=True), reverse=True)
    positive = sum(labels)
    negative = len(labels) - positive
    seen_positive = seen_negative = 0
    wins = precision_sum = 0.0
    for _, group in groupby(pairs, key=lambda row: row[0]):
        block = [label for _, label in group]
        block_positive = sum(block)
        block_negative = len(block) - block_positive
        seen_positive += block_positive
        seen_negative += block_negative
        # Tied positive-negative pairs contribute half a win to ROC-AUC.
        wins += block_positive * (negative - seen_negative + block_negative / 2)
        precision_sum += block_positive * seen_positive / (seen_positive + seen_negative)
    eps = 2**-52
    return {
        "roc_auc": wins / (positive * negative),
        "average_precision": precision_sum / positive,
        "brier": statistics.mean((p-y)**2 for y, p in zip(labels, probabilities, strict=True)),
        "log_loss": statistics.mean(-math.log(min(1-eps, max(eps, p if y else 1-p)))
                                    for y, p in zip(labels, probabilities, strict=True)),
        "prevalence": positive/len(labels),
    }


def verify_recorded_scores(rows, lines, recorded, context_prevalence):
    labels = [label(lines[row["id"]]) for row in rows]
    require([row["label"] for row in rows] == labels, "Archived labels differ from Adult source")
    measured = dict(scores(labels, [row["probability"] for row in rows]),
                    context_prevalence=context_prevalence)
    require(recorded.keys() == measured.keys() and
            all(math.isclose(value, recorded[key], abs_tol=METRIC_ABS_TOL)
                for key, value in measured.items()), "Archived scoring metrics differ")
    return measured


def compare_predictions(labels, probabilities, plan):
    import numpy as np

    metric_names = plan["metrics"]
    stored_metrics = {arm: metrics(labels, values) for arm, values in probabilities.items()}
    rng = np.random.default_rng(plan["bootstrap"]["seed"])
    negative, positive = (np.flatnonzero(labels == outcome) for outcome in (0, 1))
    pairs = list(combinations(probabilities, 2))
    draws = {f"{b}-{a}": [] for a, b in pairs}
    for _ in range(plan["bootstrap"]["draws"]):
        # Reuse each class-stratified draw across arms to preserve the pairing.
        indices = np.r_[rng.choice(negative, len(negative)), rng.choice(positive, len(positive))]
        sampled_metrics = {
            arm: metrics(labels[indices], values[indices]) for arm, values in probabilities.items()
        }
        for a, b in pairs:
            draws[f"{b}-{a}"].append([sampled_metrics[b][name] - sampled_metrics[a][name] for name in metric_names])

    differences = {}
    for a, b in pairs:
        pair_name = f"{b}-{a}"
        values = np.abs(probabilities[b] - probabilities[a])
        intervals = np.quantile(draws[pair_name], [.025, .975], axis=0).T
        threshold = plan["material_difference"]["absolute_probability_gte"]
        material_count = int(np.sum(values >= threshold))
        differences[pair_name] = {
            "metrics": {
                name: {
                    "delta": stored_metrics[b][name] - stored_metrics[a][name],
                    "interval95": intervals[index].tolist(),
                }
                for index, name in enumerate(metric_names)
            },
            "sensitivity": {
                "max_abs": float(values.max()),
                "median_abs": float(np.median(values)),
                "material_count": material_count,
                "material_fraction": material_count / len(labels),
                "pearson": float(np.corrcoef(probabilities[b], probabilities[a])[0, 1]),
            },
        }
    return stored_metrics, differences
