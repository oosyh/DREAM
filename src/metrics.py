"""Main-table metrics. All classification scores are fractions before display."""

import numpy as np
from sklearn.metrics import f1_score

ENGLISH_KEYS = (
    "Non0_acc_2",
    "Has0_acc_2",
    "Non0_F1",
    "Has0_F1",
    "Mult_acc_5",
    "Mult_acc_7",
    "MAE",
    "Corr",
)
CHINESE_KEYS = ("Mult_acc_2", "F1", "Mult_acc_3", "Mult_acc_5", "MAE", "Corr")


def metric_keys(dataset):
    return CHINESE_KEYS if dataset == "ch_sims" else ENGLISH_KEYS


def binary_metrics(target, estimate):
    if not len(target):
        raise ValueError("No non-neutral targets")
    return float(np.mean(target == estimate)), f1_score(
        target, estimate, average="weighted", zero_division=0
    )


def sentiment_scores(dataset, labels, predictions):
    """Compute the scores at one rate, using the original four-decimal rounding."""
    y, p = (np.asarray(a).reshape(-1) for a in (labels, predictions))
    if y.shape != p.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Expected equally sized, finite targets and predictions")
    if dataset == "ch_sims":
        y, p = np.clip(y, -1, 1), np.clip(p, -1, 1)
        acc, f1 = binary_metrics(y > 0, p > 0)
        result = {"Mult_acc_2": acc, "F1": f1}
        for cuts in [(-0.1, 0.1), (-0.7, -0.1, 0.1, 0.7)]:
            # The smaller class contains its right endpoint, including zero.
            bins = np.asarray(cuts, dtype=np.result_type(y, p, np.float32))
            result[f"Mult_acc_{len(cuts) + 1}"] = np.mean(
                np.searchsorted(bins, y) == np.searchsorted(bins, p)
            )
    elif dataset in ("mosi", "mosei"):
        use = y != 0
        minus, fminus = binary_metrics(y[use] > 0, p[use] > 0)
        plus, fplus = binary_metrics(y >= 0, p >= 0)
        result = {"Non0_acc_2": minus, "Has0_acc_2": plus, "Non0_F1": fminus, "Has0_F1": fplus}
        for limit in [2, 3]:
            result[f"Mult_acc_{2 * limit + 1}"] = np.mean(
                np.rint(y.clip(-limit, limit)) == np.rint(p.clip(-limit, limit))
            )
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    result["MAE"] = np.mean(np.abs(y - p))
    result["Corr"] = np.corrcoef(y, p)[0, 1] if np.ptp(y) and np.ptp(p) else np.nan
    return {key: float(round(val, 4)) for key, val in result.items()}
