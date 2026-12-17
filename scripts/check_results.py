"""Recompute the main and per-rate tables from published aggregate scores, offline."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "Non0_acc_2": "Acc-2⁻",
    "Has0_acc_2": "Acc-2⁺",
    "Non0_F1": "F1⁻",
    "Has0_F1": "F1⁺",
    "Mult_acc_2": "Acc-2",
    "Mult_acc_3": "Acc-3",
    "Mult_acc_5": "Acc-5",
    "Mult_acc_7": "Acc-7",
}
LABELS = {"mosi": "MOSI", "mosei": "MOSEI", "ch_sims": "CH-SIMS"}
SEEDS = (1111, 1112, 1113)
RATES = [i / 10 for i in range(10)]


def main():
    ref = json.loads((ROOT / "results/seed1111.json").read_text(encoding="utf-8"))
    with (ROOT / "results/seed_metrics.csv").open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))
    scores = {
        (r["dataset"], int(r["seed"]), float(r["rate"]), r["metric"]): float(r["score"])
        for r in raw
    }
    with (ROOT / "docs/assets/performance.csv").open(encoding="utf-8", newline="") as f:
        published = list(csv.DictReader(f))
    rows = {(r["dataset"], float(r["missing_rate"]), r["metric"]): r for r in published}
    if len(scores) != len(raw) or len(rows) != len(published) or len(scores) != 3 * len(rows):
        raise ValueError("Duplicate or incomplete result grid")
    checked = 0
    for dataset, name in LABELS.items():
        print(name)
        for key in ref[dataset][0]:
            title = NAMES.get(key, key)
            regression = key in ("MAE", "Corr")
            scale = 1 if regression else 100
            places = 3 if regression else 2
            tolerance = 0.5 * 10**-places + 1e-8
            runs = [[scores[dataset, seed, r, key] * scale for r in RATES] for seed in SEEDS]
            for i, rate in enumerate(RATES):
                published_row = rows[name, rate, title]
                values = [run[i] for run in runs]
                if not math.isclose(ref[dataset][i][key] * scale, values[0], abs_tol=1e-7):
                    raise ValueError(f"Reference mismatch for {name}, {rate}, {title}")
                for field, value in (
                    ("mean", mean(values)),
                    ("sample_sd", stdev(values)),
                    ("seed_1111", values[0]),
                ):
                    if not math.isclose(float(published_row[field]), value, abs_tol=tolerance):
                        raise ValueError(f"{name} at {rate}, {title}, {field} differs")
                checked += 1
            seed_means = [mean(run) for run in runs]
            print(f"  {title:<8s} {mean(seed_means):.{places}f} +/- {stdev(seed_means):.{places}f}")
    if checked != len(rows):
        raise ValueError("Unexpected rows in the published table")
    print(f"Verified {checked} dataset-rate-metric combinations across three seeds.")


if __name__ == "__main__":
    main()
