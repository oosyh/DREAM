"""Compare a complete representative run to its archived, rate-specific paper scores."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compare(report, reference, manifest):
    name = report["dataset"]
    if report["seed"] != 1111 or report["variant"] != "main" or report["status"] != "complete":
        raise ValueError("This check is for the released seed-1111 models")
    if report["checkpoint_sha256"] != manifest[name]["sha256"]:
        raise ValueError("Unknown checkpoint")
    if report["checkpoint_epoch"] != manifest[name]["epoch"]:
        raise ValueError("Checkpoint epoch mismatch")
    if report["offset"] != (0.05 if name == "mosei" else 0):
        raise ValueError("Calibration mismatch")
    rows = report["by_rate"]
    if [r["rate"] for r in rows] != [i / 10 for i in range(10)]:
        raise ValueError("All ten rates are required")
    failures = []
    drift = []
    for index, row in enumerate(rows):
        if row["n"] != {"mosi": 686, "mosei": 4659, "ch_sims": 457}[name]:
            raise ValueError("Unexpected number of test examples")
        target = reference[name][index]
        if set(target) != set(row["metrics"]):
            raise ValueError("Incomplete metrics")
        for metric, val in target.items():
            actual = row["metrics"][metric]
            if not isinstance(actual, (int, float)) or not math.isfinite(actual):
                raise ValueError(f"Invalid score for {metric}")
            # Classification has finite resolution. Allow a single example
            # changing a discrete decision, and two score units for regression.
            tol = 0.00021 if metric in ("MAE", "Corr") else 1 / row["n"] + 0.00011
            delta = abs(actual - val)
            if delta > 1e-6:
                drift.append((index, metric, val, actual))
            if delta > tol:
                failures.append((index, metric))
    return drift, failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()

    def read(p):
        return json.loads(p.read_text(encoding="utf-8"))

    drift, failures = compare(
        read(args.summary), read(ROOT / "results/seed1111.json"), read(ROOT / "checkpoints.json")
    )
    for i, k, target, actual in drift:
        print(f"r={i / 10:.1f} {k}: archived {target:.4f}, measured {actual:.4f}")
    if failures:
        raise SystemExit(f"{len(failures)} metrics outside the documented tolerance")
    print("All ten rates verified within tolerance.")
