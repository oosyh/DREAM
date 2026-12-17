"""Replay the MOSEI offset choice from the saved validation aggregates."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def select(candidates):
    zero = next(row for row in candidates if row["bias"] == 0)
    eligible = [
        row
        for row in candidates
        if row["mae"] <= zero["mae"] + 0.005
        and row["acc2_minus"] >= zero["acc2_minus"] - 0.002
        and row["f1_plus"] >= zero["f1_plus"] - 0.002
    ]
    return [row["bias"] for row in eligible], max(eligible, key=lambda r: r["acc2_plus"])


def main():
    path = ROOT / "configs/assets/mosei_calibration.json"
    settings = json.loads(path.read_text(encoding="utf-8"))
    eligible, choice = select(settings["candidate_means"])
    if eligible != settings["eligible_biases"] or choice["bias"] != settings["selected_bias"]:
        raise ValueError("Replayed offset disagrees with the release")
    print("MOSEI validation at r=0.5, across seeds", *settings["seeds"])
    print("Eligible offsets", *eligible)
    print(
        f"Selected {choice['bias']:+.3f}, mean Acc-2+ {choice['acc2_plus']:.6f}, MAE {choice['mae']:.6f}"
    )


if __name__ == "__main__":
    main()
