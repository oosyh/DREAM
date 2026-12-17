"""Aggregate the paper's ten rates within each run and then across seeds."""

from argparse import ArgumentParser
from pathlib import Path
import json
import math
from statistics import mean, stdev

GRID = [i / 10 for i in range(10)]
SEEDS = {1111, 1112, 1113}


def aggregate(runs):
    if len(runs) != len(SEEDS) or {s["seed"] for s in runs} != SEEDS:
        raise ValueError("Provide exactly one run for each of seeds 1111, 1112 and 1113")
    first = runs[0]
    name = first["dataset"]
    variant = first["variant"]
    if name not in ("mosi", "mosei", "ch_sims"):
        raise ValueError("Unknown dataset")
    offset = 0.05 if name == "mosei" else 0.0
    n = {"mosi": 686, "mosei": 4659, "ch_sims": 457}[name]
    keys = list(first["test_mean"])
    required = (
        {"Mult_acc_2", "Mult_acc_3", "F1"}
        if name == "ch_sims"
        else {"Non0_acc_2", "Has0_acc_2", "Non0_F1", "Has0_F1", "Mult_acc_7"}
    )
    if set(keys) != required | {"Mult_acc_5", "MAE", "Corr"}:
        raise ValueError("Wrong metric set for this dataset")
    runs = sorted(runs, key=lambda r: r["seed"])
    averages = []
    for run in runs:
        if (run["method"], run["dataset"], run["variant"], run["offset"], run["status"]) != (
            "DREAM",
            name,
            variant,
            offset,
            "complete",
        ):
            raise ValueError("Runs disagree on method, dataset, variant, offset or completion")
        rows = run["by_rate"]
        if [p["rate"] for p in rows] != GRID or any(p["n"] != n for p in rows):
            raise ValueError("Each run must cover the entire ten-rate test grid")
        for p in rows:
            if set(p["metrics"]) != set(keys) or not all(
                isinstance(x, (int, float)) and math.isfinite(x) for x in p["metrics"].values()
            ):
                raise ValueError("Expected a complete set of finite results")
        avg = {k: mean(p["metrics"][k] for p in rows) for k in keys}
        if any(not math.isclose(v, run["test_mean"][k], abs_tol=1e-7) for k, v in avg.items()):
            raise ValueError(f"Test mean does not match the rate breakdown for seed {run['seed']}")
        averages.append(avg)

    def stats(values):
        return {
            k: {"mean": mean(r[k] for r in values), "sd": stdev(r[k] for r in values)} for k in keys
        }

    return {
        "dataset": name,
        "variant": variant,
        "seeds": sorted(SEEDS),
        "offset": offset,
        "overall": stats(averages),
        "by_rate": [
            {"rate": r, "metrics": stats([s["by_rate"][i]["metrics"] for s in runs])}
            for i, r in enumerate(GRID)
        ],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs=3, help="Three test/summary.json files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = aggregate([json.loads(p.read_text(encoding="utf-8")) for p in args.summaries])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for key, vals in result["overall"].items():
        scale = 1 if key in ("MAE", "Corr") else 100
        ndigits = 3 if scale == 1 else 2
        print(f"{key:16} {vals['mean'] * scale:.{ndigits}f} +/- {vals['sd'] * scale:.{ndigits}f}")
