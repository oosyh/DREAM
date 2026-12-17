"""Reproduce one dataset with each of the three paper seeds, in order."""

from argparse import ArgumentParser
from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["mosi", "mosei", "ch_sims"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--bert-path", type=Path)
    parser.add_argument("--variant", help="A key in experiments/ablation/configs.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    mode = args.variant or "main"
    out = args.root / args.dataset / mode
    entry = ROOT / "run.py"
    if args.variant:
        import json

        variants = ROOT / "experiments/ablation/configs.json"
        if args.variant not in json.loads(variants.read_text(encoding="utf-8")):
            parser.error("Unknown ablation")
        entry = ROOT / "experiments/ablation/run.py"
    base = [
        sys.executable,
        str(entry),
        "--config",
        str(ROOT / "configs" / (args.dataset + ".json")),
        "--device",
        args.device,
    ]
    for key, value in (
        ("--data-path", args.data_path),
        ("--bert-path", args.bert_path),
        ("--variant", args.variant),
    ):
        if value is not None:
            base.extend([key, str(value)])

    def run(cmd):
        print("+", subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)

    summaries = []
    for seed in (1111, 1112, 1113):
        folder = out / str(seed)
        summaries.append(str(folder / "test/summary.json"))
        for phase in ("preflight", "train", "test"):
            run(base + ["--seed", str(seed), "--run-dir", str(folder), "--phase", phase])
    run(
        [
            sys.executable,
            str(ROOT / "scripts/summarize.py"),
            *summaries,
            "--output",
            str(out / "aggregate.json"),
        ]
    )


if __name__ == "__main__":
    main()
