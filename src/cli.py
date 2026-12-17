"""One entrypoint for all datasets and seeds; inspection is the default."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from .config import ROOT, load_config


def parser():
    p = argparse.ArgumentParser(description="DREAM training and evaluation")
    p.add_argument("--config", type=Path, default=ROOT / "configs/mosi.json")
    p.add_argument("--seed", type=int, help="Override the seed in the JSON config")
    p.add_argument(
        "--data-path",
        type=Path,
        help="Local dataset pickle; overrides data.path without editing the config",
    )
    p.add_argument(
        "--bert-path", type=Path, help="Local pretrained BERT directory; overrides model.bert"
    )
    p.add_argument(
        "--phase",
        choices=("show-config", "preflight", "train", "test", "evaluate"),
        default="show-config",
    )
    p.add_argument(
        "--run-dir", type=Path, help="Explicit output directory for preflight/train/test"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--checkpoint", type=Path, help="Standalone DREAM safetensors file")
    p.add_argument(
        "--rates", type=float, nargs="+", help="Subset of the ten test rates (evaluate only)"
    )
    p.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save raw predictions with labels and IDs locally",
    )
    return p


def apply_path_overrides(cfg, args):
    """Change only machine-specific paths; all scientific settings stay in JSON."""
    if args.data_path is not None:
        cfg = replace(cfg, data=replace(cfg.data, path=str(args.data_path.expanduser().resolve())))
    if args.bert_path is not None:
        cfg = replace(
            cfg, model=replace(cfg.model, bert=str(args.bert_path.expanduser().resolve()))
        )
    return cfg


def dispatch(cfg, args):
    if args.resume and args.phase != "train":
        raise ValueError("--resume requires --phase train")
    if (args.rates or args.checkpoint or args.save_predictions) and args.phase != "evaluate":
        raise ValueError("--checkpoint, --rates and --save-predictions require --phase evaluate")
    if args.phase == "show-config":
        print(json.dumps(cfg.to_dict(), indent=2))
        return
    if args.run_dir is None:
        raise ValueError("--run-dir is required")
    if not Path(cfg.data.path).is_file():
        raise FileNotFoundError(
            f"Supply --data-path to the benchmark features (missing {cfg.data.path})"
        )
    from .engine import Experiment, standalone, clean

    if args.phase == "evaluate":
        if not args.checkpoint:
            raise ValueError("--phase evaluate requires --checkpoint")
        if args.rates and (
            len(set(args.rates)) != len(args.rates) or not set(args.rates).issubset(cfg.test_rates)
        ):
            raise ValueError("Choose distinct values from the evaluation grid")
        result = standalone(
            cfg,
            args.checkpoint,
            args.device,
            args.run_dir,
            rates=args.rates,
            save_predictions=args.save_predictions,
        )
    else:
        experiment = Experiment(cfg, args.run_dir, args.device)
        result = (
            experiment.train(resume=args.resume)
            if args.phase == "train"
            else getattr(experiment, args.phase)()
        )
    print(json.dumps(clean(result.get("test_mean", result)), indent=2, allow_nan=False))


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = apply_path_overrides(load_config(args.config, args.seed), args)
    dispatch(cfg, args)
