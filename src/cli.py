"""Train one DREAM model or evaluate a standalone checkpoint."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .config import ROOT, load_config


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=("mosi", "mosei", "ch_sims"), help="Default: mosi")
    source.add_argument("--config", type=Path, help="Custom dataset JSON")
    p.add_argument("--model", choices=("dream", "lite"), help="Default: dream")
    p.add_argument(
        "--phase",
        choices=("show-config", "evaluate", "train", "test"),
        default="show-config",
        help="train checks the data, trains once, then tests the best validation checkpoint",
    )
    p.add_argument("--data-path", type=Path, help="Unaligned feature pickle")
    p.add_argument("--bert-path", type=Path, help="Local pretrained BERT directory for training")
    p.add_argument("--run-dir", type=Path, help="Override the default output directory")
    p.add_argument("--device", default="cuda", help="cuda, cuda:0, cpu, etc.")
    p.add_argument("--resume", action="store_true", help="Resume interrupted training")
    p.add_argument("--checkpoint", type=Path, help="Safetensors file for evaluation")
    p.add_argument("--rates", type=float, nargs="+", help="Evaluate a subset of missing rates")
    p.add_argument(
        "--save-predictions", action="store_true", help="Also save scores, labels and IDs"
    )
    return p


def resolve_config(args):
    path = args.config or ROOT / "configs" / f"{args.dataset or 'mosi'}.json"
    cfg = load_config(path, lite=None if args.model is None else args.model == "lite")
    if args.data_path is not None:
        cfg = replace(cfg, data=replace(cfg.data, path=str(args.data_path.expanduser().resolve())))
    if args.bert_path is not None:
        cfg = replace(
            cfg, model=replace(cfg.model, bert=str(args.bert_path.expanduser().resolve()))
        )
    return cfg


def default_checkpoint(cfg, folder):
    if cfg.model.lite:
        return folder / "train" / "best.safetensors"
    records = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
    return ROOT / "weights" / records[cfg.dataset]["filename"]


def dispatch(cfg, args):
    if args.resume and args.phase != "train":
        raise ValueError("--resume requires --phase train")
    if (args.rates or args.checkpoint or args.save_predictions) and args.phase != "evaluate":
        raise ValueError("--checkpoint, --rates and --save-predictions require --phase evaluate")
    if args.phase == "show-config":
        print(json.dumps(cfg.to_dict(), indent=2))
        return
    if not Path(cfg.data.path).is_file():
        raise FileNotFoundError(f"Missing {cfg.data.path}. Set --data-path to the feature pickle.")
    from .engine import Experiment, standalone, clean

    folder = ROOT / "runs" / cfg.dataset / ("lite" if cfg.model.lite else "dream")
    if args.phase == "evaluate":
        checkpoint = args.checkpoint or default_checkpoint(cfg, folder)
        if not checkpoint.is_file():
            hint = (
                f"Train with --dataset {cfg.dataset} --model lite --phase train first."
                if cfg.model.lite
                else f"Run python scripts/download.py {cfg.dataset} first."
            )
            raise FileNotFoundError(f"Missing {checkpoint}. {hint} You can also set --checkpoint.")
        if args.rates and (
            len(set(args.rates)) != len(args.rates) or not set(args.rates).issubset(cfg.test_rates)
        ):
            raise ValueError("Choose distinct values from the evaluation grid")
        result = standalone(
            cfg,
            checkpoint,
            args.device,
            args.run_dir or folder / "eval",
            rates=args.rates,
            save_predictions=args.save_predictions,
        )
    else:
        experiment = Experiment(cfg, args.run_dir or folder / "train", args.device)
        if args.phase == "train":
            if not args.resume:
                experiment.preflight()
            experiment.train(resume=args.resume)
        result = experiment.test()
    print(json.dumps(clean(result.get("test_mean", result)), indent=2, allow_nan=False))


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        dispatch(resolve_config(args), args)
    except (FileNotFoundError, ValueError) as error:
        p.error(str(error))
