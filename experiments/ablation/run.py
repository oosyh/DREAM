"""Separate ablation experiment; every variant reuses src.model and src.engine."""

from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.cli import apply_path_overrides, parser, dispatch
from src.config import load_config, validate_config


def apply_variant(cfg, name):
    variants = json.loads((Path(__file__).with_name("configs.json")).read_text(encoding="utf-8"))
    if name not in variants:
        raise ValueError(f"Unknown ablation: {name}")
    return validate_config(replace(cfg, variant=name, model=replace(cfg.model, **variants[name])))


def main(argv=None):
    p = parser()
    p.description = "DREAM ablation experiment using the shared model"
    variants = json.loads((Path(__file__).with_name("configs.json")).read_text(encoding="utf-8"))
    p.add_argument("--variant", choices=sorted(variants), required=True)
    args = p.parse_args(argv)
    cfg = apply_variant(
        apply_path_overrides(load_config(args.config, args.seed), args), args.variant
    )
    dispatch(cfg, args)


if __name__ == "__main__":
    main()
