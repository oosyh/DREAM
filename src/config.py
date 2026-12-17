"""Validated JSON configuration. Importing this module does not load ML libraries."""

from __future__ import annotations
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 128
    levels: int = 3
    audio_dim: int = 5
    vision_dim: int = 20
    bert: str = "pretrained/bert-base-uncased"
    positive_at_zero: bool = True
    neutral_weight: float = 1.0
    vision_rms: tuple | None = None
    auxiliary_weight: float = 0.2
    intensity_weight: float = 0.5
    # Defaults are the final model. The separate ablation experiment overrides these.
    use_lifting: bool = True
    use_q_prior: bool = True
    use_regional_rank: bool = True
    use_assignment: bool = True
    paired_regions: bool = True
    local_enabled: bool = True
    use_local_compatibility: bool = True


@dataclass(frozen=True)
class DataConfig:
    path: str = "data/mosi/unaligned_50.pkl"
    train_mask_seed: int = 9001
    initial_missing_high: float = 0.9
    refresh_missing_high: float = 1.0


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 32
    lr_bert: float = 1e-5
    lr_other: float = 0.002
    weight_decay_bert: float = 1e-4
    weight_decay_other: float = 0.001
    validation_rate: float = 0.5
    selection: str = "Loss"
    select_after_epoch: int = 1
    resume_interval: int = 10
    threads: int = 4


@dataclass(frozen=True)
class RunConfig:
    dataset: str = "mosi"
    seed: int = 1111
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    test_samples: int = 686
    test_rates: tuple = tuple(i / 10 for i in range(10))
    variant: str = "main"

    def to_dict(self):
        return asdict(self)


def load_config(path, seed=None):
    """Resolve one dataset JSON; unknown keys fail instead of being silently ignored."""
    path = Path(path).resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    allowed = {"dataset", "seed", "model", "data", "training", "test_samples", "test_rates"}
    unknown = raw.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    model = dict(raw.pop("model", {}))
    rms_file = model.pop("vision_rms_file", None)
    if rms_file is not None:
        values = json.loads((path.parent / rms_file).read_text(encoding="utf-8"))
        model["vision_rms"] = tuple(values["values"])
    elif model.get("vision_rms") is not None:
        model["vision_rms"] = tuple(model["vision_rms"])
    cfg = RunConfig(
        **{k: v for k, v in raw.items() if k not in ("data", "training", "test_rates")},
        model=ModelConfig(**model),
        data=DataConfig(**raw.get("data", {})),
        training=TrainingConfig(**raw.get("training", {})),
        test_rates=tuple(raw.get("test_rates", RunConfig().test_rates)),
    )
    if seed is not None:
        cfg = replace(cfg, seed=seed)
    return validate_config(cfg)


def validate_config(cfg):
    if cfg.dataset not in ("mosi", "mosei", "ch_sims"):
        raise ValueError("dataset must be mosi, mosei or ch_sims")
    if not isinstance(cfg.seed, int) or not 0 <= cfg.seed < 2**32:
        raise ValueError("seed must be a nonnegative 32-bit integer")
    m, d, t = cfg.model, cfg.data, cfg.training
    if m.hidden_dim <= 0 or m.hidden_dim % 4 or m.levels < 1 or min(m.audio_dim, m.vision_dim) < 1:
        raise ValueError("Invalid model dimensions")
    if m.vision_rms is not None and (
        len(m.vision_rms) != m.vision_dim or any(v <= 0 for v in m.vision_rms)
    ):
        raise ValueError("vision RMS must contain one positive value per visual channel")
    if min(m.neutral_weight, m.auxiliary_weight, m.intensity_weight) < 0:
        raise ValueError("Loss weights must be nonnegative")
    if not (0 <= d.initial_missing_high <= 1 and 0 <= d.refresh_missing_high <= 1):
        raise ValueError("Missing rates must lie in [0, 1]")
    if t.epochs <= t.select_after_epoch or t.batch_size < 1 or t.resume_interval < 0:
        raise ValueError("Invalid training budget")
    if min(t.lr_bert, t.lr_other) <= 0 or t.selection not in ("Loss", "MAE"):
        raise ValueError("Invalid optimizer or selection setting")
    if (
        any(not 0 <= rate <= 1 for rate in cfg.test_rates)
        or not cfg.test_rates
        or len(set(cfg.test_rates)) != len(cfg.test_rates)
    ):
        raise ValueError("Invalid evaluation rates")
    return cfg
