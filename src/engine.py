"""Shared FP32 training/evaluation loop for DREAM. No work runs on import."""

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from .schedule import PaperSchedule, set_random_seed
from .data import make_loader
from .model import DREAM
from .metrics import CHINESE_KEYS, ENGLISH_KEYS, sentiment_scores, metric_keys
from .config import ROOT
from safetensors import safe_open
from safetensors.torch import save_file, load_file


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def save_tensor(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp, pickle_protocol=4)
    tmp.replace(path)


def configure_runtime(cfg):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(cfg.training.threads)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    set_random_seed(cfg.seed)


def make_optimizer(model, cfg):
    t = cfg.training
    prefix = "student.bert."
    named = list(model.named_parameters())
    groups = [
        {
            "params": [
                p
                for n, p in named
                if n.startswith(prefix) and not any(s in n for s in ("bias", "LayerNorm.weight"))
            ],
            "lr": t.lr_bert,
            "weight_decay": t.weight_decay_bert,
        },
        {
            "params": [
                p
                for n, p in named
                if n.startswith(prefix) and any(s in n for s in ("bias", "LayerNorm.weight"))
            ],
            "lr": t.lr_bert,
            "weight_decay": 0.0,
        },
        {
            "params": [p for n, p in named if not n.startswith(prefix) and p.requires_grad],
            "lr": t.lr_other,
            "weight_decay": t.weight_decay_other,
        },
    ]
    return torch.optim.Adam(groups)


def selection_value(row, cfg):
    return row["valid_loss"] if cfg.training.selection == "Loss" else row["valid_metrics"]["MAE"]


def select_checkpoint(history, cfg):
    candidates = [r for r in history if r["epoch"] > cfg.training.select_after_epoch]
    if not candidates:
        raise ValueError("No eligible validation epoch")
    # Python min keeps the first strict minimum, including rounded MAE ties.
    return min(candidates, key=lambda r: selection_value(r, cfg))


def evaluate(model, cfg, split, rate, loader=None, capture=False, leave_training=False):
    if split not in ("valid", "test"):
        raise ValueError("Evaluation split must be valid or test")
    loader = loader if loader is not None else make_loader(cfg, split, rate)
    pred = []
    truth = []
    ids = []
    indices = []
    total = 0.0
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                out = model.evaluation_objective(batch, split=split)
                p = out.prediction.reshape(-1)
                y = batch["labels"]["M"].to(p.device).reshape(-1)
                # Retain the original protocol's fixed-batch scaling, even for the final short batch.
                total += out.loss.item() * cfg.training.batch_size
                pred.append(p.cpu())
                truth.append(y.cpu())
                ids.extend(batch["id"])
                indices.extend(batch["index"].tolist())
        pred = torch.cat(pred)
        truth = torch.cat(truth)
        result = sentiment_scores(cfg.dataset, truth.numpy(), pred.numpy())
        result["Loss"] = total / len(loader)
        if capture:
            return result, dict(
                prediction=pred.numpy(),
                label=truth.numpy(),
                ids=np.asarray(ids, dtype=str),
                index=np.asarray(indices),
            )
        return result
    finally:
        model.train(leave_training)


class Experiment:
    def __init__(self, cfg, run_dir, device="cuda"):
        self.cfg = cfg
        self.run = Path(run_dir).resolve()
        self.device = torch.device(device)
        self.valid_dataset = None

    def seal(self, create):
        path = self.run / "resolved_config.json"
        expected = clean(self.cfg.to_dict())
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != expected:
                raise ValueError("Configuration differs from this run; use a new run directory")
        elif create:
            if self.run.exists() and any(self.run.iterdir()):
                raise ValueError("Refusing to write into an existing experiment directory")
            self.run.mkdir(parents=True, exist_ok=True)
            save_json(path, expected)
        else:
            raise FileNotFoundError("Run has no resolved_config.json")

    def build(self, training=True):
        configure_runtime(self.cfg)
        model = DREAM(self.cfg.model).to(self.device)
        if not training:
            return model, None, None, None
        loader = make_loader(self.cfg, "train", shuffle=True)
        opt = make_optimizer(model, self.cfg)
        return model, loader, opt, PaperSchedule(opt, self.cfg.training.epochs)

    def valid(self, model):
        loader = make_loader(
            self.cfg, "valid", self.cfg.training.validation_rate, dataset=self.valid_dataset
        )
        self.valid_dataset = loader.dataset
        return evaluate(
            model,
            self.cfg,
            "valid",
            self.cfg.training.validation_rate,
            loader,
            leave_training=self.cfg.dataset != "ch_sims",
        )

    def preflight(self):
        self.seal(create=True)
        if (self.run / "history.jsonl").exists():
            raise RuntimeError("Run already has training history")
        model, loader, opt, _ = self.build()
        out = model.training_objective(next(iter(loader)), split="train")
        if not all(torch.isfinite(v).all() for v in out.losses.values()):
            raise FloatingPointError("Nonfinite loss")
        out.losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        opt.zero_grad(set_to_none=True)
        metrics = self.valid(model)
        result = dict(
            status="passed",
            optimizer_steps=0,
            config_sha256=digest(self.run / "resolved_config.json"),
            valid_metrics=metrics,
        )
        save_json(self.run / "preflight.json", result)
        return result

    def _save_resume(self, model, loader, opt, scheduler, history, best_state, elapsed):
        warm = scheduler.state_dict()
        save_tensor(
            self.run / "last_resume.pt",
            dict(
                schema_version=1,
                config_sha256=digest(self.run / "resolved_config.json"),
                state_dict=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=warm,
                history=history,
                best_state=best_state,
                elapsed_sec=elapsed,
                dataset_mask_state=loader.dataset.mask_state_dict(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else None,
                numpy_rng=np.random.get_state(),
                python_rng=random.getstate(),
            ),
        )

    def _restore(self, model, loader, opt, scheduler):
        # Resume files contain Python and NumPy RNG states. Only resume your own local runs.
        state = torch.load(self.run / "last_resume.pt", map_location="cpu", weights_only=False)
        if state["schema_version"] != 1 or state["config_sha256"] != digest(
            self.run / "resolved_config.json"
        ):
            raise ValueError("Resume configuration mismatch")
        history = state["history"]
        if [r["epoch"] for r in history] != list(range(1, len(history) + 1)):
            raise ValueError("Invalid resume history")
        model.load_state_dict(state["state_dict"], strict=True)
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        loader.dataset.load_mask_state_dict(state["dataset_mask_state"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        return history, state["best_state"], state["elapsed_sec"]

    def _write_history(self, history):
        tmp = self.run / "history.jsonl.tmp"
        tmp.write_text(
            "".join(json.dumps(clean(r), allow_nan=False) + "\n" for r in history), encoding="utf-8"
        )
        tmp.replace(self.run / "history.jsonl")

    def train(self, resume=False):
        self.seal(create=False)
        pre = json.loads((self.run / "preflight.json").read_text(encoding="utf-8"))
        if pre["status"] != "passed" or pre["config_sha256"] != digest(
            self.run / "resolved_config.json"
        ):
            raise ValueError("Preflight configuration mismatch")
        if (self.run / "summary.json").exists():
            raise RuntimeError("Training is already complete")
        if not resume and (self.run / "history.jsonl").exists():
            raise RuntimeError("Use resume for an interrupted run")
        model, loader, opt, scheduler = self.build()
        history, best_state, elapsed0 = (
            self._restore(model, loader, opt, scheduler) if resume else ([], None, 0.0)
        )
        best = (
            selection_value(select_checkpoint(history, self.cfg), self.cfg)
            if best_state is not None
            else float("inf")
        )
        start = time.time()
        t = self.cfg.training
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for epoch in range(len(history) + 1, t.epochs + 1):
            model.train()
            sums = {}
            batches = 0
            lrs = [g["lr"] for g in opt.param_groups]
            for batch in loader:
                opt.zero_grad(set_to_none=True)
                out = model.training_objective(batch, split="train")
                loss = out.losses["total"]
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                opt.step()
                batches += 1
                for key, value in out.losses.items():
                    sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
            scheduler.step()
            metrics = self.valid(model)
            if not math.isfinite(float(metrics["Loss"])):
                raise FloatingPointError("Nonfinite validation loss")
            row = dict(
                epoch=epoch,
                learning_rates_used=lrs,
                train_loss=sums["total"] / batches,
                loss_terms={k: v / batches for k, v in sums.items()},
                valid_loss=metrics["Loss"],
                valid_metrics=clean(metrics),
                elapsed_sec=elapsed0 + time.time() - start,
            )
            value = selection_value(row, self.cfg)
            improved = epoch > t.select_after_epoch and value < best
            if improved:
                best = value
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append(row)
            if t.resume_interval and epoch % t.resume_interval == 0:
                self._save_resume(
                    model, loader, opt, scheduler, history, best_state, row["elapsed_sec"]
                )
            if improved:
                save_best(self.run, self.cfg, best_state, epoch)
            self._write_history(history)
            save_json(
                self.run / "status.json",
                dict(phase="training", epoch=epoch, best=best if best_state is not None else None),
            )
            print("EPOCH", json.dumps(clean(row), allow_nan=False), flush=True)
        selected = select_checkpoint(history, self.cfg)
        # A resume snapshot can precede the best-checkpoint write.
        save_best(self.run, self.cfg, best_state, selected["epoch"])
        summary = dict(
            status="training_complete",
            seed=self.cfg.seed,
            dataset=self.cfg.dataset,
            variant=self.cfg.variant,
            epochs_completed=t.epochs,
            best_epoch=selected["epoch"],
            selection=t.selection,
            selected_valid_metrics=selected["valid_metrics"],
            checkpoint_sha256=digest(self.run / "best.safetensors"),
        )
        save_json(self.run / "summary.json", summary)
        return summary

    def test(self):
        self.seal(create=False)
        if (self.run / "test").exists():
            raise RuntimeError("TEST output already exists; refusing to repeat it")
        summary = json.loads((self.run / "summary.json").read_text(encoding="utf-8"))
        history = [
            json.loads(s)
            for s in (self.run / "history.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        selected = select_checkpoint(history, self.cfg)
        if len(history) != self.cfg.training.epochs or selected["epoch"] != summary["best_epoch"]:
            raise ValueError("Training history/selection mismatch")
        checkpoint = self.run / "best.safetensors"
        if digest(checkpoint) != summary["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        model, _, _, _ = self.build(training=False)
        model.load_state_dict(load_file(str(checkpoint)), strict=True)
        valid = self.valid(model)
        if abs(float(valid["Loss"]) - selected["valid_loss"]) >= 1e-5:
            raise ValueError("Validation recheck differs")
        keys = CHINESE_KEYS if self.cfg.dataset == "ch_sims" else ENGLISH_KEYS
        if any(abs(float(valid[k]) - float(selected["valid_metrics"][k])) >= 5e-5 for k in keys):
            raise ValueError("Validation metric recheck differs")
        return evaluate_rates(
            model, self.cfg, self.run / "test", selected["epoch"], summary["checkpoint_sha256"]
        )


def save_best(folder, cfg, weights, epoch):
    temp = folder / "best.safetensors.tmp"
    meta = {"dataset": cfg.dataset, "seed": cfg.seed, "epoch": epoch, "variant": cfg.variant}
    save_file(
        {k: v.contiguous() for k, v in weights.items()},
        str(temp),
        metadata={"dream": json.dumps(meta)},
    )
    temp.replace(folder / "best.safetensors")


def calibration(dataset):
    if dataset != "mosei":
        return 0.0
    obj = json.loads((ROOT / "configs/assets/mosei_calibration.json").read_text(encoding="utf-8"))
    if obj["status"] != "frozen_from_validation" or obj["test_inspected_for_selection"]:
        raise ValueError("Expected a frozen VALID-only calibration")
    return float(obj["selected_bias"])


def load_release(cfg, path, device):
    """Strictly restore all trainable parameters, including the fine-tuned BERT."""
    path = Path(path)
    checksum = digest(path)
    with safe_open(str(path), framework="pt", device="cpu") as saved:
        meta = json.loads((saved.metadata() or {}).get("dream", "{}"))
        if (meta.get("dataset"), meta.get("seed"), meta.get("variant", "main")) != (
            cfg.dataset,
            cfg.seed,
            cfg.variant,
        ):
            raise ValueError("Dataset, seed or variant mismatch between config and checkpoint")
        shape = saved.get_slice("student.bert.embeddings.word_embeddings.weight").get_shape()
        if shape != [21128 if cfg.dataset == "ch_sims" else 30522, 768]:
            raise ValueError("Unexpected encoder dimensions")
    if "source_sha256" in meta:
        manifest = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
        record = manifest[cfg.dataset]
        if (
            checksum != record["sha256"]
            or meta["epoch"] != record["epoch"]
            or meta["source_sha256"] != record["source_sha256"]
        ):
            raise ValueError("File does not match the official release manifest")
    configure_runtime(cfg)
    model = DREAM(cfg.model, vocab_size=shape[0])
    state = load_file(str(path), device="cpu")
    # Transformers 4.30 saves the fixed [0, ..., 511] buffer. Some later
    # releases construct it in memory instead. Never ignore parameter mismatches.
    key = "student.bert.embeddings.position_ids"
    if key in state and key not in model.state_dict():
        if not torch.equal(state[key], torch.arange(512).unsqueeze(0)):
            raise ValueError("Unexpected BERT position IDs")
        del state[key]
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, meta, checksum


def evaluate_rates(model, cfg, dest, epoch, checksum, *, rates=None, save_predictions=False):
    """Reuse clean test features and regenerate the benchmark mask for each rate."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {dest}")
    dest.mkdir(exist_ok=True, parents=True)
    rates = cfg.test_rates if rates is None else rates
    loader = make_loader(cfg, "test", rates[0])
    if len(loader.dataset) != cfg.test_samples:
        raise ValueError(f"Expected {cfg.test_samples} test samples, got {len(loader.dataset)}")
    offset = calibration(cfg.dataset)
    curve = []
    for index, rate in enumerate(rates):
        if index:
            loader.dataset.set_rate(rate)
        raw, values = evaluate(model, cfg, "test", rate, loader=loader, capture=True)
        metrics = sentiment_scores(cfg.dataset, values["label"], values["prediction"] + offset)
        row = {"rate": rate, "n": len(values["label"]), "metrics": metrics}
        if offset:
            row["uncalibrated"] = {k: raw[k] for k in metric_keys(cfg.dataset)}
        if save_predictions:
            np.savez_compressed(
                dest / f"predictions_r{rate:g}.npz",
                **values,
                checkpoint_sha256=np.array(checksum),
                offset=np.array(offset),
            )
        curve.append(row)
        print(f"rate {rate:.1f}", json.dumps(clean(metrics)), flush=True)
    result = {
        "status": "complete",
        "method": "DREAM",
        "variant": cfg.variant,
        "dataset": cfg.dataset,
        "seed": cfg.seed,
        "checkpoint_epoch": epoch,
        "checkpoint_sha256": checksum,
        "offset": offset,
        "test_mean": {
            k: sum(r["metrics"][k] for r in curve) / len(curve) for k in metric_keys(cfg.dataset)
        },
        "by_rate": curve,
    }
    save_json(dest / "summary.json", result)
    return result


def standalone(cfg, path, device, dest, *, rates=None, save_predictions=False):
    model, meta, checksum = load_release(cfg, path, device)
    return evaluate_rates(
        model, cfg, dest, meta["epoch"], checksum, rates=rates, save_predictions=save_predictions
    )
