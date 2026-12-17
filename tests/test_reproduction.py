"""Small offline tests. No pretrained downloads or benchmark assets are required."""

import unittest
import io
import json
import pickle
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import numpy as np
import torch
from torch import nn
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cli import default_checkpoint, main, parser, resolve_config
from src.config import load_config
from src.data import Observations
from src.engine import calibration, load_release, select_checkpoint, save_best
from src.metrics import sentiment_scores
from src.model import DREAM, matched_deletion_regions
from src.schedule import PaperSchedule


def samples(cfg, n=6):
    rnd = np.random.RandomState(88)
    text = np.zeros((n, 3, 12), np.float32)
    text[:, 0, :8] = [101, 111, 120, 121, 122, 123, 124, 102]
    text[:, 1, :8] = 1
    result = {
        "text_bert": text,
        "id": [str(i) for i in range(n)],
        "regression_labels": np.linspace(-1, 1, n).astype("f"),
    }
    for name, width in (("audio", cfg.model.audio_dim), ("vision", cfg.model.vision_dim)):
        features = rnd.standard_normal((n, 19, width)).astype("f")
        features[:, 16:] = 0
        result[name] = features
        result[name + "_lengths"] = [16] * n
    return result


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(128, 768)

    def forward(self, input_ids, attention_mask, token_type_ids):
        return SimpleNamespace(last_hidden_state=self.emb(input_ids))


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / "configs/mosi.json")
        torch.set_num_threads(1)

    def test_conventions(self):
        y = np.asarray([-1.0, 0.0, 1.0])
        p = np.asarray([0.0, 0.0, 1.0])
        eng = sentiment_scores("mosi", y, p)
        self.assertEqual(eng["Non0_acc_2"], 1)
        self.assertAlmostEqual(eng["Has0_acc_2"], 0.6667)
        self.assertEqual(sentiment_scores("ch_sims", y, p)["Mult_acc_2"], 1)
        cuts = np.array([-0.7, -0.1, 0.1, 0.7], dtype="f")
        ch = sentiment_scores("ch_sims", cuts, np.array([-0.8, -0.5, 0.0, 0.6], dtype="f"))
        self.assertEqual(ch["Mult_acc_5"], 1)
        self.assertEqual(calibration("mosei"), 0.05)
        self.assertEqual(calibration("mosi"), 0)
        self.assertEqual(calibration("mosei", "lite"), 0)

    def test_data_and_masks(self):
        for key in ("mosi", "mosei", "ch_sims"):
            cfg = load_config(ROOT / f"configs/{key}.json")
            raw = samples(cfg)
            test = Observations(cfg, "test", 0.0, raw)
            np.testing.assert_equal(test[0]["text_m"].numpy(), raw["text_bert"][0])
            test.set_rate(0.7)
            expected = Observations(cfg, "test", 0.7, raw)
            for name in ["text_m", "audio_m", "vision_m"]:
                torch.testing.assert_close(test[3][name], expected[3][name])
            test.set_rate(1.0)
            self.assertEqual(test[0]["text_m"][0].tolist(), [101] + [100] * 6 + [102] + [0] * 4)
            self.assertEqual(test[0]["vision_m"].abs().sum(), 0)
            train = Observations(cfg, "train", samples=samples(cfg))
            state = train.mask_state_dict()
            expected = train[0]
            train.load_mask_state_dict(state)
            replay = train[0]
            for stream in ("text_m", "audio_m", "vision_m"):
                torch.testing.assert_close(replay[stream], expected[stream])

    def test_training_and_inference(self):
        from safetensors.torch import load_file

        with patch("src.model.BertModel.from_pretrained", return_value=TinyEncoder()):
            cfg = self.cfg
            model = DREAM(cfg.model)
        dataset = Observations(cfg, "train", samples=samples(cfg))
        batch = torch.utils.data.default_collate([dataset[i] for i in range(3)])
        model.train()
        for _ in range(3):
            model.zero_grad(set_to_none=True)
            loss = model.training_objective(batch, split="train").losses["total"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(
                all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            )
        model.eval()
        with torch.no_grad():
            direct = model({k: v for k, v in batch.items() if k != "labels"})
            report = model.evaluation_objective(batch, split="test")
            torch.testing.assert_close(direct, report.prediction)
        with TemporaryDirectory() as tmp:
            save_best(Path(tmp), cfg, model.state_dict(), 3)
            model.load_state_dict(load_file(str(Path(tmp) / "best.safetensors")), strict=True)

    def test_matching(self):
        torch.manual_seed(42)
        b = torch.zeros(6, 3, 16)
        b[:, 0, :14] = 105
        b[:, 0, 4] = 100
        a, c, pair, na, nc = matched_deletion_regions(b, b[:, 0] > 0, 0, 3)
        self.assertFalse((a[:, 0] | c[:, 0] | a[:, 13] | c[:, 13]).any())
        self.assertTrue(pair.any())
        self.assertTrue((na[pair] == nc[pair]).all())
        self.assertTrue((a.sum(1)[pair] == c.sum(1)[pair]).all())

    def test_schedule_and_selection(self):
        opt = torch.optim.Adam([nn.Parameter(torch.ones(1))], lr=0.01)
        schedule = PaperSchedule(opt, 20)
        seen = []
        for _ in range(5):
            seen.append(opt.param_groups[0]["lr"])
            opt.step()
            schedule.step()
        self.assertEqual(seen[:4], [0.0, 0.005, 0.01, 0.01])
        self.assertLess(seen[4], 0.01)
        history = [
            dict(epoch=i, valid_loss=x, valid_metrics={"MAE": y})
            for i, (x, y) in enumerate([(0.0, 0.0), (1.0, 0.6), (2.0, 0.5), (1.0, 0.5)], start=1)
        ]
        self.assertEqual(select_checkpoint(history, self.cfg)["epoch"], 2)
        self.assertEqual(
            select_checkpoint(history, load_config(ROOT / "configs/ch_sims.json"))["epoch"], 3
        )

    def test_default_paths_and_variants(self):
        args = parser()
        for key in ("mosi", "mosei", "ch_sims"):
            cfg = resolve_config(args.parse_args(["--dataset", key]))
            lite = resolve_config(args.parse_args(["--dataset", key, "--model", "lite"]))
            self.assertFalse(cfg.model.lite)
            self.assertEqual(lite.variant, "lite")
            self.assertEqual(cfg.model, replace(lite.model, lite=False))
            self.assertEqual(default_checkpoint(lite, ROOT), ROOT / "train/best.safetensors")
            manifest = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
            self.assertEqual(default_checkpoint(cfg, ROOT).name, manifest[key]["filename"])

    def test_lite_training_command(self):
        from safetensors.torch import load_file

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch(
                "src.model.BertModel.from_pretrained",
                side_effect=lambda *args, **kwargs: TinyEncoder(),
            ),
        ):
            root = Path(tmp)
            fixture = root / "features.pkl"
            fixture.write_bytes(
                pickle.dumps({k: samples(self.cfg) for k in ("train", "valid", "test")})
            )
            config = root / "small.json"
            config.write_text(
                json.dumps(
                    {
                        "model": {"hidden_dim": 16},
                        "training": {"epochs": 3, "batch_size": 3, "threads": 1},
                        "test_samples": 6,
                        "test_rates": [0.0, 0.5, 0.9],
                    }
                ),
                encoding="utf-8",
            )
            run = root / "lite"
            main(
                [
                    "--config",
                    str(config),
                    "--model",
                    "lite",
                    "--phase",
                    "train",
                    "--device",
                    "cpu",
                    "--data-path",
                    str(fixture),
                    "--run-dir",
                    str(run),
                ]
            )
            report = json.loads((run / "test/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(report["method"], "DREAM-Lite")
            self.assertEqual(report["variant"], "lite")
            self.assertEqual([r["rate"] for r in report["by_rate"]], [0.0, 0.5, 0.9])
            checkpoint = run / "best.safetensors"
            weights = load_file(str(checkpoint))
            self.assertIn("student.context.0.depthwise.0.weight", weights)
            self.assertFalse(any(key.startswith("student.temporal.") for key in weights))
            with self.assertRaisesRegex(ValueError, "variant mismatch"):
                load_release(self.cfg, checkpoint, "cpu")

    def test_full_run_and_resume(self):
        """Exercise the actual optimizer, masks and checkpoint selection with a small encoder."""
        from src.engine import Experiment
        from safetensors.torch import load_file

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch(
                "src.model.BertModel.from_pretrained",
                side_effect=lambda *args, **kwargs: TinyEncoder(),
            ),
        ):
            root = Path(tmp)
            fixture = root / "features.pkl"
            fixture.write_bytes(
                pickle.dumps({k: samples(self.cfg) for k in ("train", "valid", "test")})
            )
            cfg = replace(
                self.cfg,
                data=replace(self.cfg.data, path=str(fixture)),
                training=replace(
                    self.cfg.training, epochs=3, batch_size=3, resume_interval=1, threads=1
                ),
                test_samples=6,
                test_rates=(0.0, 0.5, 0.9),
            )
            direct = Experiment(cfg, root / "direct", "cpu")
            self.assertEqual(direct.preflight()["optimizer_steps"], 0)
            expected = direct.train()
            result = Experiment(cfg, direct.run, "cpu").test()
            self.assertEqual([row["rate"] for row in result["by_rate"]], list(cfg.test_rates))
            self.assertEqual(result["checkpoint_epoch"], expected["best_epoch"])
            self.assertEqual(result["checkpoint_sha256"], expected["checkpoint_sha256"])
            with self.assertRaises(RuntimeError):
                direct.test()

            resumed = Experiment(cfg, root / "interrupted", "cpu")
            resumed.preflight()
            # Stop after a snapshot, before its history and best weights are flushed.
            with patch.object(resumed, "_write_history", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    resumed.train()
            actual = Experiment(cfg, resumed.run, "cpu").train(resume=True)
            self.assertEqual(expected["best_epoch"], actual["best_epoch"])

            def history(folder):
                rows = (folder / "history.jsonl").read_text(encoding="utf-8").splitlines()
                return [json.loads(line)["valid_loss"] for line in rows]

            self.assertEqual(history(direct.run), history(resumed.run))
            before = load_file(str(direct.run / "best.safetensors"))
            after = load_file(str(resumed.run / "best.safetensors"))
            self.assertEqual(before.keys(), after.keys())
            self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))


if __name__ == "__main__":
    unittest.main()
