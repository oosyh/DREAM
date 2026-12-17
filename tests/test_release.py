"""Exercise the download checks and compare summaries without using a network."""

import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download import fetch
from scripts.verify import compare


class ReleaseTests(unittest.TestCase):
    def test_download_is_atomic_and_checks_local_copies(self):
        blob = b"reference"
        record = {
            "filename": "test.safetensors",
            "sha256": hashlib.sha256(blob).hexdigest(),
            "bytes": len(blob),
            "url": "https://drive.google.com/file/d/test_id/view?usp=sharing",
        }

        def simulate(id, output, **kwargs):
            self.assertEqual(id, "test_id")
            self.assertEqual(kwargs["use_cookies"], False)
            Path(output).write_bytes(blob)
            return output

        with (
            TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"gdown": SimpleNamespace(download=simulate)}),
        ):
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                fetch(record, root, verify_only=True)
            with self.assertRaises(ValueError):
                fetch(dict(record, sha256="0" * 64), root)
            self.assertFalse(list(root.iterdir()))
            path, digest = fetch(record, root)
            self.assertEqual(digest, record["sha256"])
            self.assertEqual(fetch(record, root, verify_only=True)[1], digest)
            path.write_bytes(b"X" * len(blob))
            with self.assertRaises(ValueError):
                fetch(record, root)
            self.assertEqual(path.read_bytes(), b"X" * len(blob))

    def test_reference_metrics(self):
        meta = json.loads((ROOT / "checkpoints.json").read_text(encoding="utf-8"))
        ref = json.loads((ROOT / "results/seed1111.json").read_text(encoding="utf-8"))
        self.assertEqual(set(meta), {"mosi", "mosei", "ch_sims"})
        for dataset, record in meta.items():
            self.assertEqual(record["dataset"], dataset)
            self.assertEqual(record["seed"], 1111)
            self.assertRegex(record["sha256"], "^[a-f0-9]{64}$")
            self.assertEqual(len(ref[dataset]), 10)
            n = {"mosi": 686, "mosei": 4659, "ch_sims": 457}[dataset]
            report = dict(
                dataset=dataset,
                seed=1111,
                variant="main",
                status="complete",
                checkpoint_sha256=record["sha256"],
                checkpoint_epoch=record["epoch"],
                offset=0.05 if dataset == "mosei" else 0,
                by_rate=[
                    dict(rate=i / 10, n=n, metrics=dict(row)) for i, row in enumerate(ref[dataset])
                ],
            )
            self.assertEqual(compare(report, ref, meta), ([], []))
            report["by_rate"][0]["metrics"]["MAE"] += 0.005
            self.assertEqual(compare(report, ref, meta)[1], [(0, "MAE")])
            report["by_rate"][0]["metrics"]["MAE"] = float("nan")
            with self.assertRaises(ValueError):
                compare(report, ref, meta)
