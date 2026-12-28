"""CPU checks on generated signals. No downloads or private fixtures."""
import hashlib
import io
import json
import pickle
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import main
from audit_grabmyo import decode
from compare_results import compare
from configs import CONFIGS
from prepare_grabmyo import read_record
from twofix import ClassStatistics, Encoder, RandomKernels, load_tasks, train_encoder
from twofix.arrays import read_array
from twofix.data import check_grabmyo_version


class TestTwoFix(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.rng = np.random.default_rng(7)
        torch.set_num_threads(1)

    def test_stream_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "UWave"
            folder.mkdir()
            for split, count in (("train", 12), ("test", 3)):
                y = np.repeat(np.arange(8), count)
                x = self.rng.normal(size=(len(y), 64, 3))
                for name, array in (("state", y), ("x", x)):
                    (folder / f"{name}_{split}.pkl").write_bytes(pickle.dumps(array, protocol=4))
            order, tasks = load_tasks("uwave", 1, temp)
            self.assertEqual(order, [7, 2, 1, 6, 0, 4, 3, 5])
            self.assertEqual([(len(t.y_train), len(t.y_val), len(t.y_test)) for t in tasks],
                             [(20, 4, 6)] * 4)
            cfg = dict(CONFIGS["uwave"], n_kernels=16)
            cfg["train"] = dict(cfg["train"], width=4, schedule="step")
            with patch.dict(CONFIGS, uwave=cfg), patch.object(
                main, "train_encoder", partial(train_encoder, max_epochs=2)
            ):
                result = main.run("uwave", 1, temp, "cpu")
            matrix = np.asarray(result["accuracy"])
            self.assertEqual(matrix.shape, (4, 4))
            self.assertTrue(np.isfinite(matrix).all())
            self.assertAlmostEqual(result["average_accuracy"], matrix[-1].mean(), places=3)
            self.assertAlmostEqual(result["average_forgetting"],
                                   (matrix.max(0) - matrix[-1])[:-1].mean(), places=3)

    def test_covariance_and_order(self):
        classes = [torch.randn(12, 5, dtype=torch.double) + i for i in range(4)]
        x = torch.cat(classes)
        for beta in [0.7, 1]:
            def fit(seq):
                stats = ClassStatistics(0.5, 0.1, beta, 1)
                for i in seq:
                    stats.add_class(classes[i])
                return stats
            a = fit([0, 1, 2, 3])
            b = fit([0, 1, 3, 2])
            torch.testing.assert_close(a.scores(x), b.scores(x)[:, [0, 1, 3, 2]])
            self.assertEqual(a.size(), 4 * 5 + (1 if beta == 1 else 4) * 15)

    def test_feature_modes(self):
        x = self.rng.normal(size=(12, 64, 3))
        encoder = Encoder(3, width=4).eval()
        base = encoder.features(x)
        extended = encoder.features(x, include_std=True)
        self.assertEqual(extended.shape[1], 2 * base.shape[1])
        torch.testing.assert_close(extended[:, :base.shape[1]], base)
        a, b = [RandomKernels(x, 16, seed=31, device="cpu").features(x) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_array_format(self):
        for protocol in (4, 5):
            x = np.arange(7)
            np.testing.assert_array_equal(read_array(io.BytesIO(pickle.dumps(x, protocol=protocol))), x)
        with self.assertRaises(pickle.UnpicklingError):
            read_array(io.BytesIO(pickle.dumps(Path("unexpected"))))

    def test_binary_reader(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trial"
            path.with_suffix(".hea").write_text("trial 1 2048 2\ntrial.dat 16 2(0)/mV 16 0 3544 8162 0 F1\n")
            raw = bytes.fromhex("D8 0D 0A 12")
            path.with_suffix(".dat").write_bytes(raw)
            np.testing.assert_array_equal(read_record(path)[:, 0], [1772, 2309])
            self.assertEqual(decode(raw.replace(b"\r\n", b"\n"))[0, 0], 2776)
            path.with_suffix(".dat").write_bytes(raw[:-1] + b"\x13")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_record(path)

    def test_reference_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = dict(dataset="example", seed=1, class_order=[0, 1],
                       grabmyo_version=None, average_accuracy=90.0, average_forgetting=1.0)
            reference = folder / "reference.csv"
            reference.write_text("dataset,version,seed,average_accuracy,average_forgetting,class_order\n"
                                 "example,,1,90,1,0 1\n")
            path = folder / "example_seed1.json"
            with patch("compare_results.REFERENCE", reference), patch("builtins.print"):
                self.assertFalse(compare(folder, 0.0001))
                path.write_text(json.dumps(row))
                self.assertTrue(compare(folder, 0.0001))
                path.write_text(json.dumps(dict(row, class_order=[1, 0])))
                self.assertFalse(compare(folder, 0.0001))
                path.write_text(json.dumps(dict(row, average_accuracy=89.5)))
                self.assertFalse(compare(folder, 0.0001))

    def test_version_mismatch(self):
        x = np.arange(4, dtype="<f8")
        with patch.dict("twofix.data._PREFIXES", train={"tscil": hashlib.sha256(x).hexdigest()}):
            with self.assertRaisesRegex(ValueError, "matches tscil"):
                check_grabmyo_version(x, "train", "rebuilt")
            check_grabmyo_version(x, "train", "tscil")
