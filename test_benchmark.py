"""Unit checks plus an audit of every row in the published run."""

import csv
import itertools
import json
import unittest
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch

import benchmark as bench


class LogicTests(unittest.TestCase):
    def test_split_is_stratified_disjoint_and_seeded(self):
        train, test, tr, te = bench.load_split(42)
        self.assertEqual((len(tr), len(te)), (1437, 360))
        self.assertFalse(set(tr) & set(te))
        self.assertEqual(len(set(tr) | set(te)), 1797)
        self.assertTrue((te == bench.load_split(42)[3]).all())
        for x, y in [train, test]:
            self.assertEqual(set(y.tolist()), set(range(10)))
            self.assertEqual(tuple(x.shape[1:]), (1, 8, 8))
            self.assertGreaterEqual(x.min().item(), 0)
            self.assertLessEqual(x.max().item(), 1)

    def test_device_selection_rejects_missing_backends(self):
        available = {"cpu": True, "cuda": False, "mps": True}
        self.assertEqual(bench.choose_devices(["auto"], available), ["cpu", "mps"])
        self.assertEqual(bench.choose_devices(["mps"], available), ["cpu", "mps"])
        with self.assertRaises(ValueError):
            bench.choose_devices(["cuda"], available)

    def test_scope_and_warmup(self):
        counts = [0, 0]

        def op():
            counts[0] += 1

        def sync():
            counts[1] += 1

        timings = bench.sample(op, sync, warmup=3, repeats=20)
        self.assertEqual(len(timings), 20)
        self.assertEqual(counts, [23, 21])
        x = torch.tensor([3.0], dtype=torch.float32)
        for scope, expected in [
            ("resident", torch.float16),
            ("roundtrip", torch.float32),
        ]:
            run = bench.workload(torch.nn.Identity(), x, "cpu", torch.float16, scope)
            self.assertEqual(run().dtype, expected)

    def test_known_timings(self):
        stats = bench.summarize([1_000_000, 1_000_000, 4_000_000], 4)
        self.assertEqual(stats["images_per_s"], 2000)
        self.assertEqual(stats["p50_ms"], 1)
        self.assertEqual(stats["p95_ms"], 3.7)
        self.assertEqual(stats["amortized_us_per_image"], 500)
        for invalid in [[], [0], [-1]]:
            with self.assertRaises(ValueError):
                bench.summarize(invalid, 1)

    def test_accuracy_is_distinct_from_agreement(self):
        ref = torch.tensor([[1.0, 2.0], [4.0, 3.0]])
        logits = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
        target = torch.tensor([1, 1])
        stats = bench.accuracy_stats(logits, target, ref)
        self.assertEqual(stats["accuracy_pct"], 100)
        self.assertEqual(stats["disagreements"], 1)
        with self.assertRaises(ValueError):
            bench.accuracy_stats(logits * float("nan"), target, ref)

    def test_smoke_including_final_partial_batch(self):
        torch.set_num_threads(1)
        train, test, _, _ = bench.load_split(42)
        net = bench.train(train, 42, epochs=1)
        digest = bench.checksum(net)
        args = SimpleNamespace(seed=42, rounds=2, warmup=2, repeats=3)
        rows, raw = bench.experiment(net, test, ["cpu"], ["fp32", "fp16"], [32], args)
        self.assertEqual(len(rows), 4)
        self.assertEqual(len(raw), 24)
        self.assertEqual({r["test_images"] for r in rows}, {360})
        self.assertEqual({r["weights_bytes"] for r in rows}, {76564, 153128})
        self.assertEqual(bench.checksum(net), digest)
        self.assertTrue(
            all(r["disagreements"] == 0 for r in rows if r["precision"] == "fp32")
        )

    def test_published_data(self):
        path = Path(__file__).parent / "results"
        meta = json.loads((path / "run.json").read_text())

        def key(row):
            return row["device"], row["precision"], int(row["batch"]), row["scope"]

        with (path / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = set(
            itertools.product(
                meta["devices"], meta["precisions"], meta["batches"], meta["scopes"]
            )
        )
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(set(map(key, rows)), expected)
        samples = defaultdict(dict)
        with (path / "samples.csv").open() as f:
            for r in csv.DictReader(f):
                index = int(r["round"]), int(r["iteration"])
                trial = samples[key(r)]
                self.assertNotIn(index, trial)
                trial[index] = int(r["elapsed_ns"])
        self.assertEqual(set(samples), expected)
        expected_ids = set(
            itertools.product(
                range(1, meta["rounds"] + 1), range(1, meta["samples_per_round"] + 1)
            )
        )
        for row in rows:
            trial = samples[key(row)]
            self.assertEqual(set(trial), expected_ids)
            for name, value in bench.summarize(
                list(trial.values()), int(row["batch"])
            ).items():
                self.assertEqual(float(row[name]), value, (key(row), name))
            acc = 100 * int(row["correct"]) / meta["test_images"]
            self.assertAlmostEqual(float(row["accuracy_pct"]), acc, places=4)
            self.assertGreater(int(row["process_rss_bytes_after_max"]), 0)


if __name__ == "__main__":
    unittest.main()
