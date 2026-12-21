"""Test the queue assumptions and independently check the archived input schedule."""

import csv
import itertools
import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import benchmark as bench
import stream


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "stream-results"


def read_csv(filename):
    with (RESULTS / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class StreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_input_wrap_and_fixed_inputs(self):
        x = torch.arange(5)
        cycling = list(stream.batches(x, 3, 3, 4, "cycling"))
        self.assertEqual(
            [t.tolist() for _, t in cycling], [[4, 0, 1], [2, 3, 4], [0, 1, 2]]
        )
        fixed = list(stream.batches(x, 3, 3, 4, "fixed"))
        self.assertEqual([t.tolist() for _, t in fixed], [[0, 1, 2]] * 3)
        for size, policy in [(0, "cycling"), (6, "fixed"), (1, "unknown")]:
            with self.assertRaises(ValueError):
                list(stream.batches(x, size, 1, 0, policy))

    def test_queue_fill_backlog_and_idle(self):
        # Batches are ready at 1, 3 and 11. The first finishes at 5.
        fill, backlog, total = stream.replay([0, 1, 2, 3, 9, 11], 2, [4, 1, 2])
        np.testing.assert_array_equal(fill, [1, 0, 1, 0, 2, 0])
        np.testing.assert_array_equal(backlog, [0, 0, 2, 2, 0, 0])
        np.testing.assert_array_equal(total, [5, 4, 4, 3, 4, 2])

    def test_queue_rejects_invalid_inputs(self):
        for args in [
            ([], 1, []),
            ([0], 2, [1]),
            ([1, 0], 2, [1]),
            ([0], 0, [1]),
            ([0], 1, [0]),
            ([0], 1, [np.inf]),
            ([np.nan], 1, [3]),
            ([-1], 1, [1]),
        ]:
            with self.assertRaises(ValueError):
                stream.replay(*args)

    def test_single_request_batches_and_overload(self):
        raw = [dict(model="check", batch=1, inputs="cycling", elapsed_ns=2_000_000)]
        _, simulated = stream.metrics(raw, 42, [1000], 1024)
        row = simulated[0]
        self.assertEqual(row["offered_load"], 2.0)
        self.assertTrue(row["above_capacity"])
        self.assertEqual(row["fill_p95_ms"], 0)
        self.assertGreater(row["response_p95_ms"], 2)

    def test_wider_model_and_timing_smoke(self):
        train, test, *_ = bench.load_split(42)
        model = bench.train(train, 42, epochs=1, factory=stream.wide_network)
        checksum = bench.checksum(model)
        raw, details = stream.measure(
            {"wide": model}, test, seed=42, rounds=1, repeats=1, warmup=1
        )
        self.assertEqual({r["inputs"] for r in raw}, {"fixed", "cycling"})
        self.assertEqual({r["batch"] for r in raw}, set(stream.BATCHES))
        self.assertTrue(all(r["elapsed_ns"] > 0 for r in raw))
        self.assertEqual({d["test_images"] for d in details.values()}, {360})
        self.assertEqual(bench.checksum(model), checksum)

    def test_refuse_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                stream.run(Path(directory))

    def test_archive_and_replay(self):
        meta = json.loads((RESULTS / "run.json").read_text())
        original = json.loads((ROOT / "results" / "run.json").read_text())
        self.assertEqual(
            meta["models"]["original"]["weights_sha256"], original["weights_sha256"]
        )
        self.assertEqual(meta["intraop_threads"], 1)
        self.assertEqual(meta["interop_threads"], 1)
        for name, factory in [
            ("original", bench.network),
            ("wide", stream.wide_network),
        ]:
            self.assertEqual(
                sum(p.numel() for p in factory().parameters()),
                meta["models"][name]["parameters"],
            )
        raw = read_csv("timings.csv")
        groups = defaultdict(list)
        for row in raw:
            groups[row["model"], int(row["batch"]), row["inputs"]].append(row)
        self.assertEqual(
            set(groups),
            set(
                itertools.product(
                    meta["models"], meta["batches"], meta["input_policies"]
                )
            ),
        )
        n = meta["test_images"]
        for (_, size, policy), rows in groups.items():
            per_round = max(
                meta["min_repeats_per_round"], int(np.ceil(n / (meta["rounds"] * size)))
            )
            self.assertEqual(len(rows), per_round * meta["rounds"])
            positions = set()
            for index, row in enumerate(rows):
                self.assertEqual(int(row["round"]), index // per_round + 1)
                self.assertEqual(int(row["iteration"]), index % per_round + 1)
                start = int(row["test_start"])
                self.assertEqual(start, 0 if policy == "fixed" else index * size % n)
                positions.update((start + i) % n for i in range(size))
            self.assertEqual(len(positions), n if policy == "cycling" else size)

        measured, simulation = stream.metrics(
            raw,
            meta["seed"],
            meta["simulated_arrivals_per_s"],
            meta["simulated_requests"],
        )
        for derived, saved in zip(measured, read_csv("measured.csv"), strict=True):
            for field, value in derived.items():
                self.assertEqual(str(value), saved[field])
            self.assertEqual(int(saved["test_images"]), n)
            self.assertAlmostEqual(
                float(saved["accuracy_pct"]), 100 * int(saved["correct"]) / n, places=4
            )
            self.assertEqual(int(saved["disagreements"]), 0)
        for derived, saved in zip(simulation, read_csv("simulated.csv"), strict=True):
            self.assertEqual({k: str(v) for k, v in derived.items()}, saved)


if __name__ == "__main__":
    unittest.main()
