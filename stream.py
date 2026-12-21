"""One-thread CPU inference on fixed and cycling inputs, plus a queue simulation."""

import argparse
import json
import math
import platform
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import sklearn
import torch
from torch import nn

import benchmark as bench

BATCHES = (1, 8, 32, 128)
RATES = (2000, 10000)
POLICIES = ("fixed", "cycling")
REQUESTS = 8192


def wide_network():
    """Double both convolution widths and the hidden layer of the reference CNN."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def batches(x, size, n, offset, policy):
    """Return sequential test locations and prepared inputs, wrapping at the end."""
    if policy not in POLICIES or not 1 <= size <= len(x):
        raise ValueError("Unknown input policy or invalid batch size")
    for i in range(n):
        start = (offset + i * size) % len(x) if policy == "cycling" else 0
        # x here is the held-out split only. Gather/copy is outside the timer.
        if start + size <= len(x):
            yield start, x[start : start + size]
        else:
            yield start, torch.cat((x[start:], x[: start + size - len(x)]))


@torch.inference_mode()
def measure(models, test, seed, rounds, repeats, warmup):
    x, y = test
    details, raw = {}, []
    for name, model in models.items():
        reference = model(x)
        for size in BATCHES:
            details[name, size] = bench.score(
                model, test, "cpu", torch.float32, size, reference
            )
    jobs = [
        (name, size, mode) for name in models for size in BATCHES for mode in POLICIES
    ]
    rng = random.Random(seed)
    for r in range(rounds):
        rng.shuffle(jobs)
        for name, size, mode in jobs:
            model = models[name]
            count = max(repeats, math.ceil(len(x) / (rounds * size)))
            for _, inputs in batches(x, size, warmup, 0, mode):
                model(inputs)
            for i, (start, inputs) in enumerate(
                batches(x, size, count, r * count * size, mode)
            ):
                t0 = perf_counter_ns()
                model(inputs)
                elapsed = perf_counter_ns() - t0
                raw.append(
                    dict(
                        model=name,
                        batch=size,
                        inputs=mode,
                        round=r + 1,
                        iteration=i + 1,
                        test_start=start,
                        elapsed_ns=elapsed,
                    )
                )
        print(f"Timing round {r + 1}/{rounds}", flush=True)
    return raw, details


def replay(arrivals_ms, size, service_ms):
    """One FIFO server. Complete fixed-size groups in order, no timeout."""
    arrivals = np.asarray(arrivals_ms, dtype=float)
    service = np.asarray(service_ms, dtype=float)
    if (
        size <= 0
        or arrivals.ndim != 1
        or service.ndim != 1
        or not len(arrivals)
        or len(arrivals) != size * len(service)
        or not np.all(np.isfinite(arrivals))
        or np.any(arrivals < 0)
        or np.any(np.diff(arrivals) < 0)
        or not np.all(np.isfinite(service))
        or np.any(service <= 0)
    ):
        raise ValueError(
            "Require sorted arrivals and a positive service time per full batch"
        )
    groups = arrivals.reshape(-1, size)
    ready = groups[:, -1]
    fill = ready[:, None] - groups
    backlog = np.empty(len(ready))
    free = 0.0
    for i, (end, cost) in enumerate(zip(ready, service)):
        backlog[i] = max(0.0, free - end)
        free = max(free, end) + cost
    total = fill + backlog[:, None] + service[:, None]
    return fill.ravel(), backlog.repeat(size), total.ravel()


def metrics(raw, seed, rates=RATES, requests=REQUESTS):
    by_config = defaultdict(list)
    for row in raw:
        key = row["model"], int(row["batch"]), row["inputs"]
        by_config[key].append(int(row["elapsed_ns"]))
    summary, simulation = [], []
    # Same arrival stream for every model and batch size at a given rate.
    gaps = np.random.default_rng(seed).exponential(size=requests).cumsum()
    for (name, size, mode), times in sorted(by_config.items()):
        stats = bench.summarize(times, size)
        summary.append(dict(model=name, batch=size, inputs=mode, **stats))
        if mode != "cycling":
            continue
        if requests % size:
            raise ValueError("Request count must be divisible by every batch size")
        # Common draw indices for both models and arrival rates at this batch size.
        sampled = (
            np.random.default_rng(seed + size).choice(times, requests // size) / 1e6
        )
        for rate in rates:
            fill, backlog, total = replay(gaps * (1000 / rate), size, sampled)
            load = rate * np.mean(times) / (size * 1e9)
            simulation.append(
                dict(
                    model=name,
                    batch=size,
                    arrivals_per_s=rate,
                    requests=requests,
                    offered_load=round(float(load), 5),
                    above_capacity=bool(load >= 1),
                    fill_p95_ms=round(float(np.percentile(fill, 95)), 6),
                    backlog_p95_ms=round(float(np.percentile(backlog, 95)), 6),
                    response_p50_ms=round(float(np.percentile(total, 50)), 6),
                    response_p95_ms=round(float(np.percentile(total, 95)), 6),
                    within_2ms_pct=round(float(100 * np.mean(total <= 2)), 4),
                )
            )
    return summary, simulation


def run(out, epochs=32, seed=42, rounds=3, repeats=50, warmup=15):
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train, test, tr, te = bench.load_split(seed)
    models = {}
    for name, factory in [("original", bench.network), ("wide", wide_network)]:
        print(f"Training {name}", flush=True)
        models[name] = bench.train(train, seed, epochs, factory=factory)
    raw, scores = measure(models, test, seed, rounds, repeats, warmup)
    summary, queue = metrics(raw, seed)
    for row in summary:
        row.update(scores[row["model"], row["batch"]])
    metadata = dict(
        os=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        torch=str(torch.__version__),
        device="cpu",
        dtype="fp32",
        intraop_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        dataset="sklearn.datasets.load_digits",
        train_images=len(tr),
        test_images=len(te),
        models={
            name: dict(
                parameters=sum(p.numel() for p in model.parameters()),
                weights_sha256=bench.checksum(model),
            )
            for name, model in models.items()
        },
        seed=seed,
        epochs=epochs,
        rounds=rounds,
        warmup_per_round=warmup,
        min_repeats_per_round=repeats,
        batches=BATCHES,
        input_policies=POLICIES,
        simulated_arrivals_per_s=RATES,
        simulated_requests=REQUESTS,
    )
    (out / "run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    bench.write_csv(out / "timings.csv", raw)
    bench.write_csv(out / "measured.csv", summary)
    bench.write_csv(out / "simulated.csv", queue)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/cpu-stream"),
        help="New directory to create. Existing runs are protected.",
    )
    args = parser.parse_args()
    run(args.output)
