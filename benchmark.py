"""Offline inference experiment. No external data, weights or telemetry."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import psutil
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
SCOPES = ("resident", "roundtrip")


def availability():
    return {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }


def choose_devices(requested, available):
    if requested == ["auto"]:
        return [name for name, ready in available.items() if ready]
    for name in requested:
        if not available.get(name):
            raise ValueError(f"{name} unavailable. No CPU substitution was made.")
    return list(dict.fromkeys(["cpu", *requested]))


def load_split(seed):
    features, labels = load_digits(return_X_y=True)
    train_ids, test_ids = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
    )
    # The documented pixel range is 0–16. No statistics are fitted to test data.
    x = torch.from_numpy(features.astype(np.float32)).reshape(-1, 1, 8, 8) / 16
    y = torch.as_tensor(labels, dtype=torch.long)
    return (x[train_ids], y[train_ids]), (x[test_ids], y[test_ids]), train_ids, test_ids


def network():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


def train(data, seed, epochs, *, factory=network):
    torch.manual_seed(seed)
    model = factory()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    x, y = data
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(y)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
        schedule.step()
    return model.eval()


def checksum(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def sync_for(device):
    if device == "cuda":
        return torch.cuda.synchronize
    if device == "mps":
        return torch.mps.synchronize
    return lambda: None


def parameter_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def accuracy_stats(logits, target, reference):
    if logits.shape != reference.shape or logits.shape[0] != len(target):
        raise ValueError("Prediction and reference sizes differ")
    if not torch.isfinite(logits).all() or not torch.isfinite(reference).all():
        raise ValueError("Non-finite output detected")
    pred = logits.argmax(1)
    correct = int((pred == target).sum())
    return {
        "test_images": len(target),
        "correct": correct,
        "accuracy_pct": round(100 * correct / len(target), 4),
        "disagreements": int((pred != reference.argmax(1)).sum()),
        "max_abs_logit_delta": float((logits - reference).abs().max()),
    }


@torch.inference_mode()
def score(model, test, device, dtype, batch, reference):
    x, y = test
    logits = torch.cat(
        [
            model(chunk.to(device=device, dtype=dtype)).to("cpu", torch.float32)
            for chunk in x.split(batch)
        ]
    )
    return accuracy_stats(logits, y, reference)


def workload(model, batch_x, device, dtype, scope):
    if scope == "resident":
        resident_x = batch_x.to(device=device, dtype=dtype)
        return lambda: model(resident_x)
    if scope == "roundtrip":

        def run():
            # Include both copies and any type conversion, but no data loading.
            output = model(batch_x.to(device=device, dtype=dtype))
            return output.to(device="cpu", dtype=torch.float32)

        return run
    raise ValueError(scope)


@torch.inference_mode()
def sample(run, sync, warmup, repeats):
    for _ in range(warmup):
        run()
    sync()
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        run()
        sync()  # One completed request per measurement, even for async devices.
        times.append(perf_counter_ns() - start)
    return times


def summarize(times_ns, batch):
    if not times_ns or min(times_ns) <= 0 or batch <= 0:
        raise ValueError("Timing samples and batch size must be positive")
    p50, p95 = np.percentile(times_ns, [50, 95])
    return {
        "samples": len(times_ns),
        "p50_ms": round(p50 / 1e6, 6),
        "p95_ms": round(p95 / 1e6, 6),
        "images_per_s": round(batch * len(times_ns) * 1e9 / sum(times_ns), 2),
        "amortized_us_per_image": round(statistics.mean(times_ns) / (1000 * batch), 4),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def experiment(master, test, devices, precisions, batches, args):
    x, _ = test
    reference = master(x)
    process = psutil.Process()
    details, samples, memory = {}, defaultdict(list), defaultdict(list)
    raw = []
    # Shuffle blocks across rounds to reduce drift from cache and thermal state.
    rng = random.Random(args.seed)
    configs = [
        (d, p, b, s)
        for d in devices
        for p in precisions
        for b in batches
        for s in SCOPES
    ]
    for trial in range(1, args.rounds + 1):
        rng.shuffle(configs)
        for key in configs:
            device, precision, batch, scope = key
            dtype = DTYPES[precision]
            sync = sync_for(device)
            model = deepcopy(master).to(device=device, dtype=dtype).eval()
            score_key = device, precision, batch
            if score_key not in details:
                details[score_key] = score(model, test, device, dtype, batch, reference)
            run = workload(model, x[:batch], device, dtype, scope)
            sync()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            times = sample(run, sync, args.warmup, args.repeats)
            rss = process.memory_info().rss
            gpu_bytes = None
            if device == "cuda":
                gpu_bytes = torch.cuda.max_memory_allocated()
            elif device == "mps":
                gpu_bytes = torch.mps.current_allocated_memory()
            memory[key].append((rss, gpu_bytes, parameter_bytes(model)))
            samples[key].extend(times)
            raw.extend(
                dict(
                    device=device,
                    precision=precision,
                    batch=batch,
                    scope=scope,
                    round=trial,
                    iteration=i,
                    elapsed_ns=ns,
                )
                for i, ns in enumerate(times, 1)
            )
            del run, model
        print(f"Round {trial}/{args.rounds} complete", flush=True)
    rows = []
    for key in sorted(samples):
        device, precision, batch, scope = key
        rss, gpu, weights = zip(*memory[key])
        rows.append(
            dict(
                device=device,
                precision=precision,
                batch=batch,
                scope=scope,
                **summarize(samples[key], batch),
                **details[device, precision, batch],
                weights_bytes=weights[0],
                process_rss_bytes_after_max=max(rss),
                cuda_peak_tensor_bytes=max(gpu) if device == "cuda" else None,
                mps_live_tensor_bytes_after_max=max(gpu) if device == "mps" else None,
            )
        )
    return rows, raw


@torch.inference_mode()
def profile_cuda(model, test, batch, output):
    """Optional operator breakdown, kept out of timed runs."""
    from torch.profiler import ProfilerActivity, profile

    if ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("CUDA profiling unavailable. Check CUPTI access.")
    gpu_model = deepcopy(model).cuda().eval()
    inputs = test[0][:batch].cuda()
    for _ in range(10):
        gpu_model(inputs)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            gpu_model(inputs)
        torch.cuda.synchronize()
    rows = [
        dict(operator=e.key, calls=e.count, self_device_us=e.self_device_time_total)
        for e in prof.key_averages()
        if e.self_device_time_total > 0
    ]
    if not rows:
        raise RuntimeError("No GPU events captured by the profiler.")
    write_csv(output, sorted(rows, key=lambda r: -r["self_device_us"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices", nargs="+", default=["auto"], choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument(
        "--precisions", nargs="+", choices=DTYPES, default=["fp32", "fp16"]
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32, 128])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--profile-cuda", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if (
        min(
            args.threads,
            args.rounds,
            args.warmup,
            args.repeats,
            args.epochs,
            *args.batches,
        )
        < 1
    ):
        parser.error("Batch sizes, counts and thread settings must be positive.")
    available = availability()
    try:
        devices = choose_devices(args.devices, available)
    except ValueError as exc:
        parser.error(str(exc))
    if args.profile_cuda and "cuda" not in devices:
        parser.error("--profile-cuda requires a selected CUDA device")
    if "mps" in devices and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        parser.error("Disable MPS CPU fallback before benchmarking.")
    if "cuda" in devices:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(args.threads)
    train_set, test, train_ids, test_ids = load_split(args.seed)
    if max(args.batches) > len(test_ids):
        parser.error("Batch exceeds the number of test images.")
    batches = sorted(set(args.batches))
    precisions = list(dict.fromkeys(args.precisions))
    master = train(train_set, args.seed, args.epochs)
    metadata = {
        "dataset": "sklearn.datasets.load_digits",
        "train_images": len(train_ids),
        "test_images": len(test_ids),
        "seed": args.seed,
        "epochs": args.epochs,
        "parameters": sum(p.numel() for p in master.parameters()),
        "weights_sha256": checksum(master),
        "available": available,
        "devices": devices,
        "cuda_device": torch.cuda.get_device_name() if "cuda" in devices else None,
        "cuda_runtime": torch.version.cuda,
        "mps_built": torch.backends.mps.is_built(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "psutil": psutil.__version__,
        "pytorch_intraop_threads": torch.get_num_threads(),
        "rounds": args.rounds,
        "warmup_per_round": args.warmup,
        "samples_per_round": args.repeats,
        "precisions": precisions,
        "batches": batches,
        "scopes": list(SCOPES),
    }
    print(json.dumps(metadata, indent=2), flush=True)
    rows, raw = experiment(master, test, devices, precisions, batches, args)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    (out / "run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(out / "results.csv", rows)
    write_csv(out / "samples.csv", raw)
    if args.profile_cuda:
        profile_cuda(master, test, max(batches), out / "cuda_operators.csv")
    for row in rows:
        if row["scope"] == "roundtrip":
            print(
                *(
                    row[k]
                    for k in [
                        "device",
                        "precision",
                        "batch",
                        "p50_ms",
                        "p95_ms",
                        "images_per_s",
                        "accuracy_pct",
                        "disagreements",
                    ]
                )
            )


if __name__ == "__main__":
    main()
