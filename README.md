# PyTorch inference benchmark

How much throughput can batching buy, and when does half precision help? This experiment trains a small convolutional network on handwritten digits, then compares inference speed, memory and prediction agreement using the same weights across all runs.

**On the tested CPU, FP32 processed 2.19× more images per second at batch 128 than at batch 1.** The median time to finish one batch rose from 0.056 ms to 3.144 ms. FP16 halved weight storage and preserved every predicted class, but ran slower at all four batch sizes.

![CPU inference throughput and median to 95th percentile batch latency for FP32 and FP16](results/roundtrip.svg)

**Follow-up experiment** · [How waiting for requests changes the batch choice](STREAM.md) compares two CNNs on changing inputs and models the response time of a single worker.

## CPU results

These measurements cover a request from a prepared FP32 input tensor in host memory to FP32 output scores in host memory. Each row summarises 150 completed requests on macOS arm64 with one PyTorch intra-op thread.

| Batch | FP32 images/s | FP32 median / p95 (ms) | FP16 images/s | FP16 median / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17,676 | 0.056 / 0.060 | 5,568 | 0.141 / 0.306 |
| 8 | 20,883 | 0.291 / 0.836 | 7,612 | 0.877 / 1.461 |
| 32 | 31,584 | 0.795 / 1.778 | 9,551 | 3.287 / 3.776 |
| 128 | 38,768 | 3.144 / 4.584 | 9,010 | 13.304 / 19.315 |

For example, with a 2 ms p95 compute budget, batch 32 delivered the highest measured throughput within budget. Batch 128 was faster in aggregate, but its p95 exceeded 4 ms. A service would also need to account for time spent waiting to fill a batch.

Both precisions classified **353 of 360 held-out images correctly (98.06%)**. The 38,282 parameters occupied 153,128 bytes in FP32 and 76,564 bytes in FP16. FP16 changed individual output scores by up to 0.01431 in absolute value, without changing the highest-scoring class on this test set.

[All measurements](results/results.csv) · [2,400 raw timings](results/samples.csv) · [Run metadata and weights checksum](results/run.json) · [Device-resident measurements](results/resident.svg)

## Reproduce the experiment

Use Python 3.11 and a virtual environment. The dataset ships with scikit-learn. Training starts from random weights and runs offline once dependencies are installed.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --devices cpu --output runs/cpu
python plot.py runs/cpu
python plot.py runs/cpu --scope resident
```

The tests check the data split, timing calculations, prediction comparisons, device selection, a short training run and the checked-in results. A second full training run in the recorded environment reproduced the weights checksum and the 353 correct classifications. Different hardware or library builds can change floating-point results and timings.

## How the experiment works

1. **Data and training.** Split the [8×8 Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) by class proportion into 1,437 training images and 360 test images. Divide pixel values by 16. Train two convolutional layers followed by max pooling and two linear layers on CPU for 32 epochs with seed 42, AdamW, an initial learning rate of 0.003, cosine decay and batches of 64.
2. **Correctness.** Copy the trained FP32 model into each target precision and device. Evaluate every test image, including the final partial batch. Compare predictions and logits against a single CPU FP32 reference pass over the test set. Reject non-finite outputs.
3. **Timing.** Use evaluation mode and PyTorch inference mode. Shuffle configuration order in each of three rounds. Run 15 warm-ups and 50 timed requests per configuration per round. Synchronise accelerators before timing begins and after each request. Calculate throughput as total images divided by total elapsed time. Compute median and p95 across the 150 individual batch times.
4. **Scope.** The `resident` measurement starts with inputs in the target precision on the target device. The `roundtrip` measurement includes any required input conversion, device transfers and return to FP32 host logits. Each request reuses the same first batch of held-out inputs. Both exclude training, data loading, queueing and network time.
5. **Memory.** Report parameter bytes separately from process memory. Process RSS is the largest end-of-round snapshot for each configuration and includes the interpreter, allocator and other tensors. CUDA reports peak tensor allocation across the timed and warm-up calls. MPS reports the largest end-of-round live tensor allocation.

The workload is deliberately small. Thread scheduling and CPU load can shift results between rounds. The two timing scopes run independently, so subtracting their timings would give an unreliable estimate of transfer overhead. For example, the FP32 resident measurements peaked at batch 32 while the round-trip measurements peaked at 128.

## Comparing with a GPU

Neither CUDA nor MPS was available during the measured run. The GPU paths still need validation on compatible hardware. With a matching PyTorch build, run one of the following commands to measure both the CPU baseline and the selected accelerator.

```sh
python benchmark.py --devices cuda --profile-cuda --output runs/cuda
python plot.py runs/cuda
```

```sh
python benchmark.py --devices mps --output runs/mps
python plot.py runs/mps
```

An unavailable device raises an error. Disable MPS CPU fallback for comparisons. The optional CUDA profile requires CUPTI access and records 20 extra FP32 forward passes at the largest selected batch size in `cuda_operators.csv`. Those profiling passes are excluded from the timing samples. Use `python benchmark.py --help` to change batch sizes, precisions, thread count or the number of rounds.
