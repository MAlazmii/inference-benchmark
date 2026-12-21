# When waiting changes the batch choice

**21 December 2026 · CPU measurements and a simulated request queue**

On the original classifier, a batch of 32 gave the highest throughput in this run. Its p95 compute time was 0.831 ms. With 10,000 simulated requests per second, p95 response time reached **3.906 ms**. Waiting for 32 requests to arrive took longer than running the model.

For an illustrative **2 ms p95 response target**, batch 8 was the largest tested size within budget at 10,000 requests per second. At 2,000 per second, only batch 1 met the target. Batch 1 also had the lowest simulated p95 at both rates. A higher throughput ceiling matters when more traffic arrives, but it says little about the wait for one prediction.

## Original model

Each row uses changing held-out images. The two measured columns come from a CPU timer. The two simulated columns include waiting for the batch to fill and for the worker to become available.

| Batch | Measured images/s | Measured batch p95 | Simulated response p95 at 2,000/s | Simulated response p95 at 10,000/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16,340 | 0.068 ms | **0.104 ms** | **0.258 ms** |
| 8 | 31,543 | 0.280 ms | 4.715 ms | **1.245 ms** |
| 32 | 46,198 | 0.831 ms | 16.722 ms | 3.906 ms |
| 128 | 43,786 | 3.477 ms | 63.719 ms | 15.141 ms |

**What changed with the inputs?** At batch 32, the fixed-input control reached 46,770 images/s and 0.771 ms p95 in the same experiment. Cycling through the held-out set gave 46,198 images/s and 0.831 ms. These are observations from one run. A change in CPU load or scheduling can shift the ordering. The earlier [fixed-input experiment](README.md#cpu-results) used a different timing scope and remains separate.

## Wider model

The second workload doubles both convolution widths and the hidden layer, increasing the parameter count from 38,282 to 151,306. On the same 360 test images it classified 354 correctly, one more than the original. A single seed on a small test set gives limited evidence about whether this accuracy difference will hold.

| Batch | Measured images/s | Measured batch p95 | Simulated response p95 at 2,000/s | Simulated response p95 at 10,000/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 11,338 | 0.095 ms | **0.161 ms** | **1.207 ms** |
| 8 | 17,240 | 0.484 ms | 4.893 ms | **1.351 ms** |
| 32 | 14,343 | 3.784 ms | 18.328 ms | 5.937 ms |
| 128 | 16,456 | 9.096 ms | 68.418 ms | 19.953 ms |

The wider model at batch 1 ran closer to its capacity. At 10,000 simulated requests per second, its p95 wait behind earlier work was 1.119 ms, compared with 0.195 ms for the original. Larger batches can trade some of that backlog for time spent filling a batch.

## Reproduce and audit

Use Python 3.11 and the existing [pinned dependencies](requirements.txt). The experiment runs offline once dependencies are installed. Select a fresh output directory for each run.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark test_stream
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python stream.py --output runs/cpu-stream
```

The audit recomputes every timing statistic and simulated row from the archived CPU samples. It checks the held-out schedule, weight checksum against the prior experiment, a hand-calculated queue example, invalid inputs, overload and a short training run. The logit and accuracy columns come from a separate full-test-set pass. Training again can change floating-point outputs on other systems.

[3,240 CPU timings](stream-results/timings.csv) · [Measured summaries](stream-results/measured.csv) · [Simulated summaries](stream-results/simulated.csv) · [Run settings and model checksums](stream-results/run.json) · [Code](stream.py) · [Tests](test_stream.py)

## Method and limits

- **Workloads.** Both models trained for 32 epochs on the same 1,437 images with seed 42, then ran in FP32 on macOS arm64 with PyTorch 2.11.0. Both PyTorch thread counts were set to one. The original model reproduced the earlier weights checksum. Changing the batch size preserved every predicted class relative to each model’s own full-test-set reference.
- **Inputs.** The control repeats the first batch. The cycling run walks all 360 held-out examples in split order and wraps at the end. A recorded start index identifies the first position within the test split. For a batch of size B, the next B positions beginning there are taken modulo 360.
- **Timing.** Three rounds shuffle the order of all 16 configurations. Each round uses 15 warm-ups followed by 120 timed passes for batch 1 and 50 for each larger size. Only the CPU forward call on a prepared tensor is timed. Throughput divides all timed images by total measured seconds. The p95 column is the 95th percentile of individual batch durations.
- **Queue.** Each scenario starts empty with one worker, first-in-first-out processing, 8,192 arrivals and a fixed batch size. Exponential interarrival times use seed 42. Each rate shares its arrival trace across models and batch sizes. Service times are sampled with replacement from that configuration’s cycling CPU timings, using seed 42 plus batch size. The worker starts when a full batch has arrived and the previous batch has finished. There is no timeout. The request count divides evenly by every tested size.
- **Response.** Each request waits for the last arrival in its batch, any outstanding work after that time, and the batch’s service time. Percentiles are computed from individual totals. Component percentiles cannot be added to recover the response percentile. Offered load is the arrival rate divided by measured capacity. At or above one, an unbounded queue cannot sustain a steady state.
- **Limits.** The simulation uses one seeded trace, assumes independent service times and excludes network, input preparation, routing and output delivery. A live service with variable batches, deadlines or multiple workers would need its own measurements. The wider CNN still uses 8×8 digits. All timings here are CPU-only.
