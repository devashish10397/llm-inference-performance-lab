# RTX 3050 Ti Matched Workload Results (Part 2)

## Environment

- NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4095.5 MiB
- NVIDIA driver 560.94 / compute capability 8.6
- Windows Python 3.12.2, PyTorch 2.14.1+cu126
- WSL2 Ubuntu 24.04.5
- vLLM 0.8.5.post1, PyTorch 2.6.0+cu124, GuideLLM 0.8.1
- Model: `openai-community/gpt2`, FP16

## Workloads

- SHORT: 32 prompt tokens, 32 output tokens
- LONG: 512 prompt tokens, 32 output tokens

Direct decode used KV cache enabled, one warm-up, and five measured runs per
workload. vLLM used `/v1/completions`, conservative 45% GPU-memory utilization,
`max_num_seqs=4`, and concurrency 1/2/4 for 60 seconds each.

## Outcomes

Both direct workloads completed with five successful runs and no errors or
incomplete requests. Every vLLM level had zero errors and no server crash/OOM.
Each timed vLLM level left active requests incomplete at the 60-second cutoff:
1, 2, and 4 at concurrency 1, 2, and 4 respectively.

The raw GuideLLM benchmark JSON/CSV files are removed after summary generation.
The retained `summary.csv` contains successful, errored, and incomplete counts,
TTFT/TPOT P50/P95, and throughput for every serving level.

## Direct results

| Workload | Prefill P50 | TPOT P50 | Output TPS P50 | Peak GPU |
|---|---:|---:|---:|---:|
| SHORT 32/32 | 18.11 ms | 15.07 ms | 64.49 | 256.99 MiB |
| LONG 512/32 | 38.96 ms | 18.01 ms | 52.17 | 320.41 MiB |

## vLLM results

| Workload | Concurrency | Successful | Errors | Incomplete | TTFT P50/P95 | TPOT P50/P95 | Output TPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| SHORT | 1 | 123 | 0 | 1 | 18.12 / 34.32 ms | 13.48 / 24.05 ms | 65.60 |
| SHORT | 2 | 132 | 0 | 2 | 48.98 / 61.59 ms | 29.02 / 33.47 ms | 70.40 |
| SHORT | 4 | 216 | 0 | 4 | 72.92 / 87.93 ms | 34.52 / 35.42 ms | 115.20 |
| LONG | 1 | 75 | 0 | 1 | 148.05 / 161.78 ms | 25.80 / 31.38 ms | 40.00 |
| LONG | 2 | 88 | 0 | 2 | 282.59 / 299.36 ms | 41.17 / 45.22 ms | 46.93 |
| LONG | 4 | 136 | 0 | 4 | 555.75 / 719.65 ms | 51.40 / 61.03 ms | 72.53 |

The incomplete requests are expected timing-cutoff cases from GuideLLM rather
than OOM or server failures. They are retained in the normalized summary and
the shared fit matrix as `PARTIAL_INCOMPLETE`.
