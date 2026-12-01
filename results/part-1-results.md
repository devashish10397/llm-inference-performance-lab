# Part 1: Original Two-Machine LLM Benchmark Results

## Executive summary

The optimized RTX 3050 Ti laptop campaign improved several GPT-2 workloads:

- Fixed batching at batch 8 reached 240.57 output tokens/s, 534.15% above batch 1.
- Cache-on 128-output KV-cache generation reduced P50 end-to-end latency by 42.16% versus cache-off.
- vLLM concurrency 8 reached 137.06 output tokens/s, 183.96% above concurrency 1.
- Sustained execution exposed a thermal/power bottleneck: temperature stayed at 91-97 C, the graphics clock stayed at 210 MHz, and P50 end-to-end latency became 1167.65 ms.

The RTX 5060 Ti GM700 desktop remained substantially faster:

- Direct PyTorch GPT-2: 167.64 output tokens/s.
- Fixed batch 8: 1253.88 output tokens/s.
- vLLM concurrency 16: 5539.43 output tokens/s.

The 128-token vLLM workload is not directly comparable with the 4-token direct and batching workloads. Part 2 addresses this limitation with matched workloads.

## Final optimized laptop table

| Experiment | Control | Optimized result | Improvement |
|---|---|---|---:|
| Fixed batching | Batch 1: 37.94 output tok/s | Batch 8: 240.57 output tok/s | +534.15% |
| KV cache, 32 output | Off: 971.09 ms E2E | On: 818.17 ms E2E | +15.75% |
| KV cache, 64 output | Off: 2198.71 ms E2E | On: 1645.28 ms E2E | +25.17% |
| KV cache, 128 output | Off: 5812.61 ms E2E | On: 3361.77 ms E2E | +42.16% |
| vLLM concurrency | C=1: 48.27 output tok/s | C=8: 137.06 output tok/s | +183.96% |
| Sustained execution | Short P50: 804.09 ms | Hot P50: 1167.65 ms | -45.21% |

## Laptop vs desktop throughput

| Scenario | RTX 3050 Ti | RTX 5060 Ti |
|---|---:|---:|
| Direct GPT-2, 4 prompt / 32 output | 39.80 output tok/s | 167.64 output tok/s |
| Fixed batch 8, 4 prompt / 32 output | 240.57 output tok/s | 1253.88 output tok/s |
| KV cache 128, cache-on, 4 prompt / 128 output | 38.08 output tok/s | 172.07 output tok/s |
| vLLM c=1, 128 prompt / 32 output | 48.27 output tok/s | 652.18 output tok/s |
| vLLM c=8, 128 prompt / 32 output | 137.06 output tok/s | 3768.27 output tok/s |

## Desktop-laptop gap

| Scenario | RTX 5060 Ti / RTX 3050 Ti throughput ratio |
|---|---:|
| Direct GPT-2 baseline | 4.21x |
| Fixed batch 8 | 5.21x |
| KV cache 128 on | 4.52x |
| vLLM c=1 | 13.51x |
| vLLM c=8 | 27.49x |

The vLLM ratios are not controlled runtime comparisons because the laptop and desktop used different vLLM/PyTorch/CUDA stacks and different GPU VRAM and architectures.

## Matched vLLM workload

The original vLLM workloads used the same GPT-2 model, FP16 precision, `/v1/completions` endpoint, 128 prompt tokens, 32 output tokens and 120-second concurrency runs.

## Prompt and tail-latency consistency

The machine-readable [methodology-consistency audit](machines/methodology-consistency.csv)
and [Markdown report](machines/methodology-consistency.md) separate captured
values from not-captured values instead of inferring tail metrics across
different workloads.

- Direct baseline and KV-cache runs captured P50/P95/P99 TTFT, TPOT and
  end-to-end latency.
- Fixed-batching runs captured batch-latency P50/P95/P99, but did not capture
  per-request TTFT/TPOT.
- The original vLLM runs used 128 prompt tokens and 32 output tokens; TTFT P50
  and P95 are available, while P99 is not consistently captured.
- Part 2 captured 32/32 and 512/32 matched workloads with P50/P95 TTFT and
  TPOT. Its P99 values remain not captured.
- All mismatches are reported as `n/c` (not captured), rather than assumed
  equal to P95 or copied from another prompt length.

| Machine | vLLM | vLLM Torch | vLLM CUDA | NVIDIA driver |
|---|---|---|---|---:|
| RTX 3050 Ti Laptop | 0.8.5.post1 | 2.6.0+cu124 | 12.4 | 560.94 |
| RTX 5060 Ti Desktop | 0.34.0 | 2.14.0+cu130 | 13.0 | 621.01 |

| Concurrency | Laptop TTFT P50 | Desktop TTFT P50 | Laptop TPS | Desktop TPS |
|---:|---:|---:|---:|---:|
| 1 | 43.74 ms | 11.30 ms | 48.27 | 652.18 |
| 2 | 77.25 ms | 17.27 ms | 70.40 | 1171.56 |
| 4 | 175.83 ms | 19.58 ms | 104.53 | 2160.11 |
| 8 | 287.72 ms | 24.27 ms | 137.06 | 3768.27 |
| 16 | Not captured | 39.75 ms | Not captured | 5539.43 |

## Latency and thermal comparisons

| Scenario | RTX 3050 Ti | RTX 5060 Ti |
|---|---:|---:|
| Direct TTFT P50 | 27.82 ms | 6.78 ms |
| Direct TPOT P50 | 24.63 ms | 5.85 ms |
| Direct E2E P50 | 804.09 ms | 190.89 ms |
| vLLM c=1 TTFT P50 | 43.74 ms | 11.30 ms |
| vLLM c=8 TTFT P50 | 287.72 ms | 24.27 ms |

| Machine | Temperature range | Power range | Sustained state |
|---|---:|---:|---|
| RTX 3050 Ti Laptop | 91-97 C | 19.16-24.10 W | 210 MHz graphics clock |
| RTX 5060 Ti Desktop | 38.36-58.96 C | 45.86-53.44 W | 2737-2760 MHz sustained |

The laptop's thermal result was a clear performance limitation: after warming,
it remained at 210 MHz and sustained P50 end-to-end latency increased 45.21%
versus the short baseline.

The desktop completed a separate 300-second KV-cache-on GPT-2 test with a
512-token prompt and 32 output tokens. It reached 1576 requests, P50 187.966 ms,
P95 193.477 ms and P99 202.477 ms. Baseline P50 was 189.425 ms and post-run P50
was 187.709 ms, so there was no sustained degradation (-0.77% versus baseline).
Full desktop artifacts: [GM700 thermal test](machines/gm700-desktop/thermal/README.md).

## Resource and power efficiency

A 60-second desktop run with a 512-token prompt and 32 output tokens reached
167.433 output tokens/s. Mean CPU utilization was 17.08%, P95 CPU utilization
was 20.38%, and mean system RAM use was 16.86 GiB. GPU utilization averaged
37.12%, GPU memory stayed at 1907-1922 MiB, and mean GPU board power was
48.666 W.

Measured GPU efficiency was 3.440 output tokens/s per GPU watt, or 3440.432
output tokens/kJ. These figures are workload-specific and should not be
interpreted as system-wall-power efficiency. Full desktop artifacts:
[GM700 resource profile](machines/gm700-desktop/resource-profile/README.md).

Acoustic noise was not captured because a calibrated microphone or SPL meter
was not used. Fan noise should remain `n/c` until a controlled dB(A)
measurement is available.

## Conclusion

The RTX 3050 Ti is usable for learning LLM inference internals and produces clear optimization signals. Fixed batching, KV-cache and vLLM concurrency improved laptop throughput and latency.

The desktop remained far ahead in raw throughput:

- 4.21x direct GPT-2 throughput
- 5.21x fixed-batch throughput
- 27.49x vLLM c=8 throughput

A 4 GB laptop GPU is sufficient for GPT-2 decoding, KV-cache experiments, fixed batching, short-context vLLM serving, thermal observation and learning scheduling concepts. It is not suitable for large models, stable high-throughput serving or quantized MLC benchmarking.

## MLC LLM status

MLC LLM was retried with CUDA 12.8 and CUDA 13.0 native paths. GPU-visible Torch and MLC imports segfaulted, and CPU-only imports could not load all required TVM runtime libraries. No MLC model was benchmarked.

## Reproduction

- [GM700 report](machines/gm700-desktop/README.md)
- [RTX 3050 Ti report](machines/rtx3050ti-laptop/README.md)
- [Laptop optimization report](machines/rtx3050ti-laptop/optimization/README.md)
- [Cross-machine summary](machines/gm700-desktop/comparison/summary.csv)
- [Optimization improvements](machines/rtx3050ti-laptop/optimization/improvements.csv)
- [Part 2 matched workload](part-2-matched-workloads.md)
