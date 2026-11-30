# Laptop and Desktop LLM Inference Results

## Executive summary

The optimized RTX 3050 Ti laptop campaign improved several GPT-2 workloads:

- Fixed batching at batch 8 reached 240.57 output tokens/s, 534.15% above
  batch 1.
- Cache-on 128-output KV-cache generation reduced P50 end-to-end latency
  by 42.16% versus cache-off.
- vLLM concurrency 8 reached 137.06 output tokens/s, 183.96% above
  concurrency 1.
- Sustained execution exposed a thermal/power bottleneck: temperature
  stayed at 91-97 C, the graphics clock stayed at 210 MHz, and the P50
  end-to-end latency became 1167.65 ms.

The RTX 5060 Ti GM700 desktop remained substantially faster in the
direct and serving workloads:

- Direct PyTorch GPT-2: 167.64 output tokens/s.
- Fixed batch 8: 1253.88 output tokens/s.
- vLLM concurrency 16: 5539.43 output tokens/s.

The desktop's advantage is broad, but the 128-token vLLM workload is not
directly comparable to the 4-token direct PyTorch and batching workloads.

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

The vLLM ratios are not controlled runtime comparisons because the laptop
and desktop used different vLLM/PyTorch/CUDA stacks, and the desktop had
more VRAM and newer GPU architecture. They are useful as observed results,
not universal hardware scaling factors.

## Matched vLLM workload

The vLLM workloads are workload-matched:

- Model: GPT-2
- Precision: FP16
- Endpoint: `/v1/completions`
- Prompt: 128 synthetic tokens
- Output: 32 tokens
- Duration: 120 seconds per concurrency level
- Concurrency: 1, 2, 4, 8 and 16
- Error requirement: zero errored requests

The runtime stacks are not fully matched:

| Machine | vLLM | vLLM Torch | vLLM CUDA | NVIDIA driver |
|---|---|---|---|---:|
| RTX 3050 Ti Laptop | 0.8.5.post1 | 2.6.0+cu124 | 12.4 | 560.94 |
| RTX 5060 Ti Desktop | 0.34.0 | 2.14.0+cu130 | 13.0 | 621.01 |

Matched concurrency results:

| Concurrency | Laptop TTFT P50 | Desktop TTFT P50 | Laptop TPS | Desktop TPS |
|---:|---:|---:|---:|---:|
| 1 | 43.74 ms | 11.30 ms | 48.27 | 652.18 |
| 2 | 77.25 ms | 17.27 ms | 70.40 | 1171.56 |
| 4 | 175.83 ms | 19.58 ms | 104.53 | 2160.11 |
| 8 | 287.72 ms | 24.27 ms | 137.06 | 3768.27 |
| 16 | Not captured | 39.75 ms | Not captured | 5539.43 |

## Latency comparison

| Scenario | RTX 3050 Ti | RTX 5060 Ti |
|---|---:|---:|
| Direct TTFT P50 | 27.82 ms | 6.78 ms |
| Direct TPOT P50 | 24.63 ms | 5.85 ms |
| Direct E2E P50 | 804.09 ms | 190.89 ms |
| vLLM c=1 TTFT P50 | 43.74 ms | 11.30 ms |
| vLLM c=8 TTFT P50 | 287.72 ms | 24.27 ms |

The laptop's optimized batching and KV-cache improvements are meaningful,
but the short, cool desktop run still had lower TTFT and TPOT.

## Thermal and power

| Machine | Temperature range | Power range | Sustained state |
|---|---:|---:|---|
| RTX 3050 Ti Laptop | 91-97 C during sustained test | 19.16-24.10 W | 210 MHz graphics clock |
| RTX 5060 Ti Desktop | 37.18-44.18 C KV telemetry | 6.01-50.78 W | No sustained thermal test |

The laptop's thermal result is the clearest performance limitation:
after warming, the GPU remained at 210 MHz and the sustained P50 end-to-end
latency increased 45.21% relative to the short baseline.

## Matched workload (Part 2): prefill vs decode

Reviewer feedback on the original writeup pointed out that the direct-decode
experiments (baseline, KV-cache, batching) used a 4-token placeholder prompt
while the vLLM experiments used a 128-token prompt, so the two paths were
never actually comparable, and prefill (prompt processing) time was never
reported separately from decode (token generation) time.

This section re-runs both paths on identical workloads:

- **SHORT**: 32 prompt tokens, 32 output tokens
- **LONG**: 512 prompt tokens, 32 output tokens (same output cap, so only
  prompt length changes)
- **direct_decode**: `src/inference/kv_cache.py --mode on`, one in-flight
  request, PyTorch eager decode with KV-cache enabled, 5 measured runs
- **vllm_served**: vLLM 0.34.0 behind GuideLLM at concurrency 1 (the
  apples-to-apples single-stream point; concurrency 2 and 4 were also
  captured for context)

Full detail: [`results/machines/gm700-desktop/matched-workload/`](machines/gm700-desktop/matched-workload/README.md).

### Fit matrix

Every `(machine, path, workload)` cell gets an explicit outcome instead of
being silently dropped. Full file:
[`results/machines/matched-workload-fit-matrix.csv`](machines/matched-workload-fit-matrix.csv).

| Machine | Path | Workload | Status | Notes |
|---|---|---|---|---|
| gm700-desktop | direct_decode | short | OK | Single in-flight request, KV-cache on |
| gm700-desktop | direct_decode | long | OK | Single in-flight request, KV-cache on |
| gm700-desktop | vllm_served | short | OK | Concurrency 1/2/4, zero errors |
| gm700-desktop | vllm_served | long | OK | Concurrency 1/2/4, zero errors |
| rtx3050ti-laptop | direct_decode | short/long | NOT_ATTEMPTED | Pending; see reproduction command in the fit matrix CSV |
| rtx3050ti-laptop | vllm_served | short/long | NOT_ATTEMPTED | Pending; see reproduction command in the fit matrix CSV |

The laptop rows are an honest gap, not an omission: the tooling and scenario
files are committed and ready, but the runs have not been executed on that
machine yet. Re-running `python -m src.analysis.matched_workload --root
results/machines/rtx3050ti-laptop` after they are will flip those rows to `OK`
automatically.

### Desktop results: prefill scales with prompt length, decode does not

| Path | Workload | Prefill/TTFT P50 | Decode/TPOT P50 |
|---|---|---:|---:|
| direct_decode | short (32 prompt) | 6.94 ms | 5.70 ms |
| direct_decode | long (512 prompt) | 8.19 ms (+18.1%) | 5.78 ms (+1.3%) |
| vllm_served c=1 | short (32 prompt) | 8.46 ms | 1.36 ms |
| vllm_served c=1 | long (512 prompt) | 11.55 ms (+36.5%) | 1.51 ms (+10.9%) |

Charts: [`prefill_scaling.png`](machines/gm700-desktop/matched-workload/prefill_scaling.png),
[`decode_scaling.png`](machines/gm700-desktop/matched-workload/decode_scaling.png).

The concept the reviewer asked about does show up clearly on this GPU: a
16x longer prompt (32 to 512 tokens) moves prefill/TTFT noticeably in both
paths, while decode/TPOT barely moves, because decode cost is paid per output
token and the output cap did not change. That separation holds whether the
request goes through a raw PyTorch forward pass or through a served vLLM
endpoint.

What differs between the two paths is where the time goes:

- vLLM's decode step is **3.8-4.2x faster per token** than the direct eager
  PyTorch decode loop (1.36-1.51 ms vs 5.70-5.78 ms), the expected benefit of
  paged attention and a compiled serving engine.
- vLLM's prefill/TTFT is **1.2-1.4x slower** than the direct path at the same
  prompt length, most likely HTTP and request-scheduling overhead that a
  single raw forward pass does not pay.

In other words: for a model this small, the serving engine's advantage is a
decode-side effect, not a prefill-side one. A write-up that only reports
end-to-end latency would have hidden that distinction.

### A methodology caveat worth reporting, not hiding

GuideLLM flagged every concurrency level in both workloads with the same
warning: *"mean generation delay was 4-5% of mean time to first token;
likely bottlenecked by the data generation."* GPT-2 on this GPU is fast
enough that the benchmark client's own synthetic-prompt generation is
measurably competing with the server for time at these latencies. The
numbers above are still valid medians, but absolute concurrency throughput
figures from this client should not be read as a hard ceiling on the server.

### What is still outstanding

- Laptop-side SHORT/LONG runs (direct and vLLM) are not captured yet; see the
  fit matrix and the reproduction steps in
  [`matched-workload/README.md`](machines/gm700-desktop/matched-workload/README.md).
- The pre-existing laptop vLLM numbers elsewhere in this report come from two
  different capture runs for the same nominal 128/32 workload: the main
  [`vllm/summary.csv`](machines/rtx3050ti-laptop/vllm/summary.csv) swept
  concurrency up to 16, while the
  [`optimization/vllm/summary.csv`](machines/rtx3050ti-laptop/optimization/vllm/summary.csv)
  run used in the "Matched vLLM workload" table above deliberately stopped at
  concurrency 8 and reports different absolute TTFT values for the same
  concurrency levels. Neither file is wrong, but they are two separate runs,
  not one, and should not be mixed without saying so - which is exactly the
  kind of mismatch this section exists to catch.

## Conclusion

The RTX 3050 Ti laptop is usable for learning inference internals and
produces clear optimization signals. Fixed batching, KV-cache and vLLM
concurrency all improved laptop throughput and latency.

The laptop is still far behind the RTX 5060 Ti desktop in raw throughput:

- 4.21x lower direct GPT-2 throughput
- 5.21x lower fixed-batch throughput
- 27.49x lower vLLM c=8 throughput

However, these results show that a 4 GB laptop GPU is sufficient for:

- GPT-2 FP16 decoding
- KV-cache experiments
- Fixed batching
- Short-context vLLM serving
- Thermal and power-state observation
- Learning scheduling and serving concepts

It is not the right hardware for longer repeated 128+ concurrent workloads,
large models, stable high-throughput serving or quantized MLC benchmarking.

## MLC LLM status

MLC LLM was retried with the CUDA 12.8 wheel and native library paths.
GPU-visible Torch and MLC imports segfaulted, and CPU-only package imports
could not load all required TVM runtime libraries. No MLC model was downloaded
or benchmarked. This result should be documented as a compatibility limitation,
not as a runtime performance result.

## Reproduction

- [GM700 report](machines/gm700-desktop/README.md)
- [RTX 3050 Ti report](machines/rtx3050ti-laptop/README.md)
- [Laptop optimization report](machines/rtx3050ti-laptop/optimization/README.md)
- [Cross-machine summary](machines/gm700-desktop/comparison/summary.csv)
- [Optimization improvements](machines/rtx3050ti-laptop/optimization/improvements.csv)
- [Matched workload (Part 2) report and reproduction steps](machines/gm700-desktop/matched-workload/README.md)
- [Matched workload fit matrix](machines/matched-workload-fit-matrix.csv)
