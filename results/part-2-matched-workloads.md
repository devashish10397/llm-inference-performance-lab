# Part 2: Matched Workload and Prefill/Decode Results

## Why this follow-up exists

The original results mixed workloads: direct-decode, KV-cache and batching runs used a 4-token prompt, while vLLM runs used a 128-token prompt. This was useful for initial exploration but did not establish an apples-to-apples direct-versus-served comparison.

It also reported blended end-to-end latency. Prefill (prompt processing) and decode (token generation) are separate phases and should be compared separately.

## Matched workloads

The same workloads are used on both paths:

| Workload | Prompt tokens | Output tokens | Purpose |
|---|---:|---:|---|
| SHORT | 32 | 32 | Short-context comparison |
| LONG | 512 | 32 | Longer-prompt prefill comparison |

The output cap remains 32 in both cases, so prompt length is the variable that changes.

- **direct_decode**: `src/inference/kv_cache.py --mode on`, one in-flight request, PyTorch eager decode with KV-cache enabled, 5 measured runs.
- **vllm_served**: vLLM behind GuideLLM, concurrency 1/2/4, 60 seconds per level, `/v1/completions` (vLLM 0.34.0 on the desktop and driver-compatible vLLM 0.8.5.post1 on the laptop).

Implementation and reproduction details are in [matched-workload/README.md](machines/gm700-desktop/matched-workload/README.md).

## Desktop fit matrix

| Machine | Path | Workload | Status | Notes |
|---|---|---|---|---|
| gm700-desktop | direct_decode | short | OK | One in-flight request, KV-cache on |
| gm700-desktop | direct_decode | long | OK | One in-flight request, KV-cache on |
| gm700-desktop | vllm_served | short | PARTIAL_INCOMPLETE | Concurrency 1/2/4, zero errors, 2 timed-cutoff incomplete |
| gm700-desktop | vllm_served | long | PARTIAL_INCOMPLETE | Concurrency 1/2/4, zero errors, 1 timed-cutoff incomplete |
| rtx3050ti-laptop | direct_decode | short | OK | 5 successful, zero errors/incomplete |
| rtx3050ti-laptop | direct_decode | long | OK | 5 successful, zero errors/incomplete |
| rtx3050ti-laptop | vllm_served | short | PARTIAL_INCOMPLETE | Concurrency 1/2/4, 471 successful, zero errors, 7 timed-cutoff incomplete |
| rtx3050ti-laptop | vllm_served | long | PARTIAL_INCOMPLETE | Concurrency 1/2/4, 299 successful, zero errors, 7 timed-cutoff incomplete |

The full machine/path/workload matrix is in [matched-workload-fit-matrix.csv](machines/matched-workload-fit-matrix.csv).
The normalized P50/P95/P99 coverage audit is in
[methodology-consistency.csv](machines/methodology-consistency.csv).

## Desktop prefill and decode results

| Path | Workload | Prefill/TTFT P50 | Decode/TPOT P50 |
|---|---|---:|---:|
| direct_decode | short (32 prompt) | 6.94 ms | 5.70 ms |
| direct_decode | long (512 prompt) | 8.19 ms (+18.1%) | 5.78 ms (+1.3%) |
| vllm_served c=1 | short (32 prompt) | 8.46 ms | 1.36 ms |
| vllm_served c=1 | long (512 prompt) | 11.55 ms (+36.5%) | 1.51 ms (+10.9%) |

Growing from 32 to 512 prompt tokens increased prefill/TTFT noticeably in both paths while decode/TPOT remained nearly flat. This is the expected split: prompt length is the prefill variable, while token generation is the decode variable.

## Laptop prefill and decode results

| Path | Workload | Prefill/TTFT P50 | Decode/TPOT P50 | Output TPS |
|---|---|---:|---:|---:|
| direct_decode | short (32 prompt) | 18.11 ms | 15.07 ms | 64.49 |
| direct_decode | long (512 prompt) | 38.96 ms | 18.01 ms | 52.17 |
| vllm_served c=1 | short (32 prompt) | 18.12 ms | 13.48 ms | 65.60 |
| vllm_served c=1 | long (512 prompt) | 148.05 ms | 25.80 ms | 40.00 |

On the laptop, growing from 32 to 512 prompt tokens increased direct prefill
by 115.1%, while direct TPOT increased by 19.5%. For vLLM c=1, TTFT increased
by 716.9% and TPOT by 91.4%. The 4 GB laptop incurred substantially higher
served prefill and decode overhead for the long prompt, without OOM or server
crash.

At higher serving concurrency, laptop throughput increased to 115.20 output
tokens/s for SHORT c=4 and 72.53 output tokens/s for LONG c=4, while TTFT P50
rose to 72.92 ms and 555.75 ms respectively.

## Direct versus serving

- vLLM decode was 3.8-4.2x faster per token than eager PyTorch decode (1.36-1.51 ms versus 5.70-5.78 ms TPOT).
- vLLM prefill/TTFT was 1.2-1.4x slower than direct PyTorch at the same prompt length.

For GPT-2 on this desktop, vLLM's serving advantage was decode-side, not prefill-side. HTTP and request-scheduling overhead showed up in TTFT.

## Benchmark caveat

GuideLLM warned that synthetic data generation accounted for 4-5% of TTFT at every measured concurrency level. GPT-2 was fast enough for the client-side generator to be observable, so absolute throughput at concurrency 2 and 4 should not be treated as a hard server ceiling.

One incomplete request was observed during the 512-prompt c=1 run and two incomplete requests during the 32-prompt c=2 run. These were outside the successful-request metrics and should be treated as a GuideLLM run artifact, not silently removed.

## Laptop comparison status

The laptop Part 2 run is complete. Direct SHORT and LONG are `OK`. Both laptop
vLLM workloads are `PARTIAL_INCOMPLETE`: zero errors and no OOM/crash, but 1, 2,
and 4 active requests were stopped at the 60-second deadline at concurrency
1, 2, and 4. Their exact totals and metrics are retained in
[the laptop summary](machines/rtx3050ti-laptop/matched-workload/summary.csv).

The pre-existing laptop vLLM numbers came from two different capture runs: the main 128/32 vLLM sweep reached concurrency 16, while the optimization sweep stopped at concurrency 8 and reported different TTFT values. They are separate runs and are not combined as if they were identical.
