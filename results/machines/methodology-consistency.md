# Methodology Consistency and Tail-Latency Audit

This audit does not invent missing measurements. It combines existing
raw run files and summary CSVs, records P50/P95/P99 where available,
and marks missing tail metrics explicitly.

| Machine | Experiment | Prompt | Output | Runs | TTFT P50/P95/P99 | TPOT P50/P95/P99 | Batch/E2E P50/P95/P99 | Status |
|---|---|---:|---:|---:|---|---|---|---|
| gm700-desktop | batch_1 | 4 | 32 | 8 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 186.783 / 196.184 / 199.785 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| gm700-desktop | batch_2 | 4 | 32 | 4 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 204.848 / 215.130 / 216.566 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| gm700-desktop | batch_4 | 4 | 32 | 2 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 200.350 / 202.746 / 202.959 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| gm700-desktop | batch_8 | 4 | 32 | 1 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 204.166 / 204.166 / 204.166 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| gm700-desktop | direct | 4 | 32 | 3 | 6.781 / 6.879 / 6.887 ms | 5.845 / 5.850 / 5.850 ms | 190.887 / 190.927 / 190.931 ms | captured |
| gm700-desktop | direct_decode_long_c1 | 512 | 32 | 5 | 8.191 / 8.508 / n/c ms | 5.776 / 5.981 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | direct_decode_short_c1 | 32 | 32 | 5 | 6.937 / 7.204 / n/c ms | 5.700 / 5.707 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | kv_cache_off | 4 | 32 | 5 | 6.122 / 6.239 / 6.241 ms | 5.773 / 5.866 / 5.867 ms | 186.956 / 190.500 / 190.585 ms | captured |
| gm700-desktop | kv_cache_off | 4 | 64 | 5 | 6.148 / 6.180 / 6.183 ms | 6.044 / 6.082 / 6.088 ms | 391.535 / 394.589 / 395.071 ms | captured |
| gm700-desktop | kv_cache_off | 4 | 128 | 5 | 5.998 / 6.165 / 6.186 ms | 6.140 / 6.189 / 6.194 ms | 795.860 / 801.525 / 802.099 ms | captured |
| gm700-desktop | kv_cache_on | 4 | 32 | 5 | 6.815 / 6.973 / 7.004 ms | 5.761 / 5.795 / 5.802 ms | 187.483 / 188.496 / 188.649 ms | captured |
| gm700-desktop | kv_cache_on | 4 | 64 | 5 | 6.806 / 6.968 / 6.995 ms | 5.796 / 5.996 / 6.023 ms | 376.308 / 389.324 / 391.013 ms | captured |
| gm700-desktop | kv_cache_on | 4 | 128 | 5 | 6.771 / 7.154 / 7.211 ms | 5.736 / 5.768 / 5.770 ms | 743.889 / 748.600 / 748.992 ms | captured |
| gm700-desktop | vllm_c1 | 128 | 32 | n/c | 11.298 / 13.169 / n/c ms | 1.503 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| gm700-desktop | vllm_c16 | 128 | 32 | n/c | 39.748 / 43.445 / n/c ms | 2.943 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| gm700-desktop | vllm_c2 | 128 | 32 | n/c | 17.267 / 19.153 / n/c ms | 1.743 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| gm700-desktop | vllm_c4 | 128 | 32 | n/c | 19.581 / 21.485 / n/c ms | 1.890 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| gm700-desktop | vllm_c8 | 128 | 32 | n/c | 24.272 / 26.528 / n/c ms | 2.162 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| gm700-desktop | vllm_served_long_c1 | 512 | 32 | 1242 | 11.554 / 12.692 / n/c ms | 1.506 / 1.603 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | vllm_served_long_c2 | 512 | 32 | 2192 | 17.298 / 19.420 / n/c ms | 1.699 / 1.877 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | vllm_served_long_c4 | 512 | 32 | 3696 | 23.650 / 25.438 / n/c ms | 2.023 / 2.128 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | vllm_served_short_c1 | 32 | 32 | 1350 | 8.462 / 9.525 / n/c ms | 1.358 / 1.502 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | vllm_served_short_c2 | 32 | 32 | 2306 | 14.514 / 16.649 / n/c ms | 1.600 / 1.747 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| gm700-desktop | vllm_served_short_c4 | 32 | 32 | 4213 | 16.730 / 18.776 / n/c ms | 1.755 / 1.967 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | batch_1 | 4 | 32 | 8 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 555.366 / 672.245 / 708.591 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| rtx3050ti-laptop | batch_2 | 4 | 32 | 4 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 634.285 / 759.834 / 767.166 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| rtx3050ti-laptop | batch_4 | 4 | 32 | 2 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 670.451 / 744.350 / 750.919 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| rtx3050ti-laptop | batch_8 | 4 | 32 | 1 | n/c / n/c / n/c ms | n/c / n/c / n/c ms | 605.332 / 605.332 / 605.332 ms | tail_latency_captured; per-request_ttft_tpot_not_captured |
| rtx3050ti-laptop | direct | 4 | 32 | 3 | 29.212 / 30.349 / 30.450 ms | 25.274 / 25.357 / 25.364 ms | 825.117 / 828.000 / 828.256 ms | captured |
| rtx3050ti-laptop | direct_decode_long_c1 | 512 | 32 | 5 | 38.962 / 42.276 / n/c ms | 18.006 / 22.418 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | direct_decode_short_c1 | 32 | 32 | 5 | 18.112 / 19.524 / n/c ms | 15.068 / 21.213 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | kv_cache_off | 4 | 32 | 5 | 16.428 / 37.707 / 40.024 ms | 18.283 / 31.752 / 32.826 ms | 589.943 / 1023.509 / 1054.714 ms | captured |
| rtx3050ti-laptop | kv_cache_off | 4 | 64 | 5 | 18.572 / 20.117 / 20.255 ms | 19.986 / 26.769 / 27.061 ms | 1292.951 / 1725.537 / 1744.281 ms | captured |
| rtx3050ti-laptop | kv_cache_off | 4 | 128 | 5 | 18.698 / 24.424 / 24.898 ms | 25.612 / 26.187 / 26.236 ms | 3328.550 / 3402.802 / 3408.051 ms | captured |
| rtx3050ti-laptop | kv_cache_on | 4 | 32 | 5 | 23.580 / 27.523 / 27.542 ms | 23.035 / 23.509 / 23.591 ms | 745.785 / 755.615 / 756.429 ms | captured |
| rtx3050ti-laptop | kv_cache_on | 4 | 64 | 5 | 19.370 / 23.902 / 24.289 ms | 19.383 / 20.902 / 21.038 ms | 1258.330 / 1355.101 / 1365.067 ms | captured |
| rtx3050ti-laptop | kv_cache_on | 4 | 128 | 5 | 19.787 / 21.482 / 21.535 ms | 18.670 / 19.579 / 19.675 ms | 2423.468 / 2536.933 / 2549.366 ms | captured |
| rtx3050ti-laptop | vllm_c1 | 128 | 32 | n/c | 31.791 / n/c / n/c ms | 16.111 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_c16 | 128 | 32 | n/c | 210.357 / n/c / n/c ms | 52.377 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_c2 | 128 | 32 | n/c | 52.655 / n/c / n/c ms | 25.029 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_c4 | 128 | 32 | n/c | 82.188 / n/c / n/c ms | 30.400 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_c8 | 128 | 32 | n/c | 124.581 / n/c / n/c ms | 35.860 / n/c / n/c ms | n/c / n/c / n/c ms | 128_token_original_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_served_long_c1 | 512 | 32 | 75 | 148.055 / 161.776 / n/c ms | 25.803 / 31.375 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_served_long_c2 | 512 | 32 | 88 | 282.594 / 299.365 / n/c ms | 41.171 / 45.221 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_served_long_c4 | 512 | 32 | 136 | 555.753 / 719.646 / n/c ms | 51.401 / 61.029 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_served_short_c1 | 32 | 32 | 123 | 18.124 / 34.324 / n/c ms | 13.481 / 24.047 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_served_short_c2 | 32 | 32 | 132 | 48.982 / 61.588 / n/c ms | 29.019 / 33.465 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |
| rtx3050ti-laptop | vllm_served_short_c4 | 32 | 32 | 216 | 72.915 / 87.933 / n/c ms | 34.523 / 35.420 / n/c ms | n/c / n/c / n/c ms | matched_workload; p99_not_captured |

## Interpretation

- Direct and KV-cache raw run CSVs support TTFT, TPOT, and E2E P50/P95/P99.
- Original fixed-batching runs support batch-latency P50/P95/P99 but do not record per-request TTFT/TPOT.
- Original vLLM summaries use 128 prompt tokens and 32 output tokens and expose P50/P95 TTFT; P99 and TPOT P95/P99 are not consistently captured.
- Part 2 uses 32/32 and 512/32 matched workloads and exposes P50/P95 where the serving and direct summaries support it.
- Values labeled `n/c` were not captured and should not be inferred from another prompt length or experiment.
