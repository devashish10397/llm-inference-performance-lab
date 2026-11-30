# Matched Workload Comparison (Part 2)

This experiment responds directly to reviewer feedback on the original
benchmarks: the direct-decode results (baseline, KV-cache, batching) used a
4-token placeholder prompt while the vLLM results used a 128-token prompt, so
the two paths were never actually comparable, and prefill (prompt processing)
time was never separated from decode (token generation) time in the writeup.

## What changed

- `src/inference/kv_cache.py` and `src/serving/scheduler.py` now accept
  `--prompt-token-counts` so a prompt of an exact token length can be built for
  any experiment, matching the sweep support `minimal_decoder.py` already had.
- Two workloads are defined once and reused everywhere:
  - **SHORT**: 32 prompt tokens, 32 output tokens
  - **LONG**: 512 prompt tokens, 32 output tokens (same output cap, so only
    prompt length changes)
- Both workloads are run through two paths:
  - **direct_decode**: `src/inference/kv_cache.py --mode on`, a single
    in-flight request, PyTorch eager decode with KV-cache enabled
  - **vllm_served**: vLLM 0.34.0 behind GuideLLM, concurrency 1/2/4, 60s per
    level, `/v1/completions`
- Every metric is reported as a **prefill/TTFT** value and a separate
  **decode/TPOT** value, instead of one blended end-to-end number.
- Every `(machine, path, workload)` cell gets an explicit outcome in
  `results/machines/matched-workload-fit-matrix.csv` (`OK`, `PARTIAL_ERRORS`,
  or `NOT_ATTEMPTED` with the exact command to fill it in) instead of being
  silently left out when a machine hasn't run it yet.

## Files

- `direct/runs.csv` — raw per-run rows from `kv_cache.py`
- `vllm/matched_short.json`, `vllm/matched_long.json` — GuideLLM scenarios
- `summary.csv` — unified direct vs vLLM rows for this machine
- `prefill_scaling.png` — prefill/TTFT P50 vs prompt length, both paths
- `decode_scaling.png` — decode/TPOT P50 vs prompt length, both paths

Raw GuideLLM JSON/CSV output (`*_benchmarks.json`, `*_benchmarks.csv`) is not
committed, consistent with the rest of this repo's vLLM bundles — it is
regenerated locally by re-running the scenario against a live vLLM server,
then folded into `summary.csv` by `matched_workload.py` before being
discarded.

Regenerate the summary/charts from the raw GuideLLM and direct-decode outputs with:

```powershell
python -m src.analysis.matched_workload --root results/machines/gm700-desktop
```

## Reproducing on another machine (for example the RTX 3050 Ti laptop)

1. Start the vLLM server (same conservative flags as the rest of this repo):
   ```bash
   source ~/vllm-env/bin/activate
   vllm serve openai-community/gpt2 --dtype float16 --gpu-memory-utilization 0.50 \
     --max-model-len 1024 --max-num-seqs 16 --disable-log-requests
   ```
2. Run the matched direct-decode sweep (Windows side, `.venv` activated):
   ```powershell
   python -m src.inference.kv_cache --prompt-token-counts 32,512 --max-new-tokens 32 `
     --warmup 1 --runs 5 --mode on `
     --csv results/machines/rtx3050ti-laptop/matched-workload/direct/runs.csv
   ```
3. Copy `vllm/matched_short.json` and `vllm/matched_long.json` into
   `results/machines/rtx3050ti-laptop/matched-workload/vllm/`, update the two
   `outputs[].path` entries to the laptop's equivalent absolute WSL path, then
   run each scenario:
   ```bash
   source ~/guidellm-env/bin/activate
   guidellm run --scenario /mnt/c/.../matched-workload/vllm/matched_short.json --disable-console-interactive
   guidellm run --scenario /mnt/c/.../matched-workload/vllm/matched_long.json --disable-console-interactive
   ```
4. Regenerate the summary and refresh the shared fit matrix, then remove the
   raw `*_benchmarks.json`/`*_benchmarks.csv` files before committing (they
   are large and regenerable, so this repo does not track them):
   ```powershell
   python -m src.analysis.matched_workload --root results/machines/rtx3050ti-laptop
   Remove-Item results/machines/rtx3050ti-laptop/matched-workload/vllm/*_benchmarks.*
   ```

512 prompt tokens + 32 output tokens = 544 tokens, well inside GPT-2's 1024
context limit and the laptop's 4 GB VRAM budget, so no OOM is expected; if one
happens anyway, record it in the fit matrix as `PARTIAL_ERRORS` rather than
dropping the row.
