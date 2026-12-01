# GM700 Sustained Thermal Test

## Workload

- Model: `openai-community/gpt2`
- Precision: FP16
- Decode path: KV-cache enabled
- Prompt: 512 tokens
- Output: 32 tokens
- Duration: 300.09 seconds
- Five baseline runs before the sustained window
- Five post-run runs after the sustained window

## Results

| Metric | Result |
|---|---:|
| Sustained requests | 1576 |
| P50 end-to-end | 187.966 ms |
| P95 end-to-end | 193.477 ms |
| P99 end-to-end | 202.477 ms |
| End-to-end CV | 1.81% |
| Baseline P50 | 189.425 ms |
| Post-run P50 | 187.709 ms |
| Sustained versus baseline | -0.77% |
| Temperature | 38.36-58.96 C |
| Power | 45.86-53.44 W |
| Graphics clock | 2737-2760 MHz |
| Peak VRAM | 1935 MiB |

The sustained P50 was slightly faster than the short baseline, so this run did
not show a thermal degradation penalty. The GPU temperature rose from 38.36 C
at the beginning to 58.96 C at the peak, but graphics clock remained around
2745-2760 MHz throughout and post-run latency was also slightly below baseline.

This result is consistent with a stable thermal state for this workload, not
with a thermal-throttled state. It should not be generalized to larger models,
vLLM batch loads or a thermally enclosed system.

## Artifacts

- `latency.csv`: baseline, sustained and post-run request measurements
- `gpu_telemetry.csv`: one-second NVIDIA-SMI samples
- `summary.json`: normalized machine-readable summary
- `sustained.png`: latency and temperature/power chart

## Reproduction

```powershell
python -m src.analysis.sustained_thermal --duration 300 --prompt-tokens 512 --output-tokens 32 --warmup 1 --baseline-runs 5 --out results/machines/gm700-desktop/thermal
```
