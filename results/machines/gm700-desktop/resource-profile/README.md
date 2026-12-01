# GM700 Resource and Power Profile

## Workload

- Model: `openai-community/gpt2`
- Precision: FP16
- Decode path: KV-cache enabled
- Prompt: 512 tokens
- Output: 32 tokens
- Duration: 60.012 seconds
- Warm-up: 1 run

## Results

| Metric | Result |
|---|---:|
| Requests | 314 |
| Output throughput | 167.433 tok/s |
| CPU mean / median / P95 / max | 17.08 / 16.80 / 20.38 / 22.00% |
| RAM used mean / median / max | 16.855 / 16.854 / 17.006 GiB |
| RAM percent mean | 53.22% |
| GPU utilization mean / median / max | 37.12 / 38.00 / 40.00% |
| GPU temperature mean / max | 41.38 / 45.86 C |
| GPU memory median / peak | 1907 / 1922 MiB |
| GPU power mean | 48.666 W |
| Efficiency | 3.440 output tok/s per GPU watt |
| Energy throughput | 3440.432 output tokens/kJ |

RAM is the process/system memory occupied by Windows and the benchmark, not
the model's GPU VRAM alone. GPU memory remained around 1907-1922 MiB.

## Noise

No acoustic measurement was captured. Sound pressure requires a calibrated
microphone or SPL meter and a controlled measurement distance. This run does
not report a fan-noise dB(A) value.

## Artifacts

- `resources.csv`: one-second CPU, RAM and NVIDIA-SMI samples
- `resources.png`: CPU/RAM, GPU utilization/temperature and GPU power chart
- `summary.json`: normalized machine-readable summary

## Reproduction

```powershell
python -m src.analysis.resource_profile --duration 60 --prompt-tokens 512 --output-tokens 32 --warmup 1 --out results/machines/gm700-desktop/resource-profile
```
