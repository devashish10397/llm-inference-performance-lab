"""Run a sustained GPT-2 decode and capture one-second GPU telemetry."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import threading
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.inference.kv_cache import KVCacheBenchmark


TELEMETRY_COLUMNS = [
    "timestamp",
    "temperature_c",
    "power_draw_w",
    "power_limit_w",
    "utilization_gpu_pct",
    "utilization_memory_pct",
    "graphics_clock_mhz",
    "memory_clock_mhz",
    "memory_used_mib",
    "memory_total_mib",
]


def percentile(values: list[float], percent: float) -> float:
    if not values:
        return 0.0
    series = pd.Series(values)
    return float(series.quantile(percent / 100))


def parse_nvidia_smi_row(output: str) -> dict[str, object] | None:
    fields = [field.strip() for field in output.split(",")]
    if len(fields) != 10:
        return None

    def number(index: int) -> float:
        return float(fields[index].replace("N/A", "nan"))

    return {
        "timestamp": fields[0],
        "temperature_c": number(1),
        "power_draw_w": number(2),
        "power_limit_w": number(3),
        "utilization_gpu_pct": number(4),
        "utilization_memory_pct": number(5),
        "graphics_clock_mhz": number(6),
        "memory_clock_mhz": number(7),
        "memory_used_mib": number(8),
        "memory_total_mib": number(9),
    }


class GPUMonitor:
    def __init__(self, path: Path, interval_seconds: float = 1.0) -> None:
        self.path = path
        self.interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _loop(self) -> None:
        with self.path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=TELEMETRY_COLUMNS)
            writer.writeheader()
            while not self._stop.is_set():
                try:
                    output = subprocess.run(
                        [
                            "nvidia-smi",
                            "--query-gpu=timestamp,temperature.gpu,power.draw,power.limit,"
                            "utilization.gpu,utilization.memory,clocks.current.graphics,"
                            "clocks.current.memory,memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=3,
                    ).stdout.strip()
                    row = parse_nvidia_smi_row(output)
                    if row is not None:
                        writer.writerow(row)
                        csv_file.flush()
                except (subprocess.SubprocessError, OSError, ValueError):
                    pass
                self._stop.wait(self.interval_seconds)


def exact_prompt(tokenizer: object, target_tokens: int) -> str:
    prompt = "Large language model inference"
    while len(tokenizer(prompt)["input_ids"]) < target_tokens:
        prompt += " large language model inference"
    return prompt


def append_latency_row(
    path: Path,
    phase: str,
    elapsed_seconds: float,
    metrics: object,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "timestamp",
        "phase",
        "elapsed_seconds",
        "prompt_tokens",
        "output_tokens",
        "prefill_ms",
        "ttft_ms",
        "tpot_ms",
        "end_to_end_ms",
        "throughput_tokens_per_second",
    ]
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "phase": phase,
            "elapsed_seconds": elapsed_seconds,
            "prompt_tokens": metrics.prompt_tokens,
            "output_tokens": metrics.generated_tokens,
            "prefill_ms": metrics.prefill_ms,
            "ttft_ms": metrics.ttft_ms,
            "tpot_ms": metrics.tpot_ms,
            "end_to_end_ms": metrics.end_to_end_ms,
            "throughput_tokens_per_second": (
                metrics.generated_tokens / (metrics.end_to_end_ms / 1000)
                if metrics.end_to_end_ms
                else 0.0
            ),
        })


def summarize(latency_path: Path, telemetry_path: Path, duration_seconds: float) -> dict:
    latency = pd.read_csv(latency_path)
    sustained = latency[latency["phase"] == "sustained"]
    baseline = latency[latency["phase"] == "baseline"]
    post = latency[latency["phase"] == "post"]
    values = sustained["end_to_end_ms"].dropna().astype(float).tolist()

    summary: dict[str, object] = {
        "duration_seconds": duration_seconds,
        "requests": len(sustained),
        "latency": {
            "p50_ms": percentile(values, 50),
            "p95_ms": percentile(values, 95),
            "p99_ms": percentile(values, 99),
            "mean_ms": sum(values) / len(values) if values else 0.0,
            "cv_pct": (
                float(pd.Series(values).std(ddof=1) / pd.Series(values).mean() * 100)
                if len(values) > 1 and pd.Series(values).mean()
                else 0.0
            ),
        },
        "baseline": {
            "p50_ms": percentile(
                baseline["end_to_end_ms"].dropna().astype(float).tolist(), 50
            ),
            "runs": len(baseline),
        },
        "post": {
            "p50_ms": percentile(
                post["end_to_end_ms"].dropna().astype(float).tolist(), 50
            ),
            "runs": len(post),
        },
    }
    baseline_p50 = float(summary["baseline"]["p50_ms"])
    if baseline_p50:
        summary["sustained_vs_baseline_pct"] = (
            (float(summary["latency"]["p50_ms"]) - baseline_p50)
            / baseline_p50
            * 100
        )

    if telemetry_path.exists():
        telemetry = pd.read_csv(telemetry_path)
        for column in TELEMETRY_COLUMNS:
            if column != "timestamp":
                telemetry[column] = pd.to_numeric(telemetry[column], errors="coerce")
        summary["telemetry_samples"] = len(telemetry)
        summary["temperature_c"] = {
            "min": float(telemetry["temperature_c"].min()),
            "median": float(telemetry["temperature_c"].median()),
            "max": float(telemetry["temperature_c"].max()),
        }
        summary["power_draw_w"] = {
            "min": float(telemetry["power_draw_w"].min()),
            "median": float(telemetry["power_draw_w"].median()),
            "max": float(telemetry["power_draw_w"].max()),
        }
        summary["graphics_clock_mhz"] = {
            "min": float(telemetry["graphics_clock_mhz"].min()),
            "median": float(telemetry["graphics_clock_mhz"].median()),
            "max": float(telemetry["graphics_clock_mhz"].max()),
            "first_30s_mean": float(
                telemetry["graphics_clock_mhz"].head(30).mean()
            ),
            "last_30s_mean": float(
                telemetry["graphics_clock_mhz"].tail(30).mean()
            ),
        }
        summary["peak_vram_used_mib"] = float(
            telemetry["memory_used_mib"].max()
        )

    return summary


def save_chart(
    latency_path: Path,
    telemetry_path: Path,
    output_path: Path,
) -> None:
    latency = pd.read_csv(latency_path)
    sustained = latency[latency["phase"] == "sustained"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=False)
    axes[0].plot(sustained["elapsed_seconds"], sustained["end_to_end_ms"], linewidth=0.8)
    axes[0].set_title("GM700 Sustained GPT-2 End-to-End Latency")
    axes[0].set_xlabel("Elapsed seconds")
    axes[0].set_ylabel("Milliseconds")
    axes[0].grid(alpha=0.25)

    if telemetry_path.exists():
        telemetry = pd.read_csv(telemetry_path)
        x = list(range(len(telemetry)))
        axes[1].plot(x, telemetry["temperature_c"], label="Temperature (C)")
        axes[1].plot(x, telemetry["power_draw_w"], label="Power (W)")
        axes[1].set_xlabel("Telemetry sample")
        axes[1].set_ylabel("Temperature C / Power W")
        axes[1].legend()
        axes[1].grid(alpha=0.25)
    else:
        axes[1].text(0.5, 0.5, "nvidia-smi telemetry unavailable", ha="center")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a sustained desktop GPU benchmark")
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--duration", type=float, default=300)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--baseline-runs", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/machines/gm700-desktop/thermal"),
    )
    args = parser.parse_args()

    if args.duration < 1:
        parser.error("--duration must be at least 1 second")
    if args.prompt_tokens < 1 or args.output_tokens < 1:
        parser.error("prompt and output token counts must be at least 1")

    args.out.mkdir(parents=True, exist_ok=True)
    latency_path = args.out / "latency.csv"
    telemetry_path = args.out / "gpu_telemetry.csv"

    benchmark = KVCacheBenchmark(args.model)
    prompt = exact_prompt(benchmark.tokenizer, args.prompt_tokens)

    for index in range(args.warmup):
        benchmark.generate(prompt, args.output_tokens, use_cache=True)
        print(f"Warm-up {index + 1}/{args.warmup} complete")

    if latency_path.exists():
        latency_path.unlink()

    for run_index in range(args.baseline_runs):
        _, metrics = benchmark.generate(prompt, args.output_tokens, use_cache=True)
        append_latency_row(latency_path, "baseline", float(run_index), metrics)
        print(f"Baseline {run_index + 1}/{args.baseline_runs}: {metrics.end_to_end_ms:.2f} ms")

    monitor = GPUMonitor(telemetry_path)
    monitor.start()
    start = time.perf_counter()
    request_count = 0
    try:
        while time.perf_counter() - start < args.duration:
            _, metrics = benchmark.generate(prompt, args.output_tokens, use_cache=True)
            request_count += 1
            elapsed = time.perf_counter() - start
            append_latency_row(latency_path, "sustained", elapsed, metrics)
            if request_count % 25 == 0:
                print(
                    f"Sustained {elapsed:.1f}/{args.duration:.1f}s "
                    f"request={request_count}"
                )
    finally:
        duration_elapsed = time.perf_counter() - start
        monitor.stop()

    for run_index in range(args.baseline_runs):
        _, metrics = benchmark.generate(prompt, args.output_tokens, use_cache=True)
        append_latency_row(
            latency_path,
            "post",
            duration_elapsed + float(run_index),
            metrics,
        )
        print(f"Post {run_index + 1}/{args.baseline_runs}: {metrics.end_to_end_ms:.2f} ms")

    summary = summarize(latency_path, telemetry_path, duration_elapsed)
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_chart(latency_path, telemetry_path, args.out / "sustained.png")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
