"""Profile CPU, RAM, GPU, power and throughput during GPT-2 decode."""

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
import psutil

from src.inference.kv_cache import KVCacheBenchmark


def gpu_sample() -> dict[str, float | str | None]:
    fields = [
        "timestamp",
        "temperature_c",
        "power_draw_w",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "graphics_clock_mhz",
        "memory_used_mib",
        "memory_total_mib",
    ]
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,temperature.gpu,power.draw,"
                "utilization.gpu,utilization.memory,clocks.current.graphics,"
                "memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        values = [value.strip() for value in result.stdout.strip().split(",")]
        if len(values) != len(fields):
            return {field: None for field in fields}
        numeric = {}
        for field, value in zip(fields[1:], values[1:]):
            try:
                numeric[field] = float(value)
            except ValueError:
                numeric[field] = None
        return {"timestamp": values[0], **numeric}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {field: None for field in fields}


def monitor_resources(path: Path, stop_event: threading.Event, interval: float = 1.0) -> None:
    fields = [
        "timestamp",
        "cpu_percent",
        "cpu_percent_per_core",
        "ram_used_mib",
        "ram_available_mib",
        "ram_percent",
        "temperature_c",
        "power_draw_w",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "graphics_clock_mhz",
        "memory_used_mib",
        "memory_total_mib",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)

    psutil.cpu_percent(interval=None)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        while not stop_event.is_set():
            memory = psutil.virtual_memory()
            gpu = gpu_sample()
            writer.writerow({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cpu_percent": psutil.cpu_percent(interval=None),
                "cpu_percent_per_core": json.dumps(psutil.cpu_percent(interval=None, percpu=True)),
                "ram_used_mib": memory.used / (1024 * 1024),
                "ram_available_mib": memory.available / (1024 * 1024),
                "ram_percent": memory.percent,
                "temperature_c": gpu["temperature_c"],
                "power_draw_w": gpu["power_draw_w"],
                "utilization_gpu_pct": gpu["utilization_gpu_pct"],
                "utilization_memory_pct": gpu["utilization_memory_pct"],
                "graphics_clock_mhz": gpu["graphics_clock_mhz"],
                "memory_used_mib": gpu["memory_used_mib"],
                "memory_total_mib": gpu["memory_total_mib"],
            })
            csv_file.flush()
            stop_event.wait(interval)


def summarize_profile(
    profile_path: Path,
    throughput_tokens_per_second: float,
    requests: int,
    duration_seconds: float,
) -> dict:
    data = pd.read_csv(profile_path)
    summary: dict[str, object] = {
        "duration_seconds": duration_seconds,
        "requests": requests,
        "throughput_tokens_per_second": throughput_tokens_per_second,
        "cpu": {
            "percent_mean": float(data["cpu_percent"].mean()),
            "percent_median": float(data["cpu_percent"].median()),
            "percent_p95": float(data["cpu_percent"].quantile(0.95)),
            "percent_max": float(data["cpu_percent"].max()),
        },
        "ram": {
            "used_mib_mean": float(data["ram_used_mib"].mean()),
            "used_mib_median": float(data["ram_used_mib"].median()),
            "used_mib_max": float(data["ram_used_mib"].max()),
            "percent_mean": float(data["ram_percent"].mean()),
        },
        "gpu": {},
        "power_efficiency": {},
        "noise": {
            "captured": False,
            "method": "not captured; requires calibrated microphone/SPL meter",
        },
    }

    gpu_power = data["power_draw_w"].dropna()
    gpu_utilization = data["utilization_gpu_pct"].dropna()
    gpu_temperature = data["temperature_c"].dropna()
    gpu_memory = data["memory_used_mib"].dropna()
    if not gpu_power.empty:
        mean_power = float(gpu_power.mean())
        summary["gpu"] = {
            "utilization_percent_mean": float(gpu_utilization.mean()),
            "utilization_percent_median": float(gpu_utilization.median()),
            "utilization_percent_max": float(gpu_utilization.max()),
            "temperature_c_mean": float(gpu_temperature.mean()),
            "temperature_c_max": float(gpu_temperature.max()),
            "memory_used_mib_median": float(gpu_memory.median()),
            "memory_used_mib_peak": float(gpu_memory.max()),
        }
        summary["power_efficiency"] = {
            "mean_gpu_power_w": mean_power,
            "output_tokens_per_second_per_gpu_watt": (
                throughput_tokens_per_second / mean_power
                if mean_power > 0
                else 0.0
            ),
            "output_tokens_per_kilojoule": (
                throughput_tokens_per_second / mean_power * 1000
                if mean_power > 0
                else 0.0
            ),
        }
    else:
        summary["gpu"]["capture_status"] = "nvidia-smi unavailable"
        summary["power_efficiency"]["capture_status"] = "not captured"

    return summary


def save_profile_chart(profile_path: Path, output_path: Path) -> None:
    data = pd.read_csv(profile_path)
    elapsed = list(range(len(data)))

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(elapsed, data["cpu_percent"], label="CPU")
    axes[0].plot(elapsed, data["ram_percent"], label="RAM")
    axes[0].set_ylabel("Percent")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(elapsed, data["utilization_gpu_pct"], label="GPU utilization")
    axes[1].plot(elapsed, data["temperature_c"], label="Temperature")
    axes[1].set_ylabel("Percent / C")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(elapsed, data["power_draw_w"], label="GPU power")
    axes[2].set_xlabel("Telemetry sample")
    axes[2].set_ylabel("Watts")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def exact_prompt(tokenizer: object, target_tokens: int) -> str:
    prompt = "Large language model inference"
    while len(tokenizer(prompt)["input_ids"]) < target_tokens:
        prompt += " large language model inference"
    return prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile CPU/RAM/GPU/power during GPT-2 decode")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--prompt-tokens", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/machines/gm700-desktop/resource-profile"),
    )
    args = parser.parse_args()

    if args.duration < 1:
        parser.error("--duration must be at least 1 second")
    if args.prompt_tokens < 1 or args.output_tokens < 1:
        parser.error("prompt and output token counts must be at least 1")

    benchmark = KVCacheBenchmark("openai-community/gpt2")
    prompt = exact_prompt(benchmark.tokenizer, args.prompt_tokens)

    for index in range(args.warmup):
        benchmark.generate(prompt, args.output_tokens, use_cache=True)

    args.out.mkdir(parents=True, exist_ok=True)
    profile_path = args.out / "resources.csv"
    stop_event = threading.Event()
    monitor = threading.Thread(
        target=monitor_resources,
        args=(profile_path, stop_event),
        daemon=True,
    )
    monitor.start()

    start = time.perf_counter()
    completed_tokens = 0
    requests = 0
    try:
        while time.perf_counter() - start < args.duration:
            _, metrics = benchmark.generate(prompt, args.output_tokens, use_cache=True)
            completed_tokens += metrics.generated_tokens
            requests += 1
    finally:
        elapsed = time.perf_counter() - start
        stop_event.set()
        monitor.join(timeout=5)

    throughput = completed_tokens / elapsed if elapsed else 0.0
    summary = summarize_profile(profile_path, throughput, requests, elapsed)
    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_profile_chart(profile_path, summary_path.with_name("resources.png"))

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
