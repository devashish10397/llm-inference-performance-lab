import csv
import tempfile
from pathlib import Path

from src.benchmarks.metrics import percentile
from src.benchmarks.workload_generator import fixed_prompts
from src.benchmarks.metrics import append_benchmark_csv
from src.inference.minimal_decoder import GenerationMetrics
from src.inference.kv_cache import estimate_kv_cache_bytes
from src.serving.scheduler import FIFOScheduler, Request
from src.analysis.plot_results import plot_kv_cache, plot_batching, plot_vllm
from src.analysis.matched_workload import build_fit_matrix, generate_matched_workload
from src.analysis.sustained_thermal import parse_nvidia_smi_row, summarize
from src.analysis.methodology_audit import generate_audit, vllm_original_rows
from src.analysis.resource_profile import summarize_profile
from src.analysis.machine_results import hardware_label


def test_percentile_interpolation() -> None:
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([10], 95) == 10


def test_fixed_prompts() -> None:
    prompts = fixed_prompts(3, "benchmark prompt")
    assert prompts == ["benchmark prompt"] * 3


def test_fixed_prompts_rejects_zero() -> None:
    try:
        fixed_prompts(0)
    except ValueError:
        return
    raise AssertionError("fixed_prompts(0) should raise ValueError")


def test_append_benchmark_csv() -> None:
    metrics = GenerationMetrics(
        model="test-model",
        device="cpu",
        prompt="hello",
        prompt_tokens=1,
        generated_tokens=10,
        prefill_ms=20,
        ttft_ms=25,
        end_to_end_ms=100,
        tpot_ms=8,
        peak_gpu_memory_mb=None,
    )
    with tempfile.TemporaryDirectory() as directory:
        csv_path = append_benchmark_csv(
            Path(directory) / "runs.csv",
            metrics,
            repeat=2,
        )
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))

    assert len(rows) == 1
    assert rows[0]["repeat"] == "2"
    assert float(rows[0]["throughput_tokens_per_second"]) == 100


def test_estimate_kv_cache_bytes() -> None:
    class Config:
        n_layer = 12
        n_head = 12
        n_embd = 768
        num_key_value_heads = 12

    assert estimate_kv_cache_bytes(Config(), 128) == 12 * 128 * 12 * 64 * 4


def test_fifo_scheduler_batching() -> None:
    scheduler = FIFOScheduler(batch_size=3)
    scheduler.submit_many(
        Request(str(index), "prompt", 8)
        for index in range(7)
    )
    assert [len(batch) for batch in scheduler.drain()] == [3, 3, 1]


def test_kv_cache_and_batch_chart_helpers(tmp_path: Path) -> None:
    kv_csv = tmp_path / "kv.csv"
    kv_csv.write_text(
        "kv_cache_enabled,tpot_ms,ttft_ms,end_to_end_ms,"
        "peak_gpu_memory_mb\n"
        "True,6,7,50,253\n"
        "False,6,6,49,254\n",
        encoding="utf-8",
    )
    kv_charts = plot_kv_cache(kv_csv, tmp_path / "kv_charts")
    assert all(chart.exists() for chart in kv_charts)

    batch_csv = tmp_path / "batch.csv"
    batch_csv.write_text(
        "batch_size,batch_latency_ms,queue_wait_ms\n"
        "1,50,1\n"
        "2,60,2\n"
        "4,70,3\n",
        encoding="utf-8",
    )
    batch_charts = plot_batching(batch_csv, tmp_path / "batch_charts")
    assert all(chart.exists() for chart in batch_charts)


def test_vllm_chart_helper(tmp_path: Path) -> None:
    import json

    benchmark_json = tmp_path / "benchmarks.json"
    benchmark_json.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "config": {"strategy": {"streams": 1}},
                        "metrics": {
                            "time_to_first_token_ms": {
                                "successful": {"median": 11.1}
                            },
                            "time_per_output_token_ms": {
                                "successful": {"median": 3.9}
                            },
                            "output_tokens_per_second": {
                                "successful": {"mean": 37.3}
                            },
                            "requests_per_second": {
                                "successful": {"mean": 1.1}
                            },
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    charts = plot_vllm(benchmark_json, tmp_path / "charts")
    assert all(chart.exists() for chart in charts)


def _write_matched_workload_fixture(root: Path) -> None:
    import json

    (root / "hardware.json").write_text(
        json.dumps(
            {
                "gpu": "Test GPU",
                "gpu_vram_gib": 16.0,
                "cpu": "Test CPU",
                "ram_gib": 32.0,
                "os": "Test OS",
                "os_version": "1.0",
                "nvidia_driver": "1.0",
                "compute_capability": "1.0",
                "software": {},
            }
        ),
        encoding="utf-8",
    )

    direct_dir = root / "matched-workload" / "direct"
    direct_dir.mkdir(parents=True)
    (direct_dir / "runs.csv").write_text(
        "prompt_tokens,prefill_ms,tpot_ms,throughput_tokens_per_second\n"
        "32,7,5,170\n"
        "32,8,6,160\n"
        "512,9,6,150\n"
        "512,10,6,140\n",
        encoding="utf-8",
    )

    vllm_dir = root / "matched-workload" / "vllm"
    vllm_dir.mkdir(parents=True)
    for workload, prompt_tokens, ttft in (("short", 32, 9.0), ("long", 512, 12.0)):
        (vllm_dir / f"{workload}_benchmarks.json").write_text(
            json.dumps(
                {
                    "benchmarks": [
                        {
                            "config": {"strategy": {"streams": 1}},
                            "warnings": [],
                            "metrics": {
                                "request_totals": {
                                    "successful": 100,
                                    "errored": 0,
                                    "incomplete": 0,
                                },
                                "time_to_first_token_ms": {
                                    "successful": {
                                        "median": ttft,
                                        "percentiles": {"p95": ttft + 1},
                                    }
                                },
                                "time_per_output_token_ms": {
                                    "successful": {
                                        "median": 1.5,
                                        "percentiles": {"p95": 1.8},
                                    }
                                },
                                "output_tokens_per_second": {
                                    "successful": {"mean": 700.0}
                                },
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )


def test_generate_matched_workload(tmp_path: Path) -> None:
    import json

    root = tmp_path / "gm700-desktop"
    root.mkdir()
    _write_matched_workload_fixture(root)
    hardware = json.loads((root / "hardware.json").read_text(encoding="utf-8"))

    summary = generate_matched_workload(root, hardware)

    assert (root / "matched-workload" / "summary.csv").exists()
    assert (root / "matched-workload" / "prefill_scaling.png").exists()
    assert (root / "matched-workload" / "decode_scaling.png").exists()

    direct_short = summary[
        (summary["path"] == "direct_decode") & (summary["workload"] == "short")
    ].iloc[0]
    assert direct_short["prefill_or_ttft_p50_ms"] == 7.5
    assert direct_short["errored"] == 0

    vllm_long = summary[
        (summary["path"] == "vllm_served") & (summary["workload"] == "long")
    ].iloc[0]
    assert vllm_long["prefill_or_ttft_p50_ms"] == 12.0


def test_hardware_label_supports_laptop_metadata_schema() -> None:
    label = hardware_label({
        "gpu": "NVIDIA GeForce RTX 3050 Ti Laptop GPU",
        "gpu_vram_mib": 4095.5,
        "compute_capability": "8.6",
        "cpu": "AMD Ryzen 9 5900HS",
        "ram_gib": 15.41,
        "os": "Microsoft Windows 11 Home",
        "nvidia_driver": "560.94",
        "windows_cuda_runtime": "12.6",
        "windows_pytorch": "2.14.1+cu126",
        "vllm": "0.8.5.post1",
        "guidellm": "0.8.1",
    })

    assert "4.00 GiB" in label
    assert "12.6/2.14.1+cu126" in label


def test_build_fit_matrix_marks_attempted_and_not_attempted(tmp_path: Path) -> None:
    import json

    machines_root = tmp_path / "machines"
    machines_root.mkdir()
    attempted = machines_root / "gm700-desktop"
    attempted.mkdir()
    _write_matched_workload_fixture(attempted)
    hardware = json.loads((attempted / "hardware.json").read_text(encoding="utf-8"))
    generate_matched_workload(attempted, hardware)

    not_attempted = machines_root / "rtx3050ti-laptop"
    not_attempted.mkdir()

    matrix = build_fit_matrix(machines_root, ["gm700-desktop", "rtx3050ti-laptop"])

    assert len(matrix) == 8
    desktop_statuses = matrix[matrix["machine"] == "gm700-desktop"]["status"]
    assert (desktop_statuses == "OK").all()

    laptop_rows = matrix[matrix["machine"] == "rtx3050ti-laptop"]
    assert (laptop_rows["status"] == "NOT_ATTEMPTED").all()
    assert laptop_rows["notes"].str.contains("kv_cache|guidellm run").all()


def test_build_fit_matrix_records_incomplete_requests(tmp_path: Path) -> None:
    import json

    machines_root = tmp_path / "machines"
    machines_root.mkdir()
    root = machines_root / "rtx3050ti-laptop"
    root.mkdir()
    _write_matched_workload_fixture(root)
    hardware = json.loads((root / "hardware.json").read_text(encoding="utf-8"))

    summary = generate_matched_workload(root, hardware)
    summary.loc[
        summary["path"] == "vllm_served", "incomplete"
    ] = 1
    summary.to_csv(root / "matched-workload" / "summary.csv", index=False)

    matrix = build_fit_matrix(machines_root, ["rtx3050ti-laptop"])
    vllm_rows = matrix[matrix["path"] == "vllm_served"]

    assert (vllm_rows["status"] == "PARTIAL_INCOMPLETE").all()
    assert vllm_rows["notes"].str.contains("incomplete=1").all()


def test_parse_nvidia_smi_row() -> None:
    row = parse_nvidia_smi_row(
        "2026/11/30 18:00:00.000, 45, 80.5, 180.0, 70, 30, 2200, 14001, 1200, 16311"
    )
    assert row is not None
    assert row["temperature_c"] == 45
    assert row["power_draw_w"] == 80.5
    assert row["graphics_clock_mhz"] == 2200


def test_summarize_sustained_latency(tmp_path: Path) -> None:
    latency = tmp_path / "latency.csv"
    latency.write_text(
        "timestamp,phase,elapsed_seconds,prompt_tokens,output_tokens,prefill_ms,"
        "ttft_ms,tpot_ms,end_to_end_ms,throughput_tokens_per_second\n"
        "2026-11-30T18:00:00Z,baseline,0,512,32,8,9,6,200,160\n"
        "2026-11-30T18:00:01Z,sustained,1,512,32,8,9,6,220,145\n"
        "2026-11-30T18:00:02Z,sustained,2,512,32,8,9,6,240,133\n",
        encoding="utf-8",
    )
    telemetry = tmp_path / "gpu_telemetry.csv"
    telemetry.write_text(
        "timestamp,temperature_c,power_draw_w,power_limit_w,"
        "utilization_gpu_pct,utilization_memory_pct,graphics_clock_mhz,"
        "memory_clock_mhz,memory_used_mib,memory_total_mib\n"
        "2026/11/30 18:00:00,45,80,180,70,30,2200,14001,1200,16311\n",
        encoding="utf-8",
    )

    summary = summarize(latency, telemetry, 300)

    assert summary["duration_seconds"] == 300
    assert summary["requests"] == 2
    assert summary["latency"]["p50_ms"] == 230
    assert summary["temperature_c"]["max"] == 45


def test_generate_methodology_audit(tmp_path: Path) -> None:
    machines = tmp_path / "machines"
    desktop = machines / "gm700-desktop"
    desktop.mkdir(parents=True)
    (desktop / "baseline").mkdir()
    (desktop / "baseline" / "runs.csv").write_text(
        "prompt_tokens,generated_tokens,ttft_ms,tpot_ms,end_to_end_ms\n"
        "4,32,6,5,180\n"
        "4,32,7,6,190\n",
        encoding="utf-8",
    )

    audit = generate_audit(machines)

    assert len(audit) == 1
    row = audit.iloc[0]
    assert row["machine"] == "gm700-desktop"
    assert row["experiment"] == "direct"
    assert row["prompt_tokens"] == 4
    assert row["output_tokens"] == 32
    assert row["ttft_p50_ms"] == 6.5


def test_vllm_original_rows_normalize_median_column_names(tmp_path: Path) -> None:
    root = tmp_path / "rtx3050ti-laptop"
    (root / "vllm").mkdir(parents=True)
    (root / "vllm" / "summary.csv").write_text(
        "concurrency,ttft_median_ms,tpot_median_ms\n"
        "1,43.74,16.11\n"
        "2,77.25,25.03\n",
        encoding="utf-8",
    )

    rows = vllm_original_rows(root)

    assert rows[0]["ttft_p50_ms"] == 43.74
    assert rows[0]["tpot_p50_ms"] == 16.11
    assert rows[1]["ttft_p50_ms"] == 77.25


def test_summarize_resource_profile(tmp_path: Path) -> None:
    profile = tmp_path / "resources.csv"
    profile.write_text(
        "timestamp,cpu_percent,cpu_percent_per_core,ram_used_mib,"
        "ram_available_mib,ram_percent,temperature_c,power_draw_w,"
        "utilization_gpu_pct,utilization_memory_pct,graphics_clock_mhz,"
        "memory_used_mib,memory_total_mib\n"
        "2026-11-30T20:00:00Z,20,[],16000,16000,50,45,50,60,13,2750,1900,16311\n"
        "2026-11-30T20:00:01Z,30,[],17000,15000,54,46,60,70,14,2760,2000,16311\n",
        encoding="utf-8",
    )

    summary = summarize_profile(profile, 100.0, 10, 60)

    assert summary["cpu"]["percent_mean"] == 25
    assert summary["ram"]["used_mib_median"] == 16500
    assert summary["gpu"]["temperature_c_max"] == 46
    assert summary["power_efficiency"]["mean_gpu_power_w"] == 55
    assert summary["power_efficiency"]["output_tokens_per_second_per_gpu_watt"] > 1.8
    assert summary["noise"]["captured"] is False
