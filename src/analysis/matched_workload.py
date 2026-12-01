"""Compare direct decode and vLLM-served decode on identical prompt/output workloads.

This module answers a specific piece of reviewer feedback on the original
benchmarks: the direct-decode experiments (baseline, KV-cache, batching) used a
trivial 4-token prompt while the vLLM experiments used a 128-token prompt, so the
two paths were never actually comparable. Here both paths are run with the same
SHORT (32 prompt / 32 output) and LONG (512 prompt / 32 output) token budgets, so
prefill (prompt processing) and decode (token generation) can be compared across
paths instead of across mismatched workloads. Any machine/path/workload cell that
has not been run yet is reported as NOT_ATTEMPTED with a reproduction command
instead of being silently left out of the comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.analysis.machine_results import hardware_label, percentile, save_figure

WORKLOADS = {
    "short": {"prompt_tokens": 32, "output_tokens": 32},
    "long": {"prompt_tokens": 512, "output_tokens": 32},
}

REPRO_COMMANDS = {
    "direct_decode": (
        "python -m src.inference.kv_cache --prompt-token-counts 32,512 "
        "--max-new-tokens 32 --warmup 1 --runs 5 --mode on "
        "--csv results/machines/{machine}/matched-workload/direct/runs.csv"
    ),
    "vllm_served": (
        "guidellm run --scenario "
        "results/machines/{machine}/matched-workload/vllm/matched_{workload}.json "
        "--disable-console-interactive"
    ),
}


def load_direct_rows(root: Path) -> list[dict]:
    direct_csv = root / "matched-workload/direct/runs.csv"
    if not direct_csv.exists():
        return []
    data = pd.read_csv(direct_csv)
    rows = []
    for workload, spec in WORKLOADS.items():
        group = data[data["prompt_tokens"] == spec["prompt_tokens"]]
        if group.empty:
            continue
        rows.append({
            "machine": root.name,
            "path": "direct_decode",
            "workload": workload,
            "prompt_tokens": spec["prompt_tokens"],
            "output_tokens": spec["output_tokens"],
            "concurrency": 1,
            "successful": int(len(group)),
            "errored": 0,
            "incomplete": 0,
            "prefill_or_ttft_p50_ms": percentile(group["prefill_ms"], 50),
            "prefill_or_ttft_p95_ms": percentile(group["prefill_ms"], 95),
            "decode_or_tpot_p50_ms": percentile(group["tpot_ms"], 50),
            "decode_or_tpot_p95_ms": percentile(group["tpot_ms"], 95),
            "output_tps": percentile(group["throughput_tokens_per_second"], 50),
            "notes": "Single in-flight request, KV-cache on, PyTorch eager decode.",
        })
    return rows


def load_vllm_rows(root: Path) -> list[dict]:
    rows = []
    for workload, spec in WORKLOADS.items():
        json_path = root / f"matched-workload/vllm/{workload}_benchmarks.json"
        if not json_path.exists():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for benchmark in data["benchmarks"]:
            metrics = benchmark["metrics"]
            totals = metrics["request_totals"]
            warnings = benchmark.get("warnings") or []
            note = "; ".join(
                warning.get("note", warning.get("message", ""))
                for warning in warnings
            )
            rows.append({
                "machine": root.name,
                "path": "vllm_served",
                "workload": workload,
                "prompt_tokens": spec["prompt_tokens"],
                "output_tokens": spec["output_tokens"],
                "concurrency": benchmark["config"]["strategy"]["streams"],
                "successful": totals["successful"],
                "errored": totals["errored"],
                "incomplete": totals["incomplete"],
                "prefill_or_ttft_p50_ms": metrics["time_to_first_token_ms"]["successful"]["median"],
                "prefill_or_ttft_p95_ms": metrics["time_to_first_token_ms"]["successful"]["percentiles"]["p95"],
                "decode_or_tpot_p50_ms": metrics["time_per_output_token_ms"]["successful"]["median"],
                "decode_or_tpot_p95_ms": metrics["time_per_output_token_ms"]["successful"]["percentiles"]["p95"],
                "output_tps": metrics["output_tokens_per_second"]["successful"]["mean"],
                "notes": note,
            })
    return rows


def generate_matched_workload(root: Path, hardware: dict) -> pd.DataFrame | None:
    """Build the matched-workload summary CSV and prefill/decode scaling charts."""
    rows = load_direct_rows(root) + load_vllm_rows(root)
    if not rows:
        return None

    summary = pd.DataFrame(rows).sort_values(["path", "workload", "concurrency"])
    out_dir = root / "matched-workload"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "summary.csv", index=False)

    label = hardware_label(hardware)
    single_stream = summary[summary["concurrency"] == 1]

    fig, axis = plt.subplots(figsize=(9, 5))
    for path, group in single_stream.groupby("path"):
        group = group.sort_values("prompt_tokens")
        axis.plot(
            group["prompt_tokens"],
            group["prefill_or_ttft_p50_ms"],
            marker="o",
            label=path,
        )
    axis.set_title(f"{root.name}: Prefill/TTFT vs Prompt Length (single stream)")
    axis.set_xlabel("Prompt tokens")
    axis.set_ylabel("Milliseconds (P50)")
    axis.set_xticks(sorted({spec["prompt_tokens"] for spec in WORKLOADS.values()}))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.text(0.5, 0.01, label, ha="center", fontsize=8)
    save_figure(fig, out_dir / "prefill_scaling.png")

    fig, axis = plt.subplots(figsize=(9, 5))
    for path, group in single_stream.groupby("path"):
        group = group.sort_values("prompt_tokens")
        axis.plot(
            group["prompt_tokens"],
            group["decode_or_tpot_p50_ms"],
            marker="o",
            label=path,
        )
    axis.set_title(f"{root.name}: Decode/TPOT vs Prompt Length (single stream)")
    axis.set_xlabel("Prompt tokens")
    axis.set_ylabel("Milliseconds (P50)")
    axis.set_xticks(sorted({spec["prompt_tokens"] for spec in WORKLOADS.values()}))
    axis.grid(alpha=0.25)
    axis.legend()
    fig.text(0.5, 0.01, label, ha="center", fontsize=8)
    save_figure(fig, out_dir / "decode_scaling.png")

    return summary


def build_fit_matrix(machines_root: Path, machine_names: list[str]) -> pd.DataFrame:
    """Record an explicit OK / NOT_ATTEMPTED outcome for every machine/path/workload cell."""
    rows = []
    for machine in machine_names:
        summary_path = machines_root / machine / "matched-workload" / "summary.csv"
        summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
        for path in ("direct_decode", "vllm_served"):
            for workload, spec in WORKLOADS.items():
                cell = (
                    summary[(summary["path"] == path) & (summary["workload"] == workload)]
                    if not summary.empty
                    else summary
                )
                if cell.empty:
                    status = "NOT_ATTEMPTED"
                    concurrency_levels = ""
                    notes = REPRO_COMMANDS[path].format(machine=machine, workload=workload)
                else:
                    successful_total = int(cell["successful"].sum())
                    errored_total = int(cell["errored"].sum())
                    incomplete_total = int(cell["incomplete"].sum())
                    if errored_total:
                        status = "PARTIAL_ERRORS"
                    elif incomplete_total:
                        status = "PARTIAL_INCOMPLETE"
                    else:
                        status = "OK"
                    concurrency_levels = ",".join(
                        str(value) for value in sorted(cell["concurrency"].unique())
                    )
                    cell_notes = "; ".join(
                        note for note in cell["notes"].dropna().unique() if note
                    )
                    totals = (
                        f"successful={successful_total}, errored={errored_total}, "
                        f"incomplete={incomplete_total}"
                    )
                    notes = f"{totals}; {cell_notes}" if cell_notes else totals
                rows.append({
                    "machine": machine,
                    "path": path,
                    "workload": workload,
                    "prompt_tokens": spec["prompt_tokens"],
                    "output_tokens": spec["output_tokens"],
                    "status": status,
                    "concurrency_levels": concurrency_levels,
                    "notes": notes,
                })
    matrix = pd.DataFrame(rows)
    matrix.to_csv(machines_root / "matched-workload-fit-matrix.csv", index=False)
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Build matched short/long workload comparison")
    parser.add_argument("--root", type=Path, required=True, help="Path to results/machines/<machine>")
    parser.add_argument(
        "--machines",
        type=str,
        default="gm700-desktop,rtx3050ti-laptop",
        help="Comma-separated machine directory names for the fit matrix",
    )
    args = parser.parse_args()

    hardware = json.loads((args.root / "hardware.json").read_text(encoding="utf-8"))
    generate_matched_workload(args.root, hardware)
    build_fit_matrix(args.root.parent, [name.strip() for name in args.machines.split(",")])


if __name__ == "__main__":
    main()
