"""Audit prompt/output consistency and tail latency availability in raw results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MACHINES = ("gm700-desktop", "rtx3050ti-laptop")


def quantile(values: pd.Series, percent: float) -> float:
    return float(values.quantile(percent / 100))


def direct_rows(root: Path) -> list[dict]:
    path = root / "baseline/runs.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path)
    result = []
    for _, group in data.groupby(["prompt_tokens", "generated_tokens"], dropna=False):
        prompt_tokens = int(group["prompt_tokens"].iloc[0])
        output_tokens = int(group["generated_tokens"].iloc[0])
        result.append({
            "machine": root.name,
            "experiment": "direct",
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "runs": len(group),
            "ttft_p50_ms": quantile(group["ttft_ms"], 50),
            "ttft_p95_ms": quantile(group["ttft_ms"], 95),
            "ttft_p99_ms": quantile(group["ttft_ms"], 99),
            "tpot_p50_ms": quantile(group["tpot_ms"], 50),
            "tpot_p95_ms": quantile(group["tpot_ms"], 95),
            "tpot_p99_ms": quantile(group["tpot_ms"], 99),
            "e2e_p50_ms": quantile(group["end_to_end_ms"], 50),
            "e2e_p95_ms": quantile(group["end_to_end_ms"], 95),
            "e2e_p99_ms": quantile(group["end_to_end_ms"], 99),
            "status": "captured",
        })
    return result


def kv_rows(root: Path) -> list[dict]:
    path = root / "kv-cache/runs.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path)
    result = []
    for (prompt_tokens, output_tokens, cache), group in data.groupby(
        ["prompt_tokens", "max_new_tokens", "kv_cache_enabled"], dropna=False
    ):
        result.append({
            "machine": root.name,
            "experiment": f"kv_cache_{'on' if bool(cache) else 'off'}",
            "prompt_tokens": int(prompt_tokens),
            "output_tokens": int(output_tokens),
            "runs": len(group),
            "ttft_p50_ms": quantile(group["ttft_ms"], 50),
            "ttft_p95_ms": quantile(group["ttft_ms"], 95),
            "ttft_p99_ms": quantile(group["ttft_ms"], 99),
            "tpot_p50_ms": quantile(group["tpot_ms"], 50),
            "tpot_p95_ms": quantile(group["tpot_ms"], 95),
            "tpot_p99_ms": quantile(group["tpot_ms"], 99),
            "e2e_p50_ms": quantile(group["end_to_end_ms"], 50),
            "e2e_p95_ms": quantile(group["end_to_end_ms"], 95),
            "e2e_p99_ms": quantile(group["end_to_end_ms"], 99),
            "status": "captured",
        })
    return result


def batching_rows(root: Path) -> list[dict]:
    path = root / "batching/runs.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path)
    result = []
    for batch_size, group in data.groupby("batch_size"):
        prompt_tokens = int(group["prompt_tokens"].iloc[0]) if "prompt_tokens" in group else 4
        output_tokens = int(group["max_new_tokens"].iloc[0]) if "max_new_tokens" in group else 32
        result.append({
            "machine": root.name,
            "experiment": f"batch_{int(batch_size)}",
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "runs": len(group),
            "ttft_p50_ms": None,
            "ttft_p95_ms": None,
            "ttft_p99_ms": None,
            "tpot_p50_ms": None,
            "tpot_p95_ms": None,
            "tpot_p99_ms": None,
            "e2e_p50_ms": quantile(group["batch_latency_ms"], 50),
            "e2e_p95_ms": quantile(group["batch_latency_ms"], 95),
            "e2e_p99_ms": quantile(group["batch_latency_ms"], 99),
            "status": "tail_latency_captured; per-request_ttft_tpot_not_captured",
        })
    return result


def matched_rows(root: Path) -> list[dict]:
    path = root / "matched-workload/summary.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path)
    result = []
    for (experiment, workload, concurrency), group in data.groupby(
        ["path", "workload", "concurrency"], dropna=False
    ):
        result.append({
            "machine": root.name,
            "experiment": f"{experiment}_{workload}_c{int(concurrency)}",
            "prompt_tokens": int(group["prompt_tokens"].iloc[0]),
            "output_tokens": int(group["output_tokens"].iloc[0]),
            "runs": int(group["successful"].sum()),
            "ttft_p50_ms": quantile(
                pd.Series([float(v) for v in group["prefill_or_ttft_p50_ms"]]), 50
            ),
            "ttft_p95_ms": quantile(
                pd.Series([float(v) for v in group["prefill_or_ttft_p95_ms"]]), 95
            ),
            "ttft_p99_ms": None,
            "tpot_p50_ms": quantile(
                pd.Series([float(v) for v in group["decode_or_tpot_p50_ms"]]), 50
            ),
            "tpot_p95_ms": quantile(
                pd.Series([float(v) for v in group["decode_or_tpot_p95_ms"]]), 95
            ),
            "tpot_p99_ms": None,
            "e2e_p50_ms": None,
            "e2e_p95_ms": None,
            "e2e_p99_ms": None,
            "status": "matched_workload; p99_not_captured",
        })
    return result


def vllm_original_rows(root: Path) -> list[dict]:
    path = root / "vllm/summary.csv"
    if not path.exists():
        return []
    data = pd.read_csv(path)
    result = []
    for _, row in data.iterrows():
        ttft_p50 = row.get(
            "ttft_p50_ms",
            row.get("ttft_median_ms", row.get("ttft_median")),
        )
        ttft_p95 = row.get("ttft_p95_ms")
        tpot_p50 = row.get(
            "tpot_p50_ms",
            row.get("tpot_median_ms", row.get("tpot_median")),
        )
        result.append({
            "machine": root.name,
            "experiment": f"vllm_c{int(row['concurrency'])}",
            "prompt_tokens": 128,
            "output_tokens": 32,
            "runs": None,
            "ttft_p50_ms": ttft_p50,
            "ttft_p95_ms": ttft_p95,
            "ttft_p99_ms": None,
            "tpot_p50_ms": tpot_p50,
            "tpot_p95_ms": None,
            "tpot_p99_ms": None,
            "e2e_p50_ms": None,
            "e2e_p95_ms": None,
            "e2e_p99_ms": None,
            "status": "128_token_original_workload; p99_not_captured",
        })
    return result


def generate_audit(machines_root: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for machine in MACHINES:
        root = machines_root / machine
        if not root.exists():
            continue
        rows.extend(direct_rows(root))
        rows.extend(kv_rows(root))
        rows.extend(batching_rows(root))
        rows.extend(vllm_original_rows(root))
        rows.extend(matched_rows(root))

    audit = pd.DataFrame(rows).sort_values(
        ["machine", "experiment", "prompt_tokens", "output_tokens"]
    )
    audit.to_csv(machines_root / "methodology-consistency.csv", index=False)
    return audit


def render_markdown(audit: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Methodology Consistency and Tail-Latency Audit",
        "",
        "This audit does not invent missing measurements. It combines existing",
        "raw run files and summary CSVs, records P50/P95/P99 where available,",
        "and marks missing tail metrics explicitly.",
        "",
        "| Machine | Experiment | Prompt | Output | Runs | TTFT P50/P95/P99 | TPOT P50/P95/P99 | Batch/E2E P50/P95/P99 | Status |",
        "|---|---|---:|---:|---:|---|---|---|---|",
    ]
    for _, row in audit.iterrows():
        def cells(*names: str) -> str:
            values = []
            for name in names:
                value = row[name]
                values.append("n/c" if pd.isna(value) else f"{float(value):.3f}")
            return " / ".join(values)

        lines.append(
            f"| {row['machine']} | {row['experiment']} | {int(row['prompt_tokens'])} | "
            f"{int(row['output_tokens'])} | "
            f"{'n/c' if pd.isna(row['runs']) else int(row['runs'])} | "
            f"{cells('ttft_p50_ms','ttft_p95_ms','ttft_p99_ms')} ms | "
            f"{cells('tpot_p50_ms','tpot_p95_ms','tpot_p99_ms')} ms | "
            f"{cells('e2e_p50_ms','e2e_p95_ms','e2e_p99_ms')} ms | "
            f"{row['status']} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "- Direct and KV-cache raw run CSVs support TTFT, TPOT, and E2E P50/P95/P99.",
        "- Original fixed-batching runs support batch-latency P50/P95/P99 but do not record per-request TTFT/TPOT.",
        "- Original vLLM summaries use 128 prompt tokens and 32 output tokens and expose P50/P95 TTFT; P99 and TPOT P95/P99 are not consistently captured.",
        "- Part 2 uses 32/32 and 512/32 matched workloads and exposes P50/P95 where the serving and direct summaries support it.",
        "- Values labeled `n/c` were not captured and should not be inferred from another prompt length or experiment.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit benchmark methodology consistency")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/machines"),
        help="Root containing gm700-desktop and rtx3050ti-laptop",
    )
    args = parser.parse_args()

    audit = generate_audit(args.root)
    render_markdown(audit, args.root / "methodology-consistency.md")
    print(f"generated {len(audit)} audit rows")


if __name__ == "__main__":
    main()
