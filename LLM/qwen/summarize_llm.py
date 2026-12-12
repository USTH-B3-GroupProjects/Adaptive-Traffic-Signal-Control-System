import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]

MAPS = ("simple_intersection", "o_cho_dua", "bigc_thang_long")
SCENARIOS = ("low", "medium", "high", "imbalance")
SEEDS = (57, 367, 1024)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_run(path, map_name, scenario, seed):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return summarize_rows(rows, path, map_name, scenario, seed)


def traffic_metrics(queues, waiting_times):
    return {
        "mean_queue": mean(queues),
        "max_queue": max(queues),
        "mean_total_waiting_time": mean(waiting_times),
        "max_total_waiting_time": max(waiting_times),
    }


def summarize_rows(rows, path, map_name, scenario, seed):
    require(bool(rows), f"Empty log: {path}")

    queues = []
    waiting_times = []

    for index, row in enumerate(rows):
        label = f"{path.name}, record {index + 1}"

        require(
            (row["map"], row["scenario"], row["seed"], row["controller"])
            == (map_name, scenario, seed, "llm"),
            f"Incorrect run metadata: {label}",
        )
        require(
            math.isclose(row["decision_interval"], 5, abs_tol=1e-6),
            f"Unexpected sampling interval: {label}",
        )
        require(
            math.isclose(
                row["simulation_time"], index * 5,
                rel_tol=0, abs_tol=1e-6,
            ),
            f"Missing or duplicate sample time: {label}",
        )
        require(
            math.isclose(
                row["next_time"], (index + 1) * 5,
                rel_tol=0, abs_tol=1e-6,
            ),
            f"Unexpected next_time: {label}",
        )

        for field in ("total_queue", "total_waiting_time"):
            value = row[field]
            require(
                type(value) in (int, float)
                and math.isfinite(value)
                and value >= 0,
                f"Invalid {field}: {label}",
            )

        if index < len(rows) - 1:
            require(
                row["execution"]["end_reason"] is None,
                f"End marker before final record: {label}",
            )

        queues.append(row["total_queue"])
        waiting_times.append(row["total_waiting_time"])

    require(
        rows[-1]["execution"]["end_reason"] == "time_limit",
        f"Run did not finish with time_limit: {path}",
    )

    # Preserve full precision; round only when displaying tables.
    return [
        {
            "map": map_name,
            "scenario": scenario,
            "seed": seed,
            "controller": "llm",
            "metric": metric,
            "value": value,
            "sample_count": len(rows),
            "first_sample_time": rows[0]["simulation_time"],
            "last_sample_time": rows[-1]["simulation_time"],
        }
        for metric, value in traffic_metrics(queues, waiting_times).items()
    ]


def main():
    outputs = {}

    # Validate every input before writing any summary.
    for map_name in MAPS:
        for seed in SEEDS:
            records = []

            for scenario in SCENARIOS:
                log_path = (
                    ROOT / "LLM" / "qwen" / "logs" / map_name / f"seed{seed}"
                    / f"llm_{scenario}_seed{seed}.jsonl"
                )
                records.extend(
                    summarize_run(log_path, map_name, scenario, seed)
                )

            output_path = (
                ROOT / "results" / map_name / f"seed{seed}"
                / f"llm_summary_seed{seed}.jsonl"
            )
            outputs[output_path] = records

    # Avoid accidentally replacing earlier results.
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Summary files already exist:\n" + "\n".join(existing)
        )

    for path, records in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("x", encoding="utf-8") as f:
            for record in records:
                f.write(
                    json.dumps(
                        record, ensure_ascii=False, allow_nan=False
                    ) + "\n"
                )

        print(f"Saved: {path.relative_to(ROOT)} | {len(records)} records")

    print("\nDone: 36 runs → 9 summary files → 144 metric records.")


if __name__ == "__main__":
    main()
