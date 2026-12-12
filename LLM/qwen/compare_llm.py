import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MAPS = ("simple_intersection", "o_cho_dua", "bigc_thang_long")
SCENARIOS = ("low", "medium", "high", "imbalance")
SEEDS = (57, 367, 1024)

METRICS = (
    "mean_queue",
    "max_queue",
    "mean_total_waiting_time",
    "max_total_waiting_time",
)
EXPECTED = {(s, m) for s in SCENARIOS for m in METRICS}
SAMPLE_FIELDS = (
    "sample_count",
    "first_sample_time",
    "last_sample_time",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def index_records(records, path, map_name, seed):
    indexed = {}

    for record in records:
        require(record["seed"] == seed, f"Wrong seed: {path}")
        require(
            record.get("map", map_name) == map_name,
            f"Wrong map: {path}",
        )

        key = (record["scenario"], record["metric"])
        require(key not in indexed, f"Duplicate {key}: {path}")
        indexed[key] = record

    require(
        set(indexed) == EXPECTED,
        f"Missing or unexpected scenario/metric combinations: {path}",
    )
    return indexed


def load_summary(path, map_name, seed, controller):
    indexed = index_records(
        read_records(path), path, map_name, seed
    )

    for record in indexed.values():
        require(
            record["controller"] == controller,
            f"Wrong controller: {path}",
        )
    return indexed


def load_baseline(folder, map_name, seed, controller):
    summary_path = folder / f"{controller}_summary_seed{seed}.jsonl"

    if summary_path.exists():
        return load_summary(
            summary_path, map_name, seed, controller
        )

    # Simple's supplied results contain comparison files rather
    # than separate FT/RB summaries. Recover their metric values.
    comparison_path = folder / f"baseline_comparison_seed{seed}.jsonl"
    indexed = index_records(
        read_records(comparison_path),
        comparison_path,
        map_name,
        seed,
    )

    recovered = {}

    for key, record in indexed.items():
        require(
            record["baseline"] == "fixed_time"
            and record["candidate"] == "rule_based",
            f"Unexpected controllers: {comparison_path}",
        )
        field = (
            "baseline_value"
            if controller == "fixed_time"
            else "candidate_value"
        )
        recovered[key] = {"value": record[field]}

    print(
        f"NOTE: {map_name}, seed {seed}, {controller}: "
        "using existing comparison values; "
        "sampling metadata unavailable."
    )
    return recovered


def valid_value(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value >= 0
    )


def main():
    outputs = {}

    # Prepare and validate all comparisons before writing.
    for map_name in MAPS:
        for seed in SEEDS:
            folder = ROOT / "results" / map_name / f"seed{seed}"

            llm = load_summary(
                folder / f"llm_summary_seed{seed}.jsonl",
                map_name,
                seed,
                "llm",
            )

            for controller, short_name in (
                ("fixed_time", "ft"),
                ("rule_based", "rb"),
            ):
                baseline = load_baseline(
                    folder, map_name, seed, controller
                )
                comparisons = []

                for scenario in SCENARIOS:
                    for metric in METRICS:
                        key = (scenario, metric)
                        base_record = baseline[key]
                        llm_record = llm[key]

                        # Reject mismatched sample windows when
                        # the baseline provides that metadata.
                        for field in SAMPLE_FIELDS:
                            if field in base_record:
                                require(
                                    math.isclose(
                                        base_record[field],
                                        llm_record[field],
                                        rel_tol=0,
                                        abs_tol=1e-6,
                                    ),
                                    f"Sampling mismatch: {map_name}, "
                                    f"{scenario}, seed {seed}, "
                                    f"{controller}, {field}",
                                )

                        base_value = base_record["value"]
                        llm_value = llm_record["value"]

                        require(
                            valid_value(base_value)
                            and valid_value(llm_value),
                            f"Invalid metric: {map_name}, {key}, "
                            f"seed {seed}",
                        )

                        # Percentage reduction is undefined
                        # when the baseline is zero.
                        reduction = (
                            (base_value - llm_value)
                            / base_value * 100
                            if base_value != 0
                            else None
                        )

                        comparisons.append({
                            "map": map_name,
                            "scenario": scenario,
                            "seed": seed,
                            "metric": metric,
                            "baseline": controller,
                            "candidate": "llm",
                            "baseline_value": base_value,
                            "candidate_value": llm_value,
                            "reduction_percent": reduction,
                        })

                output_path = (
                    folder
                    / f"llm_vs_{short_name}_seed{seed}.jsonl"
                )
                outputs[output_path] = comparisons

    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Comparison files already exist:\n"
            + "\n".join(existing)
        )

    for path, records in outputs.items():
        with path.open("x", encoding="utf-8") as f:
            for record in records:
                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        allow_nan=False,
                    ) + "\n"
                )

        print(
            f"Saved: {path.relative_to(ROOT)} "
            f"| {len(records)} records"
        )

    print("\nDone: 18 comparison files → 288 metric records.")


if __name__ == "__main__":
    main()
