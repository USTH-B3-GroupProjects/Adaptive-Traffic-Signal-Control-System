import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2]

MAPS = {
    "simple_intersection": "Simple intersection",
    "o_cho_dua": "Ô Chợ Dừa",
    "bigc_thang_long": "BigC Thăng Long",
}
SCENARIOS = ("low", "medium", "high", "imbalance")
SEEDS = (57, 367, 1024)
METRICS = (
    "mean_queue",
    "max_queue",
    "mean_total_waiting_time",
    "max_total_waiting_time",
)
EXPECTED = {(s, m) for s in SCENARIOS for m in METRICS}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_comparison(map_name, seed, short_name, controller):
    path = (
        ROOT / "results" / map_name / f"seed{seed}"
        / f"llm_vs_{short_name}_seed{seed}.jsonl"
    )

    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    indexed = {}

    for record in records:
        require(
            record["map"] == map_name
            and record["seed"] == seed
            and record["baseline"] == controller
            and record["candidate"] == "llm",
            f"Incorrect metadata: {path}",
        )

        key = (record["scenario"], record["metric"])
        require(key not in indexed, f"Duplicate {key}: {path}")

        for field in ("baseline_value", "candidate_value"):
            value = record[field]
            require(
                type(value) in (int, float)
                and math.isfinite(value)
                and value >= 0,
                f"Invalid {field}: {path}",
            )

        indexed[key] = record

    require(set(indexed) == EXPECTED, f"Incomplete data: {path}")
    return indexed


def format_stats(values):
    # Sample standard deviation: ddof=1.
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def format_reduction(baseline_values, llm_values):
    baseline_mean = mean(baseline_values)
    if baseline_mean == 0:
        return "N/A"

    reduction = (
        (baseline_mean - mean(llm_values))
        / baseline_mean * 100
    )
    return f"{reduction:.2f}%"


def build_report(map_name, title):
    ft_comparisons = {}
    rb_comparisons = {}

    for seed in SEEDS:
        ft_comparisons[seed] = load_comparison(
            map_name, seed, "ft", "fixed_time"
        )
        rb_comparisons[seed] = load_comparison(
            map_name, seed, "rb", "rule_based"
        )

    lines = [
        f"# {title}: FT–RB–LLM comparison",
        "",
        "Seeds: 57, 367, 1024.",
        "",
        "Values are mean ± sample SD across three seeds (ddof=1).",
        "Each run's metrics are calculated before aggregation across seeds.",
        "",
        "Reduction (%) = (baseline mean − LLM mean) / baseline mean × 100.",
        "Positive = LLM better; negative = LLM worse; N/A = zero baseline.",
        "",
    ]

    if map_name == "simple_intersection":
        lines.extend([
            "Note: FT/RB values come from existing comparison files.",
            "Their sampling windows still require confirmation from "
            "the original summaries or logs.",
            "",
        ])

    for scenario in SCENARIOS:
        lines.extend([
            f"## {scenario.capitalize()}",
            "",
            "| Metric | FT (mean ± SD) | RB (mean ± SD) "
            "| LLM (mean ± SD) | LLM reduction vs FT "
            "| LLM reduction vs RB |",
            "|---|---:|---:|---:|---:|---:|",
        ])

        for metric in METRICS:
            key = (scenario, metric)
            ft_values = []
            rb_values = []
            llm_values = []

            for seed in SEEDS:
                ft_row = ft_comparisons[seed][key]
                rb_row = rb_comparisons[seed][key]

                require(
                    math.isclose(
                        ft_row["candidate_value"],
                        rb_row["candidate_value"],
                        rel_tol=1e-12,
                        abs_tol=1e-9,
                    ),
                    f"LLM values disagree: {map_name}, {seed}, {key}",
                )

                ft_values.append(ft_row["baseline_value"])
                rb_values.append(rb_row["baseline_value"])
                llm_values.append(ft_row["candidate_value"])

            unit = "vehicles" if metric.endswith("queue") else "s"

            lines.append(
                f"| `{metric}` ({unit}) "
                f"| {format_stats(ft_values)} "
                f"| {format_stats(rb_values)} "
                f"| {format_stats(llm_values)} "
                f"| {format_reduction(ft_values, llm_values)} "
                f"| {format_reduction(rb_values, llm_values)} |"
            )

        lines.append("")

    return "\n".join(lines) + "\n"


def main():
    output_dir = ROOT / "results" / "comparison_result"

    # Validate all three maps before writing.
    outputs = {
        output_dir / f"avg_llm_{map_name}_result.md":
        build_report(map_name, title)
        for map_name, title in MAPS.items()
    }

    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(
            "Reports already exist:\n" + "\n".join(existing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    for path, content in outputs.items():
        with path.open("x", encoding="utf-8") as f:
            f.write(content)
        print(f"Saved: {path.relative_to(ROOT)}")

    print("\nDone: 3 reports, each containing 4 scenario tables.")


if __name__ == "__main__":
    main()
