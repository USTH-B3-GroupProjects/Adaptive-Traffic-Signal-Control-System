"""Summarize direct LLM V3 comparison and validation runs from raw logs."""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import NamedTemporaryFile

from LLM.qwen.compare_llm import METRICS, read_records, valid_value
from LLM.qwen.summarize_llm import (
    ROOT, SCENARIOS, SEEDS, require, summarize_rows, traffic_metrics,
)

MAP_TITLES = {
    "simple_intersection": "Simple intersection",
    "o_cho_dua": "Ô Chợ Dừa",
    "bigc_thang_long": "BigC Thăng Long",
}
VALIDATION_SEEDS = (2027, 2028)
COMPARISON_BASELINES = {"fixed_time": "ft", "rule_based": "rb", "llm_v1": "v1"}
CONTROLLER_TITLES = {"fixed_time": "FT", "rule_based": "RB", "llm_v1": "LLM V1"}
BASELINE_LOG_DIRS = {
    "fixed_time": "FixedTime/logs",
    "rule_based": "RuleBased/logs",
    "llm_v1": "LLM/qwen/logs",
}
V3 = "llm_v3_labels"
OUTPUT_ROOT = ROOT / "results" / V3


def reduction(baseline, candidate):
    return (baseline - candidate) / baseline * 100 if baseline else None


def percent(value):
    return "N/A" if value is None else f"{value:.2f}%"


def stats(values):
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def jsonl(records):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records)


def run_path(log_root, map_name, scenario, seed, controller):
    return log_root / map_name / f"seed{seed}" / f"{controller}_{scenario}_seed{seed}.jsonl"


def check_baseline_rows(rows, v3_rows, path, map_name, scenario, seed, controller):
    require(len(rows) == len(v3_rows), f"Different sample counts: {path}")
    for row, v3_row in zip(rows, v3_rows, strict=True):
        # The original simple-map RB runner used a hyphen in this field.
        logged_controller = row["controller"].replace("-", "_")
        metadata = (row.get("map", map_name), row["scenario"], row["seed"], logged_controller)
        require(metadata == (map_name, scenario, seed, controller), f"Wrong run metadata: {path}")
        require(
            math.isclose(row["simulation_time"], v3_row["simulation_time"], rel_tol=0, abs_tol=1e-6),
            f"Sampling mismatch at t={v3_row['simulation_time']}: {path}",
        )


def baseline_metrics(rows, path):
    queues = []
    waiting_times = []
    for row in rows:
        # The original simple-map logs store queues separately for NS and EW.
        queue = row["total_queue"] if "total_queue" in row else sum(row["queues"].values())
        waiting_time = row["total_waiting_time"]
        require(valid_value(queue) and valid_value(waiting_time), f"Invalid traffic sample: {path}")
        queues.append(queue)
        waiting_times.append(waiting_time)
    return traffic_metrics(queues, waiting_times)


def identity(rows, path, observation_variant, action_labels):
    versions = set()
    for row in rows:
        require(
            row.get("observation_variant", "original") == observation_variant
            and row.get("action_label_variant", "original") == action_labels,
            f"Wrong observation or action labels: {path}",
        )
        versions.add((row["model"], row["prompt_sha256"]))
    require(len(versions) == 1, f"Expected one model and prompt hash: {path}")
    return versions.pop()


def read_baseline(controller, map_name, scenario, seed, v3_rows):
    log_root = ROOT / BASELINE_LOG_DIRS[controller]
    logged_controller = "llm" if controller == "llm_v1" else controller
    path = run_path(log_root, map_name, scenario, seed, logged_controller)
    rows = read_records(path)
    check_baseline_rows(rows, v3_rows, path, map_name, scenario, seed, logged_controller)
    return path, rows


@dataclass
class DecisionStats:
    sources: Counter = field(default_factory=Counter)
    call_latencies: list = field(default_factory=list)
    step_latencies: list = field(default_factory=list)
    matched_rb_actions: int = 0

    def collect(self, rows, rb_rows, path):
        for row, rb_row in zip(rows, rb_rows, strict=True):
            step_calls = []
            executed = row["execution"]["executed_action"]
            rb_tls = rb_row.get("tls")
            if rb_tls:
                rb_executed = {tls_id: tls["executed_action"] for tls_id, tls in rb_tls.items()}
            else:
                # Older single-TLS RB logs use a top-level executed action.
                require(len(executed) == 1, f"Missing RB TLS actions: {path}")
                tls_id = rb_row.get("tls_id", next(iter(executed)))
                rb_executed = {tls_id: rb_row["executed_action"]}
            require(executed.keys() == rb_executed.keys() == row["tls"].keys(), f"TLS mismatch: {path}")

            for tls_id, entry in row["tls"].items():
                decision = entry["decision"]
                source = decision["source"]
                latency = decision["latency_s"]
                allowed = entry["observation"]["allowed_actions"]
                require(
                    source in {"llm", "fallback", "timing_constraint"}
                    and valid_value(latency)
                    and decision["action"] in allowed
                    and len(allowed) == (1 if source == "timing_constraint" else 2),
                    f"Invalid decision at t={row['simulation_time']} for {tls_id}: {path}",
                )
                self.sources[source] += 1
                self.matched_rb_actions += executed[tls_id] == rb_executed[tls_id]
                if source != "timing_constraint":
                    step_calls.append(latency)

            if step_calls:
                self.call_latencies.extend(step_calls)
                self.step_latencies.append(math.fsum(step_calls))


def traffic_table(title, seeds, values, baselines, v3_identity, observation_variant):
    model, prompt_hash = v3_identity
    lines = [
        f"# {title}",
        "",
        f"Seeds used in this table are {', '.join(map(str, seeds))}.",
        "Values are mean ± sample SD across seeds (ddof=1). Each run is summarized first.",
        "All controllers use the same 5 s sample timestamps within each map, scenario, and seed.",
        "Mean and maximum waiting time summarize snapshots of summed incoming-lane waiting time.",
        "",
        f"V3 uses `{model}` with `{observation_variant}` and descriptive action labels.",
        f"V3 effective prompt SHA-256 is `{prompt_hash}`.",
        "",
        "A positive reduction means a lower V3 value. The reduction is calculated as "
        "100 × (baseline mean − V3 mean) / baseline mean using unrounded means.",
    ]
    if "llm_v1" in baselines:
        lines.extend([
            "V3 versus V1 measures the combined changes to the prompt, observation, and action labels.",
            "These comparison seeds were inspected during V1 evaluation.",
        ])
    else:
        lines.append("These seeds were used to check the frozen V3 candidate against RB.")

    labels = [CONTROLLER_TITLES[c] for c in baselines]
    header = ["Metric", *labels, "LLM V3", *(f"V3 reduction vs {label}" for label in labels)]
    for scenario in SCENARIOS:
        lines.extend([
            "",
            f"## {scenario.capitalize()}",
            "",
            "| " + " | ".join(header) + " |",
            "|---|" + "---:|" * (len(header) - 1),
        ])
        for metric in METRICS:
            samples = {
                c: [values[c, scenario, seed][metric] for seed in seeds]
                for c in (*baselines, V3)
            }
            v3_mean = mean(samples[V3])
            unit = "vehicles" if metric.endswith("queue") else "s"
            cells = [
                f"`{metric}` ({unit})",
                *(stats(samples[c]) for c in (*baselines, V3)),
                *(percent(reduction(mean(samples[c]), v3_mean)) for c in baselines),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def latency_summary(values):
    if not values:
        return "N/A"
    values = sorted(values)
    return f"{median(values):.3f} / {values[math.ceil(0.95 * len(values)) - 1]:.3f}"


def diagnostics_table(diagnostics):
    lines = [
        "# LLM V3 decision diagnostics",
        "",
        "Comparison uses seeds 57, 367, and 1024. Validation uses seeds 2027 and 2028.",
        "Each row pools all four scenarios for one map and seed set.",
        "",
        "A call attempt is a logged model decision or a fallback when both actions were allowed. "
        "Calls that returned a valid action and fallbacks are reported as shares of attempts. "
        "Timing constraints bypass inference and are counted separately.",
        "",
        "Latency uses the median and nearest-rank p95 of the logged wall-clock times. "
        "Per-step latency sums the sequential call times across TLSs for steps with at least "
        "one attempt and excludes time spent advancing SUMO. "
        "RB agreement compares executed actions, including NOOP, at the same TLS and sample time.",
        "",
        "| Seed set | Map | Call attempts | Valid actions | Fallbacks | Timing-only decisions | "
        "Call latency p50 / p95 (s) | Step latency p50 / p95 (s) | Executed actions matching RB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (cohort, map_name), diag in diagnostics.items():
        valid = diag.sources["llm"]
        fallbacks = diag.sources["fallback"]
        attempts = valid + fallbacks
        valid_rate = percent(valid / attempts * 100 if attempts else None)
        fallback_rate = percent(fallbacks / attempts * 100 if attempts else None)
        total = sum(diag.sources.values())
        lines.append(
            f"| {cohort.capitalize()} | {MAP_TITLES[map_name]} | {attempts:,} | {valid:,} ({valid_rate}) | "
            f"{fallbacks:,} ({fallback_rate}) | {diag.sources['timing_constraint']:,} | "
            f"{latency_summary(diag.call_latencies)} | {latency_summary(diag.step_latencies)} | "
            f"{diag.matched_rb_actions:,} / {total:,} |"
        )
    return "\n".join(lines) + "\n"


def collect_results(output_root):
    outputs = {}
    diagnostics = {}
    v3_identities = set()
    v1_identities = set()
    for cohort, seeds in (("comparison", SEEDS), ("validation", VALIDATION_SEEDS)):
        baselines = COMPARISON_BASELINES if cohort == "comparison" else {"rule_based": "rb"}
        log_root = ROOT / "LLM" / "qwen" / f"logs_{cohort}_v3_labels"
        for map_name, title in MAP_TITLES.items():
            output_dir = output_root / map_name
            observation = (
                "decision_context_v1" if map_name == "simple_intersection"
                else "decision_context_multigroup_v1"
            )
            values = {}
            diag = DecisionStats()
            diagnostics[cohort, map_name] = diag

            for seed in seeds:
                summaries = []
                comparisons = {c: [] for c in baselines}
                for scenario in SCENARIOS:
                    path = run_path(log_root, map_name, scenario, seed, "llm")
                    rows = read_records(path)
                    records = summarize_rows(rows, path, map_name, scenario, seed)
                    v3_identity = identity(rows, path, observation, "descriptive")
                    v3_identities.add(v3_identity)
                    for record in records:
                        record["controller"] = V3
                    summaries.extend(records)
                    candidate = {r["metric"]: r["value"] for r in records}
                    values[V3, scenario, seed] = candidate

                    for controller in baselines:
                        base_path, base_rows = read_baseline(controller, map_name, scenario, seed, rows)
                        if controller == "llm_v1":
                            v1_records = summarize_rows(base_rows, base_path, map_name, scenario, seed)
                            v1_identities.add(identity(base_rows, base_path, "original", "original"))
                            baseline = {r["metric"]: r["value"] for r in v1_records}
                        else:
                            baseline = baseline_metrics(base_rows, base_path)
                            if controller == "rule_based":
                                diag.collect(rows, base_rows, path)

                        values[controller, scenario, seed] = baseline
                        if cohort == "comparison":
                            comparisons[controller].extend({
                                "map": map_name,
                                "scenario": scenario,
                                "seed": seed,
                                "metric": metric,
                                "baseline": controller,
                                "candidate": V3,
                                "baseline_value": baseline[metric],
                                "candidate_value": candidate[metric],
                                "reduction_percent": reduction(baseline[metric], candidate[metric]),
                            } for metric in METRICS)

                if cohort == "comparison":
                    seed_dir = output_dir / f"seed{seed}"
                    outputs[seed_dir / f"llm_v3_summary_seed{seed}.jsonl"] = jsonl(summaries)
                    for controller, suffix in baselines.items():
                        outputs[seed_dir / f"v3_vs_{suffix}_seed{seed}.jsonl"] = jsonl(comparisons[controller])

            subtitle = "FT, RB, LLM V1 and LLM V3" if cohort == "comparison" else "V3 validation against RB"
            outputs[output_dir / f"avg_v3_{cohort}.md"] = traffic_table(
                f"{title} — {subtitle}", seeds, values, baselines, v3_identity, observation
            )

    require(len(v3_identities) == 1, "Mixed models or prompt hashes across V3 runs.")
    require(len(v1_identities) == 1, "Mixed models or prompt hashes across V1 runs.")
    require(v1_identities != v3_identities, "V1 and V3 must have distinct identities.")
    outputs[output_root / "decision_diagnostics.md"] = diagnostics_table(diagnostics)
    return outputs


def write_results(outputs, overwrite):
    pending = {
        path: content for path, content in outputs.items()
        if not path.exists() or path.read_text(encoding="utf-8") != content
    }
    conflicts = [str(path) for path in pending if path.exists()]
    if conflicts and not overwrite:
        raise FileExistsError("Generated files differ. Use --overwrite or --output-root:\n" + "\n".join(conflicts))

    for path, content in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and path.exists():
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
                tmp.write(content)
            Path(tmp.name).replace(path)
        else:
            with path.open("x", encoding="utf-8") as file:
                file.write(content)
    print(f"Wrote {len(pending)} files. {len(outputs) - len(pending)} files were already up to date.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="Replace differing generated files.")
    args = parser.parse_args()
    outputs = collect_results(args.output_root)
    write_results(outputs, args.overwrite)


if __name__ == "__main__":
    main()
