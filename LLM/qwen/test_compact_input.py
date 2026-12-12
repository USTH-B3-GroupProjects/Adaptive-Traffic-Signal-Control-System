import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from LLM.qwen.ollama_client import OllamaController

ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def compact_observation(observation):
    obs = copy.deepcopy(observation)
    groups = obs["groups"]

    # This experiment is restricted to Simple, with no shared lanes.
    if len(groups) != 2 or any(g["shared_lane_ids"] for g in groups):
        raise ValueError("Expected two groups without shared lanes.")

    by_id = {group["group_id"]: group for group in groups}

    def group_state(group_id):
        return {
            key: value
            for key, value in by_id[group_id].items()
            if key not in ("incoming_lane_ids", "shared_lane_ids")
        }

    # Put the actual current/next group data first.
    result = {
        "current_group_state": group_state(obs["current_group"]),
        "next_group_state": group_state(obs["next_group"]),
        "other_group_states": [],
    }

    # Preserve signal timing, allowed actions, totals, and group IDs.
    # Remove the original groups list and the duplicate context.
    for key, value in obs.items():
        if key not in ("groups", "decision_context"):
            result[key] = value

    return result


def rb_reference(observation):
    # Called only when both actions are allowed.
    # Simple RB switches when the other queue is strictly larger.
    groups = {
        group["group_id"]: group
        for group in observation["groups"]
    }
    current = groups[observation["current_group"]]["queue_count"]
    next_queue = groups[observation["next_group"]]["queue_count"]

    return "SWITCH" if next_queue > current else "KEEP"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument(
        "--output",
        default="LLM/qwen/diagnostics/replay_v3_compact_seed2026.jsonl",
    )
    args = parser.parse_args()

    output = resolve_path(args.output)
    if output.exists():
        parser.error(f"Output already exists: {output}")

    client = OllamaController(
        ROOT / "prompts/traffic_signal/system_v3.txt"
    )
    prompt_hash = hashlib.sha256(
        client.system_prompt.encode("utf-8")
    ).hexdigest()

    cases = []
    seen = set()

    with resolve_path(args.log).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            if record["map"] != "simple_intersection":
                raise ValueError("This test supports Simple only.")
            if record["model"] != client.model:
                raise ValueError("Model differs from the source run.")
            if record["prompt_sha256"] != prompt_hash:
                raise ValueError("V3 prompt differs from the source run.")

            for tls_id, entry in record["tls"].items():
                obs = entry["observation"]

                if set(obs["allowed_actions"]) != {"KEEP", "SWITCH"}:
                    continue
                if obs["in_transition"] or obs["current_group"] is None:
                    raise ValueError("Unexpected control state.")
                if "decision_context" not in obs:
                    raise ValueError("Expected V3 + context observations.")

                key = (tls_id, obs["simulation_time_s"])
                if key in seen:
                    raise ValueError(f"Duplicate observation: {key}")
                seen.add(key)

                cases.append({
                    "observation": obs,
                    "compact_observation": compact_observation(obs),
                    "recorded_action": entry["decision"]["action"],
                    "rb_reference_action": rb_reference(obs),
                })

    if not cases:
        raise ValueError("No eligible observations.")

    counts = {
        "original": Counter(),
        "compact": Counter(),
    }
    matrix = {
        "original": Counter(),
        "compact": Counter(),
    }
    changed = 0
    repeat_mismatches = 0

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8") as f:
        for index, case in enumerate(cases, start=1):
            observations = {
                "original": case["observation"],
                "compact": case["compact_observation"],
            }

            # Alternate call order to avoid always testing one first.
            order = (
                ("original", "compact")
                if index % 2
                else ("compact", "original")
            )

            responses = {}
            for variant in order:
                # No fallback in diagnostics: errors stop visibly.
                responses[variant] = client.choose_action(
                    observations[variant]
                )
                action = responses[variant]["action"]
                counts[variant][action] += 1
                matrix[variant][
                    (action, case["rb_reference_action"])
                ] += 1

            old_action = responses["original"]["action"]
            new_action = responses["compact"]["action"]

            changed += old_action != new_action
            repeat_mismatches += old_action != case["recorded_action"]

            result = {
                **case,
                "responses": responses,
                "call_order": list(order),
                "model": client.model,
                "system_prompt": client.system_prompt,
                "prompt_sha256": prompt_hash,
            }

            f.write(json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n")
            f.flush()

            compact = case["compact_observation"]
            current = compact["current_group_state"]
            next_group = compact["next_group_state"]

            print(
                f"{index}/{len(cases)} "
                f"| t={case['observation']['simulation_time_s']:.0f}s "
                f"| queue={current['queue_count']}"
                f" -> {next_group['queue_count']} "
                f"| original={old_action} "
                f"| compact={new_action} "
                f"| RB reference={case['rb_reference_action']}"
            )

    print("\nAction counts:")
    for variant, counter in counts.items():
        print(variant, dict(counter))

    print("\nComparison with RB on the SAME observations:")
    for variant, counter in matrix.items():
        print(variant)
        for (llm_action, rb_action), count in sorted(counter.items()):
            print(f"  LLM={llm_action}, RB={rb_action}: {count}")

    print(f"\nChanged actions: {changed}/{len(cases)}")
    print(
        "Original-input actions differing from the source run: "
        f"{repeat_mismatches}/{len(cases)}"
    )
    print("Saved:", output)


if __name__ == "__main__":
    main()
