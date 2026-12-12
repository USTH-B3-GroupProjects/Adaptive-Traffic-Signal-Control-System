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


def add_decision_context(observation):
    obs = copy.deepcopy(observation)
    groups = {group["group_id"]: group for group in obs["groups"]}

    current = groups[obs["current_group"]]
    next_group = groups[obs["next_group"]]

    context = {
        "current_group_id": current["group_id"],
        "next_group_id": next_group["group_id"],
        "current_queue_count": current["queue_count"],
        "next_queue_count": next_group["queue_count"],
        "current_total_waiting_time_s": current["total_waiting_time_s"],
        "next_total_waiting_time_s": next_group["total_waiting_time_s"],
        "keep_extension_s": obs["decision_interval_s"],
        "switch_transition_s": obs["transition_to_next_s"],
    }

    # Python preserves insertion order, placing this summary first.
    # All original fields remain available below it.
    return {"decision_context": context, **obs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="LLM/qwen/diagnostics/replay_v1_v3_seed2026.jsonl",
    )
    parser.add_argument(
        "--output",
        default="LLM/qwen/diagnostics/replay_v3_context_seed2026.jsonl",
    )
    args = parser.parse_args()

    input_path = resolve_path(args.input)
    output_path = resolve_path(args.output)

    if output_path.exists():
        parser.error(f"Output already exists: {output_path}")

    with input_path.open(encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    if not cases:
        raise ValueError("Input contains no observations.")

    client = OllamaController(
        ROOT / "prompts/traffic_signal/system_v3.txt"
    )
    prompt_hash = hashlib.sha256(
        client.system_prompt.encode("utf-8")
    ).hexdigest()

    # Confirm that V3 and the model have not changed since the
    # previous replay. This experiment changes only the input.
    seen = set()
    for case in cases:
        if case["system_prompts"]["v3"].strip() != client.system_prompt:
            raise ValueError("V3 prompt differs from the previous replay.")

        if case["models"]["v3"] != client.model:
            raise ValueError("Model differs from the previous replay.")

        obs = case["observation"]
        key = (obs["tls_id"], obs["simulation_time_s"])

        if key in seen:
            raise ValueError(f"Duplicate observation: {key}")
        seen.add(key)

        if (
            obs["in_transition"]
            or set(obs["allowed_actions"]) != {"KEEP", "SWITCH"}
            or obs["current_group"] is None
        ):
            raise ValueError(f"Unexpected control state: {key}")

    counts = {
        "original": Counter(),
        "with_context": Counter(),
    }
    changed = 0
    repeat_mismatches = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("x", encoding="utf-8") as f:
        for index, case in enumerate(cases, start=1):
            original = copy.deepcopy(case["observation"])
            enriched = add_decision_context(original)

            observations = {
                "original": original,
                "with_context": enriched,
            }

            # Alternate call order across cases.
            order = (
                ("original", "with_context")
                if index % 2
                else ("with_context", "original")
            )

            responses = {}
            for variant in order:
                # No fallback: API errors stop the diagnostic run.
                responses[variant] = client.choose_action(
                    observations[variant]
                )
                counts[variant][responses[variant]["action"]] += 1

            original_action = responses["original"]["action"]
            context_action = responses["with_context"]["action"]
            previous_action = case["responses"]["v3"]["action"]

            changed += original_action != context_action
            repeat_mismatches += original_action != previous_action

            result = {
                "bucket": case["bucket"],
                "observation": original,
                "observation_with_context": enriched,
                "previous_v3_action": previous_action,
                "responses": responses,
                "call_order": list(order),
                "model": client.model,
                "system_prompt": client.system_prompt,
                "prompt_sha256": prompt_hash,
            }

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )
            f.flush()

            context = enriched["decision_context"]
            print(
                f"{index}/{len(cases)} "
                f"| t={original['simulation_time_s']:.0f}s "
                f"| queue={context['current_queue_count']}"
                f" -> {context['next_queue_count']} "
                f"| original={original_action} "
                f"| context={context_action}"
            )

    print("\nAction counts:")
    for variant, counter in counts.items():
        print(variant, dict(counter))

    print(f"Actions changed by context: {changed}/{len(cases)}")
    print(
        "Original-input actions differing from previous replay: "
        f"{repeat_mismatches}/{len(cases)}"
    )
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
