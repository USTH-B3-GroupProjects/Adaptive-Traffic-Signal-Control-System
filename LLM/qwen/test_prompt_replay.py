import argparse
import json
from collections import Counter
from pathlib import Path

from LLM.qwen.ollama_client import OllamaController

ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def evenly_spaced(items, limit=8):
    if len(items) <= limit:
        return items
    indices = [
        round(i * (len(items) - 1) / (limit - 1))
        for i in range(limit)
    ]
    return [items[i] for i in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = resolve_path(args.output)
    if output.exists():
        parser.error(f"Output already exists: {output}")

    buckets = {
        "current_larger": [],
        "next_larger": [],
        "equal": [],
    }

    with resolve_path(args.log).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            for tls_id, entry in record["tls"].items():
                obs = entry["observation"]

                if (
                    obs["in_transition"]
                    or set(obs["allowed_actions"]) != {"KEEP", "SWITCH"}
                ):
                    continue

                groups = {
                    group["group_id"]: group
                    for group in obs["groups"]
                }
                current = groups[obs["current_group"]]["queue_count"]
                next_queue = groups[obs["next_group"]]["queue_count"]

                bucket = (
                    "current_larger" if current > next_queue
                    else "next_larger" if current < next_queue
                    else "equal"
                )

                buckets[bucket].append({
                    "bucket": bucket,
                    "tls_id": tls_id,
                    "observation": obs,
                    "original_action": entry["decision"]["action"],
                    "original_prompt_sha256": record["prompt_sha256"],
                })

    selected = [
        case
        for cases in buckets.values()
        for case in evenly_spaced(cases)
    ]

    if not selected:
        raise ValueError("No observations with both actions allowed.")

    clients = {
        "v1": OllamaController(
            ROOT / "prompts/traffic_signal/system_v1.txt"
        ),
        "v2": OllamaController(
            ROOT / "prompts/traffic_signal/system_v2.txt"
        ),
    }

    counts = {version: Counter() for version in clients}
    changed = 0

    print("Available:", {k: len(v) for k, v in buckets.items()})
    print("Selected:", dict(Counter(c["bucket"] for c in selected)))

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", encoding="utf-8") as f:
        for index, case in enumerate(selected, start=1):
            obs = case["observation"]
            responses = {}

            for version, client in clients.items():
                # Fail visibly if an API call fails; no fallback
                # should be mistaken for the model's decision.
                responses[version] = client.choose_action(obs)
                counts[version][responses[version]["action"]] += 1

            action_v1 = responses["v1"]["action"]
            action_v2 = responses["v2"]["action"]
            changed += action_v1 != action_v2

            result = {
                **case,
                "responses": responses,
                "system_prompts": {
                    version: client.system_prompt
                    for version, client in clients.items()
                },
                "models": {
                    version: client.model
                    for version, client in clients.items()
                },
            }

            f.write(json.dumps(
                result, ensure_ascii=False, allow_nan=False
            ) + "\n")
            f.flush()

            print(
                f"{index}/{len(selected)} "
                f"| t={obs['simulation_time_s']:.1f} "
                f"| {case['bucket']} "
                f"| V1={action_v1} | V2={action_v2}"
            )

    print("\nAction counts:")
    for version, counter in counts.items():
        print(version, dict(counter))

    print(f"Different actions: {changed}/{len(selected)}")
    print("Saved:", output)


if __name__ == "__main__":
    main()
