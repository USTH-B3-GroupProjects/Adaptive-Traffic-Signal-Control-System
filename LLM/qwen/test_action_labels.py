import argparse
import copy
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]

LABELS = {
    "KEEP": "EXTEND_CURRENT_GREEN",
    "SWITCH": "ADVANCE_TO_NEXT_GROUP",
}
REVERSE_LABELS = {value: key for key, value in LABELS.items()}

# Use the same settings for both variants.
OPTIONS = {
    "temperature": 0,
    "seed": 57,
    "num_predict": 16,
    "num_ctx": 4096,
}


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def rename_prompt_actions(prompt):
    # Replace standalone action names, not parts of field names.
    renamed = re.sub(
        r"\b(KEEP|SWITCH)\b",
        lambda match: LABELS[match.group(0)],
        prompt,
    )

    # The new action labels contain underscores.
    # Apply the same output-wording clarification to both variants.
    return renamed


def normalize_output_instruction(prompt):
    return prompt.replace(
        "exactly one word:", "exactly one action label:"
    ).replace(
        "Do not include punctuation or explanation.",
        "Do not include any additional text or explanation.",
    )


def call_model(model, prompt, observation, renamed=False):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps(
                    observation,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
            },
        ],
        "stream": False,
        "keep_alive": "5m",
        "options": OPTIONS,
    }

    request = Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    with urlopen(request, timeout=120) as response:
        result = json.load(response)

    raw = result.get("message", {}).get("content", "")
    label = raw.strip()

    # Keep invalid/truncated responses visible; do not invent an action.
    error = None
    action = None

    if result.get("error"):
        error = str(result["error"])
    elif (
        result.get("done") is not True
        or result.get("done_reason") == "length"
    ):
        error = "Response did not finish normally"
    elif label not in observation["allowed_actions"]:
        error = f"Invalid action label: {label!r}"
    else:
        action = REVERSE_LABELS[label] if renamed else label

    return {
        "action": action,
        "raw_response": raw,
        "valid": error is None,
        "error": error,
        "latency_s": round(time.perf_counter() - started, 3),
        "prompt_tokens": result.get("prompt_eval_count"),
        "response_tokens": result.get("eval_count"),
        "done_reason": result.get("done_reason"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="LLM/qwen/diagnostics/replay_v3_compact_seed2026.jsonl",
    )
    parser.add_argument(
        "--output",
        default="LLM/qwen/diagnostics/replay_v3_action_labels_seed2026.jsonl",
    )
    args = parser.parse_args()

    output_path = resolve_path(args.output)
    if output_path.exists():
        parser.error(f"Output already exists: {output_path}")

    with resolve_path(args.input).open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    if not records:
        raise ValueError("Input file is empty.")

    # The compact replay file also contains the ORIGINAL
    # V3 + context observation. We use that original field.
    model = records[0]["model"]
    source_prompt = records[0]["system_prompt"]

    original_prompt = normalize_output_instruction(source_prompt)
    renamed_prompt = rename_prompt_actions(original_prompt)

    prompts = {
        "original_labels": original_prompt,
        "renamed_labels": renamed_prompt,
    }

    seen = set()
    for record in records:
        if (
            record["model"] != model
            or record["system_prompt"] != source_prompt
        ):
            raise ValueError("Mixed models or prompts in input.")

        obs = record["observation"]
        if (
            "decision_context" not in obs
            or obs["in_transition"]
            or set(obs["allowed_actions"]) != {"KEEP", "SWITCH"}
        ):
            raise ValueError("Expected V3 + context decision observations.")

        key = (obs["tls_id"], obs["simulation_time_s"])
        if key in seen:
            raise ValueError(f"Duplicate observation: {key}")
        seen.add(key)

    counts = {variant: Counter() for variant in prompts}
    matrix = {variant: Counter() for variant in prompts}
    changed = 0
    valid_pairs = 0
    repeat_mismatches = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("x", encoding="utf-8") as f:
        for index, record in enumerate(records, start=1):
            original = copy.deepcopy(record["observation"])
            renamed = copy.deepcopy(original)
            renamed["allowed_actions"] = [
                LABELS[action]
                for action in original["allowed_actions"]
            ]

            observations = {
                "original_labels": original,
                "renamed_labels": renamed,
            }

            order = (
                ("original_labels", "renamed_labels")
                if index % 2
                else ("renamed_labels", "original_labels")
            )

            responses = {}
            for variant in order:
                responses[variant] = call_model(
                    model,
                    prompts[variant],
                    observations[variant],
                    renamed=(variant == "renamed_labels"),
                )

                action = responses[variant]["action"]
                counts[variant][action or "INVALID"] += 1
                matrix[variant][
                    (action or "INVALID", record["rb_reference_action"])
                ] += 1

            old = responses["original_labels"]["action"]
            new = responses["renamed_labels"]["action"]
            previous = record["responses"]["original"]["action"]

            if old is not None:
                repeat_mismatches += old != previous

            if old is not None and new is not None:
                valid_pairs += 1
                changed += old != new

            output_record = {
                "observation": original,
                "renamed_observation": renamed,
                "rb_reference_action": record["rb_reference_action"],
                "previous_original_action": previous,
                "responses": responses,
                "call_order": list(order),
                "model": model,
                "options": OPTIONS,
                "system_prompts": prompts,
                "prompt_hashes": {
                    name: hashlib.sha256(
                        prompt.encode("utf-8")
                    ).hexdigest()
                    for name, prompt in prompts.items()
                },
            }

            f.write(json.dumps(
                output_record,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n")
            f.flush()

            context = original["decision_context"]
            print(
                f"{index}/{len(records)} "
                f"| t={original['simulation_time_s']:.0f}s "
                f"| queue={context['current_queue_count']}"
                f" -> {context['next_queue_count']} "
                f"| original={old or 'INVALID'} "
                f"| renamed={new or 'INVALID'}"
            )

    print("\nAction counts (mapped back to KEEP/SWITCH):")
    for variant, counter in counts.items():
        print(variant, dict(counter))

    print("\nComparison with RB on the same observations:")
    for variant, counter in matrix.items():
        print(variant)
        for (action, rb_action), count in sorted(counter.items()):
            print(f"  LLM={action}, RB={rb_action}: {count}")

    print(f"\nChanged actions: {changed}/{valid_pairs} valid pairs")
    print("Original-label changes versus previous replay:", repeat_mismatches)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
