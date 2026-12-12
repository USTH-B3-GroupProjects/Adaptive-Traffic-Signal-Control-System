import json
from pathlib import Path
from urllib.request import Request, urlopen

DIAGNOSTICS = Path(__file__).resolve().parent / "diagnostics"

INPUT = DIAGNOSTICS / "replay_v1_v2_seed2026.jsonl"
OUTPUT = DIAGNOSTICS / "diagnosis_v2_seed2026.jsonl"

# Two suspicious cases and one contrasting case:
TARGET_TIMES = {2110.0, 3070.0, 1990.0}

DIAGNOSTIC_OUTPUT = """
DIAGNOSTIC OUTPUT
Instead of the normal one-word response, return one JSON object.
Copy the requested values directly from the observation.
Do not invent missing measurements.

Use these keys:
{
  "current_group": "...",
  "next_group": "...",
  "current_queue": 0,
  "next_queue": 0,
  "current_total_waiting_time_s": 0,
  "next_total_waiting_time_s": 0,
  "green_elapsed_s": 0,
  "max_green_s": 0,
  "keep_extension_s": 0,
  "transition_to_next_s": 0,
  "switch_required_now": false,
  "action": "KEEP or SWITCH",
  "brief_justification": "One short sentence citing supplied data."
}

keep_extension_s is decision_interval_s for these observations.
switch_required_now is true only if allowed_actions contains
SWITCH as its only permitted action.
Return JSON only, without Markdown fences.
"""


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists: {OUTPUT}")

    with INPUT.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    selected = [
        r for r in records
        if r["observation"]["simulation_time_s"] in TARGET_TIMES
    ]

    if len(selected) != 3:
        raise ValueError("Expected exactly three diagnostic observations.")

    with OUTPUT.open("x", encoding="utf-8") as f:
        for record in selected:
            observation = record["observation"]
            original_prompt = record["system_prompts"]["v2"]

            # Replace the one-word output instruction for diagnosis only.
            if "\nOUTPUT\n" not in original_prompt:
                raise ValueError("Cannot locate the OUTPUT section.")

            diagnostic_prompt = (
                original_prompt.rsplit("\nOUTPUT\n", 1)[0]
                + "\n"
                + DIAGNOSTIC_OUTPUT
            )

            payload = {
                "model": record["models"]["v2"],
                "messages": [
                    {"role": "system", "content": diagnostic_prompt},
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
                "options": {
                    "temperature": 0,
                    "seed": 57,
                    "num_predict": 512,
                    "num_ctx": 4096,
                },
            }

            request = Request(
                "http://localhost:11434/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with urlopen(request, timeout=120) as response:
                result = json.load(response)

            # Preserve the full response even if JSON output is invalid.
            output_record = {
                "observation": observation,
                "original_v2_action": record["responses"]["v2"]["action"],
                "diagnostic_system_prompt": diagnostic_prompt,
                "response": result,
            }
            f.write(json.dumps(
                output_record, ensure_ascii=False, allow_nan=False
            ) + "\n")
            f.flush()

            print(f"\nt={observation['simulation_time_s']:.0f}s")
            print(result.get("message", {}).get("content", result))

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
