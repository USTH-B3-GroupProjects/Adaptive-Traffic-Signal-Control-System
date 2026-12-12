import json
import re
import time
from urllib.request import Request, urlopen

from LLM.qwen.ollama_client import OllamaController


class LabeledOllamaController(OllamaController):
    ACTION_LABELS = {
        "KEEP": "EXTEND_CURRENT_GREEN",
        "SWITCH": "ADVANCE_TO_NEXT_GROUP",
    }

    def __init__(self, prompt_path, **kwargs):
        super().__init__(prompt_path, **kwargs)

        # Apply exactly the same transformations as the label replay.
        prompt = self.system_prompt.replace(
            "exactly one word:", "exactly one action label:"
        ).replace(
            "Do not include punctuation or explanation.",
            "Do not include any additional text or explanation.",
        )

        self.system_prompt = re.sub(
            r"\b(KEEP|SWITCH)\b",
            lambda match: self.ACTION_LABELS[match.group(0)],
            prompt,
        )

    def choose_action(self, observation):
        allowed = observation["allowed_actions"]

        if (
            not allowed
            or len(allowed) != len(set(allowed))
            or any(action not in self.ACTION_LABELS for action in allowed)
        ):
            raise ValueError(f"Invalid allowed_actions: {allowed}")

        if len(allowed) == 1:
            return {
                "action": allowed[0],
                "source": "timing_constraint",
                "raw_response": None,
                "model_action_label": None,
                "latency_s": 0.0,
            }

        # Change only the labels sent to the model.
        # Preserve the original observation used by the controller.
        model_observation = {
            **observation,
            "allowed_actions": [
                self.ACTION_LABELS[action] for action in allowed
            ],
        }

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        model_observation,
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
                "num_predict": 16,
                "num_ctx": 4096,
            },
        }

        request = Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started = time.perf_counter()

        with urlopen(request, timeout=self.timeout_s) as response:
            result = json.load(response)

        if result.get("error"):
            raise RuntimeError(result["error"])

        if (
            result.get("done") is not True
            or result.get("done_reason") == "length"
        ):
            raise RuntimeError("Model response did not finish normally")

        raw_response = result["message"]["content"]
        label = raw_response.strip()

        if label not in model_observation["allowed_actions"]:
            raise ValueError(f"Invalid model response: {raw_response!r}")

        reverse_labels = {
            value: key for key, value in self.ACTION_LABELS.items()
        }

        return {
            # The signal controller still receives KEEP or SWITCH.
            "action": reverse_labels[label],
            "source": "llm",
            "raw_response": raw_response,
            "model_action_label": label,
            "model_allowed_actions": model_observation["allowed_actions"],
            "latency_s": round(time.perf_counter() - started, 3),
            "prompt_tokens": result.get("prompt_eval_count"),
            "response_tokens": result.get("eval_count"),
        }
