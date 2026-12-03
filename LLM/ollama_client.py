"""Call a local Ollama model with one traffic observation."""

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


class OllamaController:
    def __init__(
        self,
        prompt_path,
        model="qwen3:4b-instruct-2507-q4_K_M",
        timeout_s=120,
    ):
        self.system_prompt = Path(prompt_path).read_text(
            encoding="utf-8"
        ).strip()

        if not self.system_prompt:
            raise ValueError("System prompt is empty")

        self.model = model
        self.timeout_s = timeout_s
        self.url = "http://localhost:11434/api/chat"

    def choose_action(self, observation):
        allowed = observation["allowed_actions"]

        if (
            not allowed
            or len(allowed) != len(set(allowed))
            or any(action not in ("KEEP", "SWITCH") for action in allowed)
        ):
            raise ValueError(f"Invalid allowed_actions: {allowed}")

        # No model inference is needed when only one action is permitted.
        if len(allowed) == 1:
            return {
                "action": allowed[0],
                "source": "timing_constraint",
                "raw_response": None,
                "latency_s": 0.0,
            }

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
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

        latency_s = time.perf_counter() - started

        if result.get("error"):
            raise RuntimeError(result["error"])

        if (
            result.get("done") is not True
            or result.get("done_reason") == "length"
        ):
            raise RuntimeError("Model response did not finish normally")

        raw_response = result["message"]["content"]
        action = raw_response.strip()

        if action not in allowed:
            raise ValueError(
                f"Invalid model response: {raw_response!r}; "
                f"allowed actions: {allowed}"
            )

        return {
            "action": action,
            "source": "llm",
            "raw_response": raw_response,
            "latency_s": round(latency_s, 3),
            "prompt_tokens": result.get("prompt_eval_count"),
            "response_tokens": result.get("eval_count"),
        }