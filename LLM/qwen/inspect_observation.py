"""Inspect live group metrics without calling the LLM."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "TraCI"))

from core.environment import Environment
from LLM.map_config import MAP_CONFIGS
from LLM.observation_builder import (
    build_group_profiles,
    collect_group_metrics,
)
from LLM.observation_builder import (
    build_group_profiles,
    collect_group_metrics,
    QueueHistory,
)
from LLM.observation_builder import (
    build_group_profiles,
    collect_group_metrics,
    QueueHistory,
    add_group_timing,
)
from LLM.observation_builder import (
    build_group_profiles,
    collect_group_metrics,
    QueueHistory,
    add_group_timing,
    add_control_context,
)
from LLM.qwen.ollama_client import OllamaController

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--map",
        dest="map_name",
        choices=list(MAP_CONFIGS),
        required=True,
    )
    args = parser.parse_args()
    config = MAP_CONFIGS[args.map_name]

    with Environment(
        scenarios_path=config["scenarios_path"],
        settings={
            "gui": False,
            "simulation_step": 0.1,
            "decision_interval": 5,
            "min_green": 30,
            "max_green": 75,
            "max_episode_seconds": 120,
        },
        tls_ids=config["tls_ids"],
        green_phases_by_tls=config["green_phases_by_tls"],
        stop_on_empty=False,
    ) as env:
        state = env.reset("low", seed=57)

        profiles_by_tls = {
            tls_id: build_group_profiles(
                env.connection, tls_id, groups
            )
            for tls_id, groups in config["groups_by_tls"].items()
        }

        llm = OllamaController(
            prompt_path=(
                ROOT / "prompts" / "traffic_signal" / "system.txt"
            )
        )
        llm_test_done = False

        queue_history = QueueHistory()
        next_print_time = state["simulation_time"]
        done = False

        while True:
            # Collect measurements at every decision point.
            observations = []

            for tls_id, profiles in profiles_by_tls.items():
                observation = collect_group_metrics(
                    state, tls_id, profiles
                )

                observation = queue_history.enrich(observation)

                observation = add_group_timing(
                    observation, state, profiles
                )

                observation = add_control_context(
                    observation,
                    state,
                    profiles,
                    env.settings,
                )
                observations.append(observation)

            if not llm_test_done:
                for observation in observations:
                    if len(observation["allowed_actions"]) != 2:
                        continue

                    print("\n===== FIRST LLM CALL =====")
                    print("Time:", observation["simulation_time_s"])
                    print("TLS:", observation["tls_id"])
                    print("Current group:", observation["current_group"])
                    print("Next group:", observation["next_group"])
                    print("Allowed:", observation["allowed_actions"])

                    result = llm.choose_action(observation)

                    print(json.dumps(
                        result,
                        indent=2,
                        ensure_ascii=False,
                    ))

                    llm_test_done = True
                    break

            now = state["simulation_time"]

            if now >= next_print_time - 1e-8 or done:
                print(f"\n===== {args.map_name}: t={now:.1f}s =====")
                print(json.dumps(
                    observations,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                ))
                next_print_time = now + 30

            if done:
                break

            # Temporary actions to exercise phase changes.
            actions = {
                tls_id: (
                    "SWITCH"
                    if (
                        not tls["in_transition"]
                        and tls["green_elapsed"] >= 35
                    )
                    else "KEEP"
                )
                for tls_id, tls in state["tls"].items()
            }

            state, terminated, truncated, _ = env.step(actions)
            done = terminated or truncated


if __name__ == "__main__":
    main()
