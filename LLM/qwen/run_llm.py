"""Run an LLM-controlled episode and save simulation logs."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "TraCI"))

from core.environment import Environment
from LLM.map_config import MAP_CONFIGS
from LLM.observation_builder import (
    build_group_profiles,
    collect_group_metrics,
    QueueHistory,
    add_group_timing,
    add_control_context,
    add_extended_decision_context,
)
from LLM.qwen.ollama_client import OllamaController
from LLM.qwen.ollama_labeled_client import LabeledOllamaController

def choose_with_fallback(controller, observation):
    started = time.perf_counter()

    try:
        return controller.choose_action(observation)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        allowed = observation["allowed_actions"]

        return {
            "action": "KEEP" if "KEEP" in allowed else allowed[0],
            "source": "fallback",
            "raw_response": None,
            "latency_s": round(time.perf_counter() - started, 3),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }

def add_decision_context(observation):
    # During transitions there is no active green group.
    if observation["in_transition"] or observation["current_group"] is None:
        return observation

    groups = {
        group["group_id"]: group
        for group in observation["groups"]
    }

    current = groups[observation["current_group"]]
    next_group = groups[observation["next_group"]]

    context = {
        "current_group_id": current["group_id"],
        "next_group_id": next_group["group_id"],
        "current_queue_count": current["queue_count"],
        "next_queue_count": next_group["queue_count"],
        "current_total_waiting_time_s": current["total_waiting_time_s"],
        "next_total_waiting_time_s": next_group["total_waiting_time_s"],
        "keep_extension_s": observation["decision_interval_s"],
        "switch_transition_s": observation["transition_to_next_s"],
    }

    # Put the summary first; preserve all original observation fields.
    return {"decision_context": context, **observation}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--map",
        dest="map_name",
        choices=list(MAP_CONFIGS),
        required=True,
    )
    parser.add_argument(
        "--scenario",
        default="low",
        choices=["low", "medium", "high", "imbalance"],
    )
    parser.add_argument("--seed", type=int, default=57)
    parser.add_argument("--duration", type=int, default=None)

    parser.add_argument(
        "--prompt",
        default="prompts/traffic_signal/system.txt",
        help="Prompt file, relative to the project root or absolute.",
    )
    parser.add_argument(
        "--log-root",
        default="LLM/qwen/logs",
        help="Log directory, relative to the project root or absolute.",
    )

    parser.add_argument(
        "--decision-context",
        action="store_true",
        help="Add a current/next-group summary to the observation.",
    )

    parser.add_argument(
        "--action-labels",
        choices=["original", "descriptive"],
        default="original",
    )
    args = parser.parse_args()

    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")

    if not args.decision_context:
        observation_variant = "original"
    elif args.map_name == "simple_intersection":
        observation_variant = "decision_context_v1"
    else:
        observation_variant = "decision_context_multigroup_v1"
    config = MAP_CONFIGS[args.map_name]

    prompt_path = Path(args.prompt)
    if not prompt_path.is_absolute():
        prompt_path = ROOT / prompt_path

    client_class = (
        LabeledOllamaController
        if args.action_labels == "descriptive"
        else OllamaController
    )

    client = client_class(prompt_path)

    prompt_hash = hashlib.sha256(
        client.system_prompt.encode("utf-8")
    ).hexdigest()

    log_root = Path(args.log_root)
    if not log_root.is_absolute():
        log_root = ROOT / log_root

    log_dir = log_root / args.map_name / f"seed{args.seed}"

    filename = f"llm_{args.scenario}_seed{args.seed}"

    if args.duration is not None:
        log_dir /= "trials"
        filename += f"_{args.duration}s"

    log_path = log_dir / f"{filename}.jsonl"

    if log_path.exists():
        parser.error(f"Log already exists: {log_path}")

    log_dir.mkdir(parents=True, exist_ok=True)

    counts = {
        "llm": 0,
        "timing_constraint": 0,
        "fallback": 0,
    }

    print("Log:", log_path)

    with log_path.open("x", encoding="utf-8") as log_file, Environment(
        scenarios_path=config["scenarios_path"],
        settings={
            "gui": False,
            "simulation_step": 0.1,
            "decision_interval": 5,
            "min_green": 30,
            "max_green": 75,
            "max_episode_seconds": args.duration,
        },
        tls_ids=config["tls_ids"],
        green_phases_by_tls=config["green_phases_by_tls"],
        stop_on_empty=False,
    ) as env:
        state = env.reset(args.scenario, seed=args.seed)

        profiles_by_tls = {
            tls_id: build_group_profiles(
                env.connection, tls_id, groups
            )
            for tls_id, groups in config["groups_by_tls"].items()
        }

        history = QueueHistory()

        while True:
            actions = {}
            tls_records = {}
            all_lanes = {}

            # All TLS decisions use the same simulation snapshot.
            for tls_id, profiles in profiles_by_tls.items():
                observation = collect_group_metrics(
                    state, tls_id, profiles
                )
                history.enrich(observation)
                add_group_timing(observation, state, profiles)
                add_control_context(
                    observation, state, profiles, env.settings
                )

                if args.decision_context:
                    if args.map_name == "simple_intersection":
                        observation = add_decision_context(observation)
                    else:
                        observation = add_extended_decision_context(
                            observation, state
                        )
                decision = choose_with_fallback(client, observation)

                actions[tls_id] = decision["action"]
                counts[decision["source"]] += 1

                tls_records[tls_id] = {
                    "observation": observation,
                    "decision": decision,
                }

                # Count each lane once across all controlled TLS.
                all_lanes.update(state["tls"][tls_id]["lanes"])

            waiting = [
                lane["waiting_time"]
                for lane in all_lanes.values()
            ]

            # Record traffic measurements BEFORE applying actions.
            record = {
                "map": args.map_name,
                "scenario": args.scenario,
                "seed": args.seed,
                "controller": "llm",
                "model": client.model,
                "action_label_variant": args.action_labels,
                "prompt_sha256": prompt_hash,
                "observation_variant": observation_variant,
                "simulation_time": state["simulation_time"],
                "decision_interval": env.settings["decision_interval"],
                "total_queue": sum(
                    lane["halting_count"]
                    for lane in all_lanes.values()
                ),
                "total_waiting_time": (
                    None
                    if any(value is None for value in waiting)
                    else sum(waiting)
                ),
                "tls": tls_records,
            }

            # Apply the collected decisions to SUMO.
            next_state, terminated, truncated, info = env.step(actions)

            record["next_time"] = next_state["simulation_time"]
            record["execution"] = info

            log_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )
            log_file.flush()

            for tls_id, entry in tls_records.items():
                decision = entry["decision"]

                print(
                    f"t={state['simulation_time']:6.1f} | "
                    f"TLS={tls_id} | "
                    f"requested={decision['action']} | "
                    f"executed={info['executed_action'][tls_id]} | "
                    f"source={decision['source']} | "
                    f"latency={decision['latency_s']:.3f}s"
                )

                if decision.get("error"):
                    print("  Error:", decision["error"])

            state = next_state

            if terminated or truncated:
                break

    print("\nDecision counts:", counts)
    print("Saved:", log_path)


if __name__ == "__main__":
    main()
