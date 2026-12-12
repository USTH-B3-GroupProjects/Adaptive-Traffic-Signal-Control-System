"""Build green-group observations from SUMO/TraCI."""
from collections import deque

def build_group_profiles(connection, tls_id, groups):
    """Map configured green groups to their incoming lanes."""
    api = connection.trafficlight

    if tls_id not in api.getIDList():
        raise ValueError(f"Unknown TLS: {tls_id}")

    program_id = api.getProgram(tls_id)
    programs = [
        program
        for program in api.getAllProgramLogics(tls_id)
        if program.programID == program_id
    ]

    if len(programs) != 1:
        raise ValueError(
            f"{tls_id}: expected one active signal program"
        )

    phases = programs[0].phases
    controlled_links = api.getControlledLinks(tls_id)

    profiles = {}
    assigned_phases = set()

    for group_id, phase_ids in groups.items():
        if not phase_ids:
            raise ValueError(f"{group_id}: empty phase list")

        incoming_lanes = set()

        for phase_id in phase_ids:
            if not 0 <= phase_id < len(phases):
                raise ValueError(
                    f"{tls_id}: invalid phase {phase_id}"
                )

            if phase_id in assigned_phases:
                raise ValueError(
                    f"{tls_id}: phase {phase_id} belongs to multiple groups"
                )
            assigned_phases.add(phase_id)

            phase_state = phases[phase_id].state

            if "y" in phase_state or not any(
                signal in "Gg" for signal in phase_state
            ):
                raise ValueError(
                    f"{tls_id}: phase {phase_id} is not a stable green"
                )

            if len(phase_state) != len(controlled_links):
                raise ValueError(
                    f"{tls_id}: phase state and controlled links differ in length"
                )

            for signal_index, signal in enumerate(phase_state):
                if signal not in "Gg":
                    continue

                for link in controlled_links[signal_index]:
                    if link:
                        incoming_lanes.add(link[0])

        if not incoming_lanes:
            raise ValueError(
                f"{tls_id}/{group_id}: no incoming lanes found"
            )

        profiles[group_id] = {
            "phase_ids": list(phase_ids),
            "incoming_lane_ids": sorted(incoming_lanes),
        }

        # Find which green groups include each incoming lane.
    lane_membership = {}

    for group_id, profile in profiles.items():
        for lane_id in profile["incoming_lane_ids"]:
            lane_membership.setdefault(lane_id, []).append(group_id)

    # Separate exclusive and shared lanes for every group.
    for group_id, profile in profiles.items():
        profile["exclusive_lane_ids"] = [
            lane_id
            for lane_id in profile["incoming_lane_ids"]
            if len(lane_membership[lane_id]) == 1
        ]

        profile["shared_lane_ids"] = [
            lane_id
            for lane_id in profile["incoming_lane_ids"]
            if len(lane_membership[lane_id]) > 1
        ]

    return profiles

def sum_lane_waiting_time(lanes, lane_ids):
    """Preserve unknown waiting-time values instead of treating them as zero."""
    values = [
        lanes[lane_id]["waiting_time"]
        for lane_id in lane_ids
    ]

    if any(value is None for value in values):
        return None

    return float(sum(values))


def collect_group_metrics(state, tls_id, profiles):
    """Aggregate the current lane measurements for one TLS."""
    tls_state = state["tls"][tls_id]
    lanes = tls_state["lanes"]

    groups = []

    for group_id, profile in profiles.items():
        incoming = profile["incoming_lane_ids"]
        exclusive = profile["exclusive_lane_ids"]
        shared = profile["shared_lane_ids"]

        missing = set(incoming) - set(lanes)
        if missing:
            raise ValueError(
                f"{tls_id}/{group_id}: lanes missing from state: "
                f"{sorted(missing)}"
            )

        groups.append({
            "group_id": group_id,
            "queue_count": sum(
                lanes[lane_id]["halting_count"]
                for lane_id in incoming
            ),
            "exclusive_queue_count": sum(
                lanes[lane_id]["halting_count"]
                for lane_id in exclusive
            ),
            "shared_queue_count": sum(
                lanes[lane_id]["halting_count"]
                for lane_id in shared
            ),
            "total_waiting_time_s": sum_lane_waiting_time(
                lanes, incoming
            ),
        })

    # Use the TLS lane dictionary: every incoming lane is counted once.
    # Do not sum the group totals, because groups can share lanes.
    return {
        "simulation_time_s": state["simulation_time"],
        "tls_id": tls_id,
        "phase_id": tls_state["phase_id"],
        "in_transition": tls_state["in_transition"],
        "green_elapsed_s": tls_state["green_elapsed"],
        "tls_total_queue": sum(
            lane["halting_count"]
            for lane in lanes.values()
        ),
        "tls_total_waiting_time_s": sum_lane_waiting_time(
            lanes, lanes.keys()
        ),
        "groups": groups,
    }

class QueueHistory:
    """Track queue changes over 15 simulation seconds for each TLS."""

    def __init__(self):
        self.history_by_tls = {}

    def enrich(self, observation):
        tls_id = observation["tls_id"]
        now = float(observation["simulation_time_s"])
        target_time = now - 15.0

        history = self.history_by_tls.setdefault(tls_id, deque())

        # Call once per TLS at each observation time.
        if history and now <= history[-1][0]:
            raise ValueError(
                f"{tls_id}: observation times must increase. "
                "Create a new QueueHistory for each episode."
            )

        # Keep only samples needed for the 15-second comparison.
        while history and history[0][0] < target_time - 1e-8:
            history.popleft()

        previous_queues = None

        if history and abs(history[0][0] - target_time) <= 1e-8:
            previous_queues = history[0][1]

        current_queues = {}

        for group in observation["groups"]:
            group_id = group["group_id"]
            queue = group["queue_count"]
            current_queues[group_id] = queue

            if (
                previous_queues is None
                or group_id not in previous_queues
            ):
                group["queue_change_15s"] = None
            else:
                group["queue_change_15s"] = (
                    queue - previous_queues[group_id]
                )

        history.append((now, current_queues))

        return observation

def add_group_timing(observation, state, profiles):
    """Add the active group and exact time since each group's green ended."""
    tls_id = observation["tls_id"]
    tls_state = state["tls"][tls_id]
    now = float(state["simulation_time"])

    phase_id = tls_state["phase_id"]
    green_end_times = tls_state["green_end_times"]

    current_group = None

    if not tls_state["in_transition"]:
        current_group = next(
            (
                group_id
                for group_id, profile in profiles.items()
                if phase_id in profile["phase_ids"]
            ),
            None,
        )

        if current_group is None:
            raise ValueError(
                f"{tls_id}: green phase {phase_id} "
                "does not belong to a configured group"
            )

    observation["current_group"] = current_group

    for group in observation["groups"]:
        group_id = group["group_id"]

        if group_id == current_group:
            elapsed = 0.0
        else:
            end_times = [
                green_end_times[phase]
                for phase in profiles[group_id]["phase_ids"]
                if phase in green_end_times
            ]

            elapsed = (
                round(now - max(end_times), 6)
                if end_times
                else None
            )

        group["time_since_last_green_s"] = elapsed

    return observation

def add_control_context(observation, state, profiles, settings):
    tls_id = observation["tls_id"]
    tls_state = state["tls"][tls_id]

    phase_to_group = {
        phase_id: group_id
        for group_id, profile in profiles.items()
        for phase_id in profile["phase_ids"]
    }

    next_phase = tls_state["next_green_phase_id"]

    if next_phase not in phase_to_group:
        raise ValueError(
            f"{tls_id}: next green phase {next_phase} "
            "does not belong to a configured group"
        )

    observation.update({
        "green_order": list(profiles),
        "next_group": phase_to_group[next_phase],
        "decision_interval_s": settings["decision_interval"],
        "min_green_s": tls_state["min_green_s"],
        "max_green_s": tls_state["max_green_s"],
        "transition_to_next_s": tls_state["transition_to_next_s"],
        "allowed_actions": list(tls_state["allowed_actions"]),
    })

    for group in observation["groups"]:
        profile = profiles[group["group_id"]]

        group["incoming_lane_ids"] = list(
            profile["incoming_lane_ids"]
        )
        group["shared_lane_ids"] = list(
            profile["shared_lane_ids"]
        )

    return observation

def add_extended_decision_context(observation, state):
    """Build context for cyclic groups, including overlapping lanes."""
    if observation["in_transition"] or observation["current_group"] is None:
        return observation

    groups = {
        group["group_id"]: group
        for group in observation["groups"]
    }

    current_id = observation["current_group"]
    next_id = observation["next_group"]
    current = groups[current_id]
    next_group = groups[next_id]

    order = observation["green_order"]
    if len(order) != len(set(order)) or set(order) != set(groups):
        raise ValueError("Green order and observed groups do not match.")

    current_index = order.index(current_id)
    upcoming = (
        order[current_index + 1:]
        + order[:current_index]
    )

    if not upcoming or upcoming[0] != next_id:
        raise ValueError("Next group does not match cyclic order.")

    lanes = state["tls"][observation["tls_id"]]["lanes"]

    current_lanes = set(current["incoming_lane_ids"])
    next_lanes = set(next_group["incoming_lane_ids"])
    common_lanes = current_lanes & next_lanes

    missing = (current_lanes | next_lanes) - set(lanes)
    if missing:
        raise ValueError(f"Context lanes missing from state: {sorted(missing)}")

    def queue_for(lane_ids):
        return sum(
            lanes[lane_id]["halting_count"]
            for lane_id in lane_ids
        )

    def summarize_group(group_id):
        group = groups[group_id]
        return {
            "group_id": group_id,
            "queue_count": group["queue_count"],
            "exclusive_queue_count": group["exclusive_queue_count"],
            "shared_queue_count": group["shared_queue_count"],
            "total_waiting_time_s": group["total_waiting_time_s"],
            "queue_change_15s": group["queue_change_15s"],
            "time_since_last_green_s": group["time_since_last_green_s"],
        }

    context = {
        # Preserve the familiar current/next fields.
        "current_group_id": current_id,
        "next_group_id": next_id,
        "current_queue_count": current["queue_count"],
        "next_queue_count": next_group["queue_count"],
        "current_total_waiting_time_s": current["total_waiting_time_s"],
        "next_total_waiting_time_s": next_group["total_waiting_time_s"],
        "keep_extension_s": observation["decision_interval_s"],
        "switch_transition_s": observation["transition_to_next_s"],

        # Exclusive/shared relative to ALL groups in this TLS.
        "current_exclusive_queue_count": current["exclusive_queue_count"],
        "current_shared_queue_count": current["shared_queue_count"],
        "next_exclusive_queue_count": next_group["exclusive_queue_count"],
        "next_shared_queue_count": next_group["shared_queue_count"],

        # Pairwise overlap: each common lane is counted once.
        "current_next_common_lane_ids": sorted(common_lanes),
        "current_next_common_queue_count": queue_for(common_lanes),
        "current_next_common_waiting_time_s": sum_lane_waiting_time(
            lanes, sorted(common_lanes)
        ),

        "current_queue_change_15s": current["queue_change_15s"],
        "next_queue_change_15s": next_group["queue_change_15s"],
        "next_time_since_last_green_s": (
            next_group["time_since_last_green_s"]
        ),

        # Groups reached AFTER the next group, in cyclic order.
        "later_groups_in_cycle": [
            summarize_group(group_id)
            for group_id in upcoming[1:]
        ],

        "shared_demand_note": (
            "Common-lane demand is already included in both current "
            "and next group totals. Do not add it again. Exclusive "
            "means associated with only one group across the entire "
            "TLS. Lane overlap does not guarantee that the same "
            "queued vehicles can move in both groups."
        ),
    }

    return {"decision_context": context, **observation}