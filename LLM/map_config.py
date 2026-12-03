"""Map configurations for the shared LLM observation builder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OCD_TLS = (
    "joinedS_5707161152_6677677155_"
    "6677677160_6677677161_#2more"
)

THANG_LONG_TLS = (
    "1314185677",
    "1314191420",
    "4539674875",
    "4539674879",
)

MAP_CONFIGS = {
    "simple_intersection": {
        "scenarios_path": (
            ROOT / "TraCI/configs/scenarios_simple_intersection.yaml"
        ),
        "tls_ids": ["J"],
        "green_phases_by_tls": None,
        "groups_by_tls": {
            "J": {
                "G0": [0, 1],
                "G1": [4, 5],
            },
        },
    },

    "o_cho_dua": {
        "scenarios_path": (
            ROOT / "TraCI/configs/scenarios_o_cho_dua.yaml"
        ),
        "tls_ids": [OCD_TLS],
        "green_phases_by_tls": {
            OCD_TLS: [0, 2, 5, 7],
        },
        "groups_by_tls": {
            OCD_TLS: {
                "G0": [0],
                "G1": [2],
                "G2": [5],
                "G3": [7],
            },
        },
    },

    "bigc_thang_long": {
        "scenarios_path": (
            ROOT / "TraCI/configs/scenarios_bigc_thang_long.yaml"
        ),
        "tls_ids": list(THANG_LONG_TLS),
        "green_phases_by_tls": {
            tls_id: [0, 3]
            for tls_id in THANG_LONG_TLS
        },
        "groups_by_tls": {
            tls_id: {
                "G0": [0],
                "G1": [3],
            }
            for tls_id in THANG_LONG_TLS
        },
    },
}