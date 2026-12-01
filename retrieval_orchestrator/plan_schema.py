"""The saved action syntax shared by the replay and browser app."""

import re

ACTION = re.compile(r"(pick_and_place|grasp)\s*\(\s*(\d+)\s*,\s*(top|front|back|left|right)\s*\)")


def normalize_plan(payload):
    if not isinstance(payload, dict) or payload.get("status") != "success":
        raise ValueError("Choose a successful final answer")
    rows = payload.get("final_plan")
    if not isinstance(rows, list) or not rows:
        raise ValueError("The final plan is empty or missing")
    actions = []
    for row in rows:
        match = ACTION.fullmatch(row.strip()) if isinstance(row, str) else None
        if not match:
            raise ValueError(f"Invalid action: {row!r}")
        action, object_id, direction = match.groups()
        actions.append({"action": action, "object_id": int(object_id), "direction": direction})
    if any(item["action"] != "pick_and_place" or item["object_id"] == 1 for item in actions[:-1]):
        raise ValueError("Only non-target objects can be moved before the terminal grasp")
    if actions[-1]["action"] != "grasp" or actions[-1]["object_id"] != 1:
        raise ValueError("The plan must end with one grasp of ID 1")
    if len({item["object_id"] for item in actions}) != len(actions):
        raise ValueError("An object appears twice in the final plan")
    return actions
