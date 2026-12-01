"""Normalize the existing agentic result without invoking a VLM."""

import hashlib
import json
import sys
from pathlib import Path

from closed_loop_framework_buffer_actions.models import PlanAction
from plan_schema import normalize_plan
from replay import write_json

if __name__ == "__main__":
    source, output = map(Path, sys.argv[1:])
    data = source.read_bytes()
    plan = json.loads(data)
    write_json(
        output / "plan.json",
        {
            "schema_version": 1,
            "episode_id": plan["episode_id"],
            "final_answer_sha256": hashlib.sha256(data).hexdigest(),
            "input_images": plan.get("input_images", {}),
            "actions": [PlanAction.from_dict(action).to_dict() for action in normalize_plan(plan)],
        },
    )
