from __future__ import annotations

from dataclasses import dataclass

import mujoco

from utils.mujoco_utils import (
    ActuatorInfo,
    actuator_ctrl_range,
    actuator_joint_id,
    joint_range,
    name_or_empty,
    names_for_type,
)


EE_KEYWORDS = ("hand", "wrist", "gripper", "palm", "tool", "end", "finger", "hx5")
GRIPPER_PRIMARY_KEYWORDS = ("gripper", "finger", "hand", "thumb", "index", "middle", "ring", "pinky")
GRIPPER_KEYWORDS = (*GRIPPER_PRIMARY_KEYWORDS, "left", "right")
OBJECT_KEYWORDS = ("cup", "cube", "block", "object", "target", "box", "cylinder")


@dataclass
class Candidate:
    name: str
    id: int
    score: int
    reason: str


def _tokens(name: str) -> list[str]:
    return [token for token in name.lower().replace("-", "_").replace(" ", "_").split("_") if token]


def keyword_score(name: str, keywords: tuple[str, ...]) -> tuple[int, list[str]]:
    lower = name.lower().replace("-", "_").replace(" ", "_")
    tokens = _tokens(name)
    hits = []
    for kw in keywords:
        if kw == "ee":
            if kw in tokens:
                hits.append(kw)
        elif kw in lower:
            hits.append(kw)
    return len(hits), hits


def end_effector_candidates(model: mujoco.MjModel) -> list[Candidate]:
    candidates: list[Candidate] = []
    for body_id, name in enumerate(names_for_type(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody)):
        lower = name.lower()
        score, hits = keyword_score(name, EE_KEYWORDS)
        if "wheel" in lower:
            score -= 4
            hits.append("wheel penalty")
        if lower.startswith("hx5_") and lower.endswith("_base"):
            score += 8
            hits.append("ROBOTIS hand base")
        if "finger" in lower:
            score += 1
            if lower.endswith(("link20", "link19", "link18", "link17", "link16")):
                score += 2
                hits.append("distal finger link")
        if score > 0:
            candidates.append(Candidate(name, body_id, score, ", ".join(hits)))
    return sorted(candidates, key=lambda c: (-c.score, c.name))


def gripper_actuator_candidates(model: mujoco.MjModel) -> list[Candidate]:
    candidates: list[Candidate] = []
    for act_id, name in enumerate(names_for_type(model, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu)):
        joint_id = actuator_joint_id(model, act_id)
        joined = name
        if joint_id is not None:
            joined += " " + name_or_empty(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        primary_score, _ = keyword_score(joined, GRIPPER_PRIMARY_KEYWORDS)
        if primary_score == 0:
            continue
        score, hits = keyword_score(joined, GRIPPER_KEYWORDS)
        if score:
            candidates.append(Candidate(name, act_id, score, ", ".join(hits)))
    return sorted(candidates, key=lambda c: (-c.score, c.name))


def object_body_candidates(model: mujoco.MjModel) -> list[Candidate]:
    candidates: list[Candidate] = []
    for body_id, name in enumerate(names_for_type(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody)):
        score, hits = keyword_score(name, OBJECT_KEYWORDS)
        if score:
            candidates.append(Candidate(name, body_id, score, ", ".join(hits)))
    return sorted(candidates, key=lambda c: (-c.score, c.name))


def controllable_joint_candidates(model: mujoco.MjModel) -> list[Candidate]:
    actuated = set()
    for act_id in range(model.nu):
        joint_id = actuator_joint_id(model, act_id)
        if joint_id is not None:
            jtype = int(model.jnt_type[joint_id])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                actuated.add(joint_id)
    return [
        Candidate(name_or_empty(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id), joint_id, 1, "actuated hinge/slide joint")
        for joint_id in sorted(actuated)
    ]


def actuator_infos(model: mujoco.MjModel) -> list[ActuatorInfo]:
    infos: list[ActuatorInfo] = []
    for act_id in range(model.nu):
        name = name_or_empty(model, mujoco.mjtObj.mjOBJ_ACTUATOR, act_id)
        joint_id = actuator_joint_id(model, act_id)
        joint_name = name_or_empty(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) if joint_id is not None else None
        reason = "actuator ctrlrange"
        lo, hi = actuator_ctrl_range(model, act_id, default=(float("nan"), float("nan")))
        if not (lo == lo and hi == hi):
            reason = "safe default"
            lo, hi = -1.0, 1.0
            if joint_id is not None:
                jr = joint_range(model, joint_id)
                if jr is not None:
                    lo, hi = jr
                    reason = "related joint range"
        infos.append(ActuatorInfo(act_id, name, joint_id, joint_name, float(lo), float(hi), reason))
    return infos


def print_named_list(title: str, names: list[str], limit: int | None = None) -> None:
    print(f"\n{title} ({len(names)}):")
    shown = names if limit is None else names[:limit]
    for i, name in enumerate(shown):
        print(f"  {i:3d}: {name}")
    if limit is not None and len(names) > limit:
        print(f"  ... {len(names) - limit} more")
