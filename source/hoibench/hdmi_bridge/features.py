from __future__ import annotations

from typing import Dict, Iterable, Sequence

import torch


def _resolve_body_index(robot_data, preferred: Sequence[str], fallback_substrings: Sequence[str]) -> int | None:
    """Find the body index for the requested link."""
    body_names = [name.lower() for name in robot_data.body_names]
    for name in preferred:
        if name is None:
            continue
        name = name.lower()
        if name in body_names:
            return body_names.index(name)
    for i, name in enumerate(body_names):
        if all(substr in name for substr in fallback_substrings):
            return i
    return None


def _get_wrist_positions(env) -> Dict[str, torch.Tensor]:
    robot_data = env.robot.data
    if not hasattr(env, "_hdmi_wrist_indices"):
        left_idx = _resolve_body_index(
            robot_data,
            [
                getattr(env.cfg.robot, "left_wrist_body", None),
                getattr(env.cfg.robot, "left_hand_body", None),
                "left_wrist",
                "l_wrist",
                "lefthand",
                "left_hand",
            ],
            ["left", "wrist"],
        )
        right_idx = _resolve_body_index(
            robot_data,
            [
                getattr(env.cfg.robot, "right_wrist_body", None),
                getattr(env.cfg.robot, "right_hand_body", None),
                "right_wrist",
                "r_wrist",
                "righthand",
                "right_hand",
            ],
            ["right", "wrist"],
        )
        env._hdmi_wrist_indices = (left_idx, right_idx)
    left_idx, right_idx = env._hdmi_wrist_indices

    wrists = {}
    if left_idx is not None:
        wrists["left_wrist_pos"] = robot_data.body_link_pos_w[:, left_idx]
        wrists["left_wrist_vel"] = robot_data.body_link_lin_vel_w[:, left_idx]
    if right_idx is not None:
        wrists["right_wrist_pos"] = robot_data.body_link_pos_w[:, right_idx]
        wrists["right_wrist_vel"] = robot_data.body_link_lin_vel_w[:, right_idx]
    return wrists


def _get_tensor(attr, default_shape: torch.Size, device) -> torch.Tensor:
    if attr is None:
        return torch.zeros(default_shape, device=device)
    return attr


def collect_task_features(env, task_name: str | None = None) -> Dict[str, torch.Tensor]:
    """Collect a consistent set of agent-centric features for HDMI distillation."""
    robot_data = env.robot.data
    device = robot_data.joint_pos.device
    num_envs = robot_data.joint_pos.shape[0]

    features: Dict[str, torch.Tensor] = {
        "joint_pos": robot_data.joint_pos,
        "joint_vel": robot_data.joint_vel,
        "root_pos": robot_data.root_link_pos_w,
        "root_quat": robot_data.root_link_quat_w,
        "root_lin_vel": robot_data.root_link_lin_vel_w,
        "root_ang_vel": robot_data.root_link_ang_vel_w,
    }

    wrists = _get_wrist_positions(env)
    features.update(wrists)

    obj = getattr(env, "obj", None)
    if obj is not None:
        obj_data = obj.data
        features["obj_pos"] = obj_data.root_pos_w
        features["obj_quat"] = obj_data.root_quat_w
        features["obj_lin_vel"] = _get_tensor(getattr(obj_data, "root_lin_vel_w", None), (num_envs, 3), device)
        features["obj_ang_vel"] = _get_tensor(getattr(obj_data, "root_ang_vel_w", None), (num_envs, 3), device)

    # Optional task-specific scalars
    if hasattr(env, "_target_xy"):
        features["target_xy"] = env._target_xy
    if hasattr(env, "_prev_target_dist"):
        features["target_dist"] = env._prev_target_dist.unsqueeze(-1)

    # Normalize shape consistency (ensure tensors are contiguous for downstream use)
    for key, value in list(features.items()):
        if value is None:
            features.pop(key)
            continue
        features[key] = value.contiguous()

    return features


def flatten_features(features: Dict[str, torch.Tensor], keys: Iterable[str] | None = None) -> torch.Tensor | None:
    """Flatten and concatenate feature tensors into a single [N, D] matrix."""
    if not features:
        return None
    if keys is None:
        keys = sorted(features.keys())
    pieces = []
    batch = None
    for key in keys:
        if key not in features:
            continue
        value = features[key]
        if batch is None:
            batch = value.shape[0]
        value = value.reshape(value.shape[0], -1)
        pieces.append(value)
    if not pieces:
        return None
    return torch.cat(pieces, dim=-1)
