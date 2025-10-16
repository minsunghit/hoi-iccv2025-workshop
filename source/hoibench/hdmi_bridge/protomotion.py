from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .features import flatten_features
from .amp import _load_motion_feature_bank


class ProtoMotionGuidance:
    """Prototype-based motion prior that encourages similarity to expert motions."""

    def __init__(
        self,
        task_name: str,
        device: torch.device | str = "cpu",
        num_prototypes: int = 128,
        reward_scale: float = 1.0,
    ) -> None:
        self.task_name = task_name
        self.device = torch.device(device)
        self.num_prototypes = num_prototypes
        self.reward_scale = reward_scale
        self.feature_keys = ("joint_pos", "joint_vel", "root_lin_vel", "root_ang_vel")

        bank = _load_motion_feature_bank(self.device, max_samples=8192)
        if bank.numel() == 0:
            self.prototypes = None
        else:
            if bank.shape[0] <= num_prototypes:
                proto = bank
            else:
                perm = torch.randperm(bank.shape[0], device=self.device)[:num_prototypes]
                proto = bank[perm]
            proto = proto[:, : bank.shape[1]]
            proto = F.normalize(proto, dim=-1)
            self.prototypes = proto

    def compute_reward(self, agent_features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.prototypes is None:
            batch = next(iter(agent_features.values())).shape[0] if agent_features else 1
            zeros = torch.zeros(batch, device=self.device)
            return zeros, {"active": 0.0}

        agent_matrix = flatten_features(agent_features, self.feature_keys)
        if agent_matrix is None:
            batch = next(iter(agent_features.values())).shape[0] if agent_features else 1
            zeros = torch.zeros(batch, device=self.device)
            return zeros, {"active": 0.0}

        dim = min(agent_matrix.shape[1], self.prototypes.shape[1])
        agent_matrix = agent_matrix[:, :dim]
        agent_matrix = F.normalize(agent_matrix, dim=-1)

        prototypes = self.prototypes[:, :dim]
        sims = torch.matmul(agent_matrix, prototypes.transpose(0, 1))
        best_sim, _ = torch.max(sims, dim=-1)
        reward = self.reward_scale * best_sim.clamp(min=0.0)

        stats = {
            "active": 1.0,
            "mean_similarity": best_sim.mean().item(),
            "max_similarity": best_sim.max().item(),
        }
        return reward, stats


_PROTO_CACHE: Dict[Tuple[str, str], ProtoMotionGuidance] = {}


def get_protomotion_guidance(
    task_name: str,
    device: torch.device | str = "cpu",
    **kwargs,
) -> ProtoMotionGuidance:
    key = (task_name, str(device))
    if key not in _PROTO_CACHE:
        _PROTO_CACHE[key] = ProtoMotionGuidance(task_name, device=device, **kwargs)
    return _PROTO_CACHE[key]
