from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .features import flatten_features
from .distillation import _resolve_data_root


_MOTION_BANK_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}


def _gather_motion_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    motion_dir = root / "motion"
    if not motion_dir.exists():
        return []
    files = sorted(motion_dir.glob("**/*.npz"))
    return files


def _load_motion_feature_bank(
    device: torch.device,
    max_samples: int = 8192,
) -> torch.Tensor:
    cache_key = (str(device), max_samples)
    if cache_key in _MOTION_BANK_CACHE:
        return _MOTION_BANK_CACHE[cache_key]

    data_root = _resolve_data_root(None)
    if data_root is None:
        bank = torch.zeros((0, 1), device=device)
        _MOTION_BANK_CACHE[cache_key] = bank
        return bank

    paths = _gather_motion_files(data_root)
    if not paths:
        bank = torch.zeros((0, 1), device=device)
        _MOTION_BANK_CACHE[cache_key] = bank
        return bank

    feature_chunks = []
    for path in paths:
        try:
            payload = np.load(path, allow_pickle=True)
        except Exception:
            continue

        if "joint_pos" not in payload or "joint_vel" not in payload:
            continue

        joint_pos = payload["joint_pos"].astype(np.float32)
        joint_vel = payload["joint_vel"].astype(np.float32)

        if joint_pos.ndim < 2 or joint_vel.ndim < 2:
            continue

        # root linear/angular velocity from first body if available
        if "body_lin_vel_w" in payload and payload["body_lin_vel_w"].ndim >= 3:
            root_lin = payload["body_lin_vel_w"][:, 0, :].astype(np.float32)
        else:
            root_lin = np.zeros((joint_pos.shape[0], 3), dtype=np.float32)

        if "body_ang_vel_w" in payload and payload["body_ang_vel_w"].ndim >= 3:
            root_ang = payload["body_ang_vel_w"][:, 0, :].astype(np.float32)
        else:
            root_ang = np.zeros((joint_pos.shape[0], 3), dtype=np.float32)

        frames = min(joint_pos.shape[0], joint_vel.shape[0], root_lin.shape[0], root_ang.shape[0])
        if frames == 0:
            continue

        feat = np.concatenate(
            [
                joint_pos[:frames].reshape(frames, -1),
                joint_vel[:frames].reshape(frames, -1),
                root_lin[:frames],
                root_ang[:frames],
            ],
            axis=-1,
        )
        feature_chunks.append(feat)

    if not feature_chunks:
        bank = torch.zeros((0, 1), device=device)
        _MOTION_BANK_CACHE[cache_key] = bank
        return bank

    bank_np = np.concatenate(feature_chunks, axis=0)
    if bank_np.shape[0] > max_samples:
        rng = np.random.default_rng(42)
        indices = rng.choice(bank_np.shape[0], size=max_samples, replace=False)
        bank_np = bank_np[indices]

    bank = torch.from_numpy(bank_np).to(device=device)
    _MOTION_BANK_CACHE[cache_key] = bank
    return bank


class AMPDiscriminator:
    """Lightweight AMP-inspired discriminator using motion feature statistics."""

    def __init__(
        self,
        task_name: str,
        device: torch.device | str = "cpu",
        reward_scale: float = 1.5,
        max_samples: int = 8192,
    ) -> None:
        self.task_name = task_name
        self.device = torch.device(device)
        self.reward_scale = reward_scale
        self.feature_keys = ("joint_pos", "joint_vel", "root_lin_vel", "root_ang_vel")

        expert_bank = _load_motion_feature_bank(self.device, max_samples=max_samples)
        if expert_bank.numel() == 0:
            self.expert_mean = None
            self.expert_var = None
            self.expert_bank = None
        else:
            self.expert_bank = expert_bank
            self.expert_mean = expert_bank.mean(dim=0)
            self.expert_var = expert_bank.var(dim=0, unbiased=False) + 1e-4

    def compute_reward(self, agent_features: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        if self.expert_bank is None or self.expert_mean is None or self.expert_var is None:
            batch = next(iter(agent_features.values())).shape[0] if agent_features else 1
            zeros = torch.zeros(batch, device=self.device)
            return zeros, {"active": 0.0}

        agent_matrix = flatten_features(agent_features, self.feature_keys)
        if agent_matrix is None:
            batch = next(iter(agent_features.values())).shape[0] if agent_features else 1
            zeros = torch.zeros(batch, device=self.device)
            return zeros, {"active": 0.0}

        dim = min(agent_matrix.shape[1], self.expert_mean.shape[0])
        agent_matrix = agent_matrix[:, :dim]
        mean = self.expert_mean[:dim]
        var = self.expert_var[:dim]

        z = (agent_matrix - mean) / torch.sqrt(var)
        mahalanobis = (z ** 2).sum(dim=-1)
        reward = self.reward_scale * torch.exp(-0.5 * mahalanobis)

        stats = {
            "active": 1.0,
            "mahalanobis": mahalanobis.mean().item(),
            "feature_dim": float(dim),
        }
        return reward, stats


_AMP_CACHE: Dict[Tuple[str, str], AMPDiscriminator] = {}


def get_amp_discriminator(
    task_name: str,
    device: torch.device | str = "cpu",
    **kwargs,
) -> AMPDiscriminator:
    key = (task_name, str(device))
    if key not in _AMP_CACHE:
        _AMP_CACHE[key] = AMPDiscriminator(task_name, device=device, **kwargs)
    return _AMP_CACHE[key]
