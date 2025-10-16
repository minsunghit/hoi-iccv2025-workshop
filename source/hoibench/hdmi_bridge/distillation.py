from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import json
import torch
import numpy as np


@dataclass
class _TeacherData:
    features: torch.Tensor
    actions: torch.Tensor
    feature_mean: Optional[torch.Tensor]
    feature_std: Optional[torch.Tensor]
    feature_keys: Optional[Tuple[str, ...]]
    feature_slices: Optional[Dict[str, Tuple[int, int]]]


def _resolve_data_root(explicit: str | Path | None) -> Optional[Path]:
    if explicit:
        path = Path(explicit).expanduser()
        if path.exists():
            return path

    env_root = Path.cwd()
    candidates = [
        env_root / "HDMI" / "data",
        env_root.parent / "HDMI" / "data",
        Path(__file__).resolve().parents[3] / ".." / "HDMI" / "data",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_teacher_file(path: Path, device: torch.device | str) -> Optional[_TeacherData]:
    if not path.exists():
        return None

    suffix = path.suffix.lower()
    payload: Dict[str, object]

    if suffix == ".pt":
        payload = torch.load(path, map_location=device)
    elif suffix in {".json", ".js"}:
        payload = json.loads(path.read_text())
    elif suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        payload = {k: data[k].tolist() for k in data.files}
    else:
        return None

    def _to_tensor(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.to(device)
        arr = torch.tensor(value, dtype=torch.float32, device=device)
        return arr

    features = _to_tensor(payload.get("features"))
    actions = _to_tensor(payload.get("actions"))
    if features is None or actions is None:
        return None

    feature_mean = _to_tensor(payload.get("feature_mean"))
    feature_std = _to_tensor(payload.get("feature_std"))
    feature_keys = payload.get("feature_keys")
    feature_slices = payload.get("feature_slices")
    if feature_keys is not None:
        feature_keys = tuple(feature_keys)
    if feature_slices is not None:
        feature_slices = {k: tuple(v) for k, v in feature_slices.items()}

    return _TeacherData(
        features=features,
        actions=actions,
        feature_mean=feature_mean,
        feature_std=feature_std,
        feature_keys=feature_keys,
        feature_slices=feature_slices,
    )


class HDMIDistiller:
    """Utility that turns HDMI trajectories into an imitation reward term."""

    def __init__(
        self,
        task_name: str,
        device: torch.device | str = "cpu",
        data_root: str | Path | None = None,
        max_neighbors: int = 32,
        temperature: float = 0.35,
        reward_scale: float = 2.0,
        min_teacher_count: int = 4,
    ) -> None:
        self.task_name = task_name
        self.device = torch.device(device)
        self.max_neighbors = max_neighbors
        self.temperature = temperature
        self.reward_scale = reward_scale
        self.min_teacher_count = min_teacher_count

        root = _resolve_data_root(data_root)
        teacher = None
        if root is not None:
            distill_dir = root / "distillation"
            for suffix in (".pt", ".json", ".npz"):
                candidate = distill_dir / f"{task_name}_teacher{suffix}"
                teacher = _load_teacher_file(candidate, self.device)
                if teacher is not None:
                    break
        self.teacher = teacher

        self._prepared = False
        self._active_keys: Tuple[str, ...] = ()
        self._teacher_matrix: Optional[torch.Tensor] = None
        self._feature_mean = None
        self._feature_std = None

        self._running_count = 0
        self._running_mean = None
        self._running_m2 = None

    def _prepare(self, agent_features: Dict[str, torch.Tensor]) -> None:
        if self.teacher is None:
            self._prepared = True
            return

        teacher = self.teacher
        if teacher.feature_keys:
            ordered_keys = [k for k in teacher.feature_keys if k in agent_features]
        else:
            ordered_keys = sorted(agent_features.keys())

        if not ordered_keys:
            ordered_keys = sorted(agent_features.keys())

        self._active_keys = tuple(ordered_keys)

        if teacher.feature_slices:
            pieces = []
            for key in self._active_keys:
                if key in teacher.feature_slices:
                    start, end = teacher.feature_slices[key]
                    pieces.append(teacher.features[:, start:end])
            if pieces:
                self._teacher_matrix = torch.cat(pieces, dim=-1)
            else:
                self._teacher_matrix = teacher.features
        else:
            self._teacher_matrix = teacher.features

        if teacher.feature_mean is not None and teacher.feature_std is not None:
            if teacher.feature_slices:
                mean_pieces = []
                std_pieces = []
                for key in self._active_keys:
                    if key in teacher.feature_slices:
                        start, end = teacher.feature_slices[key]
                        mean_pieces.append(teacher.feature_mean[start:end])
                        std_pieces.append(teacher.feature_std[start:end])
                if mean_pieces:
                    self._feature_mean = torch.cat(mean_pieces, dim=-1)
                    self._feature_std = torch.cat(std_pieces, dim=-1)
                else:
                    self._feature_mean = teacher.feature_mean
                    self._feature_std = teacher.feature_std
            else:
                self._feature_mean = teacher.feature_mean
                self._feature_std = teacher.feature_std

        self._prepared = True

    def _flatten_agent_features(self, agent_features: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        if not agent_features:
            return None

        keys = self._active_keys or tuple(sorted(agent_features.keys()))
        pieces = []
        for key in keys:
            if key not in agent_features:
                continue
            value = agent_features[key].reshape(agent_features[key].shape[0], -1)
            pieces.append(value)
        if not pieces:
            return None
        return torch.cat(pieces, dim=-1)

    def _maybe_update_stats(self, features: torch.Tensor) -> None:
        if features is None:
            return
        batch = features.shape[0]
        feat_mean = features.mean(dim=0)
        feat_var = features.var(dim=0, unbiased=False)

        if self._running_count == 0:
            self._running_mean = feat_mean
            self._running_m2 = feat_var * batch
            self._running_count = batch
            return

        total_count = self._running_count + batch
        delta = feat_mean - self._running_mean
        new_mean = self._running_mean + delta * batch / total_count
        self._running_m2 = (
            self._running_m2
            + feat_var * batch
            + delta.pow(2) * (self._running_count * batch / total_count)
        )
        self._running_mean = new_mean
        self._running_count = total_count

    def _normalize(self, features: torch.Tensor) -> torch.Tensor:
        if features is None:
            return features

        if self._feature_mean is not None and self._feature_std is not None:
            mean = self._feature_mean
            std = self._feature_std
        elif self._running_count > 0 and self._running_mean is not None and self._running_m2 is not None:
            mean = self._running_mean
            variance = self._running_m2 / max(self._running_count - 1, 1)
            std = torch.sqrt(variance + 1e-6)
        else:
            return features

        return (features - mean) / (std + 1e-6)

    def compute_reward(
        self,
        agent_features: Dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Return distillation reward and auxiliary stats."""
        if self.teacher is None:
            zeros = torch.zeros(actions.shape[0], device=actions.device)
            return zeros, {"active": 0.0}

        if not self._prepared:
            self._prepare(agent_features)

        agent_matrix = self._flatten_agent_features(agent_features)
        if agent_matrix is None:
            zeros = torch.zeros(actions.shape[0], device=actions.device)
            return zeros, {"active": 0.0}

        self._maybe_update_stats(agent_matrix.detach())
        agent_norm = self._normalize(agent_matrix)
        teacher_norm = self._normalize(self._teacher_matrix)

        if teacher_norm is None:
            zeros = torch.zeros(actions.shape[0], device=actions.device)
            return zeros, {"active": 0.0}

        agent_dim = agent_norm.shape[1]
        teacher_dim = teacher_norm.shape[1]

        if teacher_dim != agent_dim:
            if teacher_dim < agent_dim:
                pad = agent_dim - teacher_dim
                teacher_norm = torch.nn.functional.pad(teacher_norm, (0, pad))
                if self._teacher_matrix is not None and self._teacher_matrix.shape[1] < agent_dim:
                    self._teacher_matrix = torch.nn.functional.pad(self._teacher_matrix, (0, pad))
                if self._feature_mean is not None and self._feature_mean.shape[0] < agent_dim:
                    self._feature_mean = torch.nn.functional.pad(self._feature_mean, (0, pad))
                if self._feature_std is not None and self._feature_std.shape[0] < agent_dim:
                    self._feature_std = torch.nn.functional.pad(self._feature_std, (0, pad))
            else:
                teacher_norm = teacher_norm[:, :agent_dim]
                if self._teacher_matrix is not None and self._teacher_matrix.shape[1] > agent_dim:
                    self._teacher_matrix = self._teacher_matrix[:, :agent_dim]
                if self._feature_mean is not None and self._feature_mean.shape[0] > agent_dim:
                    self._feature_mean = self._feature_mean[:agent_dim]
                if self._feature_std is not None and self._feature_std.shape[0] > agent_dim:
                    self._feature_std = self._feature_std[:agent_dim]

        if teacher_norm is None or teacher_norm.shape[0] < self.min_teacher_count:
            zeros = torch.zeros(actions.shape[0], device=actions.device)
            return zeros, {"active": 0.0}

        distances = torch.cdist(agent_norm, teacher_norm)
        k = min(self.max_neighbors, teacher_norm.shape[0])
        knn_dist, knn_idx = torch.topk(distances, k, largest=False)
        ref_actions = self.teacher.actions[knn_idx]
        if ref_actions.shape[-1] != actions.shape[-1]:
            teacher_act_dim = ref_actions.shape[-1]
            agent_act_dim = actions.shape[-1]
            if teacher_act_dim < agent_act_dim:
                pad = agent_act_dim - teacher_act_dim
                ref_actions = torch.nn.functional.pad(ref_actions, (0, pad))
            else:
                ref_actions = ref_actions[..., :agent_act_dim]

        weights = torch.softmax(-knn_dist / max(self.temperature, 1e-4), dim=-1)
        target_actions = (ref_actions * weights.unsqueeze(-1)).sum(dim=1)

        imitation_error = torch.mean((actions - target_actions) ** 2, dim=-1)
        reward = self.reward_scale * torch.exp(-imitation_error / (self.temperature + 1e-6))

        stats = {
            "active": 1.0,
            "knn": float(k),
            "imitation_error": imitation_error.mean().item(),
            "mean_weight": weights.mean().item(),
        }
        return reward, stats


_DISTILLER_CACHE: Dict[Tuple[str, str], HDMIDistiller] = {}


def get_hdmi_distiller(
    task_name: str,
    device: torch.device | str = "cpu",
    **kwargs,
) -> HDMIDistiller:
    key = (task_name, str(device))
    if key not in _DISTILLER_CACHE:
        _DISTILLER_CACHE[key] = HDMIDistiller(task_name, device=device, **kwargs)
    return _DISTILLER_CACHE[key]
