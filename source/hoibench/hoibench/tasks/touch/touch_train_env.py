# Copyright (c) 2022-2025
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations
import torch
import torch.nn.functional as F
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply
from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn
from collections.abc import Sequence
from math import pi

from .base import HOIEnv
from .touch_cfg import TouchEnvCfg


class TouchEnv(HOIEnv):
    """Touch 任务（Direct RL）加入 Residual-on-Action (ROA) 的版本。

    - 不依赖 demonstrations：用一个“能站住”的参考控制 a_ref（站姿关节目标），让策略输出残差 a_res。
    - 最终命令：a = a_ref + roa_scale * (action_scale * a_res)，并裁剪到关节软限内。
    - 观测中保留 root 系目标相对位移（goal_rel），可继续扩展为完整 object-in-root 表征。
    - 奖励保留你已有的项，并加上“站立/持触”等门控，避免躺地乱撞。
    """

    cfg: TouchEnvCfg

    def __init__(self, cfg: TouchEnvCfg, render_mode: str | None = None, **kwargs):
        self.env_spacing = cfg.scene.env_spacing
        self.env_sample_len = self.env_spacing - 2

        super().__init__(cfg, render_mode, **kwargs)

        # -------------------------------
        # 尺寸/空间定义
        # -------------------------------
        ndof = self.robot.data.joint_pos.shape[1]
        base_self_dim = 2 * ndof + 1 + 6 + 3 + 3   # q, qd, root_z, root_rot6d, root_lin, root_ang
        goal_dim = 3
        obs_dim = base_self_dim + goal_dim

        self.cfg.action_space = ndof
        self.cfg.observation_space = obs_dim
        self._configure_gym_env_spaces()

        # 关节范围（用于动作映射与裁剪）
        dof_lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        dof_upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        self.action_offset = 0.5 * (dof_upper + dof_lower)       # 仅在"绝对动作模式"用
        self.action_scale = (dof_upper - dof_lower).clamp_min(1e-6)
        
        # action handling 
        self.use_roa = bool(getattr(self.cfg, "use_roa", True))
        self.roa_scale = float(getattr(self.cfg, "roa_scale", 0.25))

        # -------------------------------
        # HDMI ROA reference pose initialization
        # -------------------------------
        self.kp: float = float(getattr(self.cfg, "kp", 60.0))
        self.kd: float = float(getattr(self.cfg, "kd", 1.5))

        # reference standing pose
        self.q_stand = self.robot.data.default_joint_pos[0].clone().repeat(self.num_envs, 1)

        # 记录上一步距离用于 progress 奖励
        self._prev_xy_dist = torch.full((self.num_envs,), -1.0, device=self.device)

        # 占位：用于在 _apply_action 中缓存最终命令
        self._a_cmd_cache = torch.zeros((self.num_envs, ndof), device=self.device)

    # --------------------------------------------------------------------- #
    # 场景搭建
    # --------------------------------------------------------------------- #
    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.goal = RigidObject(self.cfg.goal)

        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0, restitution=0.0
                ),
            ),
        )

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])

        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["goal"] = self.goal

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # --------------------------------------------------------------------- #
    # Reset
    # --------------------------------------------------------------------- #
    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int32, device=self.device)
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.int32, device=self.device).contiguous()
        if len(env_ids) == 0:
            return
        self.episode_length_buf[env_ids] = 0

        device = self.device
        half_x = half_y = 0.5 * float(self.env_sample_len)
        robot_r = 1.0
        max_trials = 1000
        yaw_range = pi

        root_state = self.robot.data.default_root_state[env_ids].clone()  # (N,13)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()

        origins = self.scene.env_origins[env_ids]  # (N,3)

        N = len(env_ids)
        robot_xy = torch.zeros((N, 2), device=device)

        def _sample_xy(cx: float, cy: float, r_keepout: float):
            x_lo, x_hi = cx - (half_x - r_keepout), cx + (half_x - r_keepout)
            y_lo, y_hi = cy - (half_y - r_keepout), cy + (half_y - r_keepout)
            if x_hi < x_lo or y_hi < y_lo:
                return cx, cy
            rx = torch.empty((), device=device).uniform_(x_lo, x_hi).item()
            ry = torch.empty((), device=device).uniform_(y_lo, y_hi).item()
            return rx, ry

        for i in range(N):
            cx, cy, cz = origins[i].tolist()
            # 随机放置机器人
            for _ in range(max_trials):
                rx, ry = _sample_xy(cx, cy, robot_r)
                robot_xy[i, 0], robot_xy[i, 1] = rx, ry
                break

            world_z = cz + (root_state[i, 2].item() if root_state.ndim == 2 else 0.0)
            root_state[i, 0] = robot_xy[i, 0]
            root_state[i, 1] = robot_xy[i, 1]
            root_state[i, 2] = world_z

        # 随机 yaw
        yaw = torch.empty((N,), device=device).uniform_(-yaw_range, yaw_range)
        cos, sin = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        quat = torch.stack([cos, torch.zeros_like(cos), torch.zeros_like(cos), sin], dim=-1)  # wxyz
        self.robot.write_root_link_pose_to_sim(torch.cat([root_state[:, :3], quat], dim=-1), env_ids)
        self.robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        # 目标点
        if not hasattr(self, "goal_pos_w"):
            self.goal_pos_w = torch.zeros((self.num_envs, 3), device=device)

        goal_pose = torch.zeros((N, 7), device=device)
        goal_pose[:, 3] = 1.0  # identity quat

        approx_R = float(getattr(self.cfg, "approx_reach", 1.0))
        approx_R = max(0.2, approx_R)
        for i in range(N):
            cx, cy, cz = origins[i].tolist()
            rx, ry, rz = root_state[i, 0].item(), root_state[i, 1].item(), root_state[i, 2].item()
            z_lo = cz + 0.05
            z_hi = max(z_lo + 0.10, rz + approx_R)
            gz = torch.empty((), device=device).uniform_(z_lo, z_hi).item()
            r = torch.empty((), device=device).uniform_(0.05, approx_R).item()
            ang = torch.empty((), device=device).uniform_(-pi, pi).item()
            gx = rx + r * torch.cos(torch.tensor(ang, device=device)).item()
            gy = ry + r * torch.sin(torch.tensor(ang, device=device)).item()
            x_lo, x_hi = cx - (0.5 * self.env_sample_len - 0.2), cx + (0.5 * self.env_sample_len - 0.2)
            y_lo, y_hi = cy - (0.5 * self.env_sample_len - 0.2), cy + (0.5 * self.env_sample_len - 0.2)
            gx = min(max(gx, x_lo), x_hi)
            gy = min(max(gy, y_lo), y_hi)
            env_i = int(env_ids[i])
            self.goal_pos_w[env_i] = torch.tensor([gx, gy, gz], device=device)
            goal_pose[i, 0:3] = self.goal_pos_w[env_i]

        self.goal.write_root_pose_to_sim(goal_pose, env_ids)

        # 进度度量复位
        self._prev_xy_dist[env_ids] = -1.0

        # 参考站姿（作为 a_ref），按 env 维度铺开
        self.q_stand[env_ids] = self.robot.data.default_joint_pos[env_ids].clone()

    # --------------------------------------------------------------------- #
    # 成功/超时
    # --------------------------------------------------------------------- #
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.device
        time_out = (self.episode_length_buf >= self.max_episode_length - 1).to(device)

        thr = float(getattr(self.cfg, "touch_threshold", 0.03))

        names = self.robot.data.body_names
        contact_idx = names.index(self.cfg.contact_body)
        contact_pos = self.robot.data.body_link_pos_w[:, contact_idx]  # (N,3)

        # 站立门控：只有站起来才允许判定成功
        root_z = self.robot.data.root_link_pos_w[:, 2]
        stand_height = float(getattr(self.cfg, "stand_height", 0.5))
        is_standing = root_z > stand_height

        d = torch.linalg.norm(contact_pos - self.goal_pos_w, dim=-1)  # (N,)
        cond_now = (d < thr) & is_standing

        if not hasattr(self, "_succ_streak"):
            self._succ_streak = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self._succ_streak = torch.where(cond_now, self._succ_streak + 1, torch.zeros_like(self._succ_streak))

        done_success = self._succ_streak >= 2  # 连续 2 步触达判成功
        time_out = time_out & (~done_success)
        return done_success, time_out

    # --------------------------------------------------------------------- #
    # 主循环：step
    # --------------------------------------------------------------------- #
    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        action = action.to(self.device)
        if self.cfg.action_noise_model:
            action = self._action_noise_model(action)

        self._pre_physics_step(action)

        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
            self.scene.update(dt=self.physics_dt)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # dones / rewards
        self.reset_terminated[:], self.reset_time_outs[:] = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self.reward_buf = self._get_rewards()

        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            self._reset_idx(reset_env_ids)
            self.scene.write_data_to_sim()
            self.sim.forward()
            if self.sim.has_rtx_sensors() and self.cfg.rerender_on_reset:
                self.sim.render()

        self.obs_buf = self._get_observations()
        if self.cfg.observation_noise_model:
            self.obs_buf["policy"] = self._observation_noise_model(self.obs_buf["policy"])
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    # --------------------------------------------------------------------- #
    # ROA：参考控制（a_ref）
    # --------------------------------------------------------------------- #
    def _compute_a_ref(self) -> torch.Tensor:
        """产生一个“能站住”的参考关节目标 a_ref（位置控制）。
        若你后续接 IK/OSC/MPC/旧策略，只需替换此函数。
        """
        # 这里用站姿作为参考；也可以做分阶段轨迹（靠近/接触/操控）。
        return self.q_stand

    # --------------------------------------------------------------------- #
    # 施加动作
    # --------------------------------------------------------------------- #
    def _apply_action(self):
        """把“最终命令”发给机器人：
        - use_roa=True：a = a_ref + roa_scale * (action_scale * a_res)
        - use_roa=False：沿用原始的绝对动作映射
        """
        dof_lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        dof_upper = self.robot.data.soft_joint_pos_limits[0, :, 1]

        if self.use_roa:
            a_ref = self._compute_a_ref()                         # (N, ndof)
            a_res = self.roa_scale * (self.action_scale * self.actions)  # 残差映射到“关节量纲”
            a_cmd = a_ref + a_res
            a_cmd = torch.max(torch.min(a_cmd, dof_upper), dof_lower)    # 裁剪到软限
            self._a_cmd_cache = a_cmd
            self.robot.set_joint_position_target(a_cmd)
        else:
            # 原始“绝对动作”模式：action ∈ [-1,1] → 关节目标
            target = self.action_offset + self.action_scale * self.actions
            target = torch.max(torch.min(target, dof_upper), dof_lower)
            self._a_cmd_cache = target
            self.robot.set_joint_position_target(target)

    # --------------------------------------------------------------------- #
    # 预物理步（接收策略动作）
    # --------------------------------------------------------------------- #
    def _pre_physics_step(self, actions: torch.Tensor):
        # 策略输出视为“残差 a_res 的归一化形态”，范围 [-1,1]
        self.actions = actions
        self.actions = torch.nan_to_num(self.actions, nan=0.0, posinf=0.0, neginf=0.0)
        self.actions.clamp_(-1.0, 1.0)

    # --------------------------------------------------------------------- #
    # 观测
    # --------------------------------------------------------------------- #
    def _get_observations(self) -> VecEnvObs:
        device = self.device
        ndof = self.robot.data.joint_pos.shape[1]
        q = self.robot.data.joint_pos
        qd = self.robot.data.joint_vel

        # 以 reference_body（若提供）或 root_link 作为“根”
        ref_name = self.cfg.reference_body
        names = self.robot.data.body_names
        if ref_name and (ref_name in names):
            rb = names.index(ref_name)
            root_pos_w = self.robot.data.body_link_pos_w[:, rb]
            root_quat_w = self.robot.data.body_link_quat_w[:, rb]
            root_lin_w = self.robot.data.body_link_lin_vel_w[:, rb]
            root_ang_w = self.robot.data.body_link_ang_vel_w[:, rb]
        else:
            root_pos_w = self.robot.data.root_link_pos_w
            root_quat_w = self.robot.data.root_link_quat_w
            root_lin_w = self.robot.data.root_link_lin_vel_w
            root_ang_w = self.robot.data.root_link_ang_vel_w

        # root 6D 朝向（Isaac Lab 常见做法）
        ex = torch.zeros_like(root_pos_w); ex[:, 0] = 1.0
        ez = torch.zeros_like(root_pos_w); ez[:, 2] = 1.0
        tangent = quat_apply(root_quat_w, ex)
        normal = quat_apply(root_quat_w, ez)
        root_rot_6d = torch.cat([tangent, normal], dim=-1)
        root_z = root_pos_w[:, 2:3]

        # 目标点对 root 的相对位移（root-centric 位置）
        goal_rel = self.goal_pos_w - root_pos_w  # (N,3)

        self_part = torch.cat([q, qd, root_z, root_rot_6d, root_lin_w, root_ang_w], dim=-1)
        policy_obs = torch.cat([self_part, goal_rel], dim=-1)

        if isinstance(self.cfg.observation_space, int):
            assert policy_obs.shape[1] == self.cfg.observation_space,\
                f"Obs length mismatch: got {policy_obs.shape[1]}, expect {self.cfg.observation_space}"

        obs = {"policy": torch.nan_to_num(policy_obs)}
        return obs

    # --------------------------------------------------------------------- #
    # 奖励
    # --------------------------------------------------------------------- #
    def _get_rewards(self) -> torch.Tensor:
        device = self.device
        eps = 1e-6

        # ----------weights ----------
        w_progress      = 2.5  # Increased for better progress tracking
        w_dist          = 2.5  # Increased for better distance tracking
        w_stable        = 0.8  # Increased for stability
        w_action        = 1.5e-3  # Reduced for ROA compatibility
        w_qd            = 0.8e-4  # Reduced for smoother motion
        w_limits        = 1.5e-2  # Reduced for ROA
        bonus_success   = 12.0  # Increased success bonus
        penalty_timeout = 0.5  # Reduced timeout penalty
        step_time_pen   = 0.005  # Reduced step penalty
        
        # additional rewards
        w_approach_smooth = 1.2  # Approach smoothness
        w_contact_awareness = 1.0  # Contact awareness

        # 根状态
        ref_name = self.cfg.reference_body
        names = self.robot.data.body_names
        if ref_name and (ref_name in names):
            rb = names.index(ref_name)
            root_pos_w  = self.robot.data.body_link_pos_w[:, rb]
            root_quat_w = self.robot.data.body_link_quat_w[:, rb]
            root_lin_w  = self.robot.data.body_link_lin_vel_w[:, rb]
            root_ang_w  = self.robot.data.body_link_ang_vel_w[:, rb]
        else:
            root_pos_w  = self.robot.data.root_link_pos_w
            root_quat_w = self.robot.data.root_link_quat_w
            root_lin_w  = self.robot.data.root_link_lin_vel_w
            root_ang_w  = self.robot.data.root_link_ang_vel_w

        # 触碰距离
        contact_idx = names.index(self.cfg.contact_body)
        contact_pos = self.robot.data.body_link_pos_w[:, contact_idx]
        dist = torch.linalg.norm(contact_pos - self.goal_pos_w, dim=-1)  # (N,)

        # 进度
        prev = torch.where(self._prev_xy_dist < 0.0, dist.detach(), self._prev_xy_dist)
        r_progress = w_progress * (prev - dist)
        self._prev_xy_dist = dist.detach()

        # 距离
        sigma = 0.30
        r_dist = w_dist * torch.exp(-dist / (sigma + eps))

        # Stability reward: enhanced for better balance
        near_mask = (dist < 0.15).float()
        r_stable = w_stable * near_mask * (
            1.0 / (1.0 + root_lin_w.norm(dim=-1)) + 1.0 / (1.0 + root_ang_w.norm(dim=-1))
        )
        
        # Approach smoothness reward
        if hasattr(self, '_prev_contact_pos'):
            approach_vel = torch.linalg.norm(contact_pos - self._prev_contact_pos, dim=-1)
            r_approach_smooth = w_approach_smooth * torch.exp(-approach_vel / 0.02)
        else:
            r_approach_smooth = torch.zeros_like(dist)
        self._prev_contact_pos = contact_pos.clone()
        
        # Contact awareness reward
        contact_threshold = 0.05
        contact_mask = (dist < contact_threshold).float()
        r_contact_awareness = w_contact_awareness * contact_mask * torch.exp(-dist / 0.02)

        # 正则
        p_action = w_action * (self.actions ** 2).sum(dim=-1)
        qd = self.robot.data.joint_vel
        p_qd = w_qd * (qd ** 2).sum(dim=-1)

        # 关节限惩罚
        lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        q     = self.robot.data.joint_pos
        rel   = (q - lower) / (upper - lower + eps)
        margin = torch.clamp(0.95 - torch.minimum(rel, 1 - rel), min=0.0)
        p_limits = w_limits * (margin ** 2).sum(dim=-1)

        # 奖励/惩罚汇总
        bonus = torch.zeros_like(dist)
        if hasattr(self, "reset_terminated"):
            bonus = bonus + bonus_success * self.reset_terminated.float()
        if hasattr(self, "reset_time_outs"):
            bonus = bonus - penalty_timeout * self.reset_time_outs.float()
        step_pen = step_time_pen * torch.ones_like(dist)

        # 站立奖励 + 站立门控
        root_z = self.robot.data.root_link_pos_w[:, 2]
        stand_height = float(getattr(self.cfg, "stand_height", 0.7))
        stand_reward = 5.0 * (root_z - stand_height).clamp(min=0.0)
        is_standing = (root_z > stand_height).float()

        # 持触奖励：只有站起来且距离很小才给
        hold_mask = (dist < 0.03).float() * is_standing
        if hasattr(self, "_succ_streak"):
            r_hold = 1000.0 * (self._succ_streak.float() / 5).clamp(max=1.0) * hold_mask
        else:
            r_hold = torch.zeros_like(dist)

        # “身体中心/手”到目标距离（辅助 shaping）
        center_dist = torch.linalg.norm(root_pos_w - self.goal_pos_w, dim=-1)
        w_center_dist = 5.0
        r_center_dist = w_center_dist * torch.exp(-center_dist / (sigma + eps))

        hand_idx = names.index(getattr(self.cfg, "hand_body", "right_palm_link"))
        hand_pos = self.robot.data.body_link_pos_w[:, hand_idx]
        hand_dist = torch.linalg.norm(hand_pos - self.goal_pos_w, dim=-1)
        w_hand_dist = 1000.0
        r_hand_dist = w_hand_dist * torch.exp(-hand_dist / (sigma + eps))

        from hoibench.hdmi_bridge import (
            collect_task_features,
            get_hdmi_distiller,
            get_amp_discriminator,
            get_protomotion_guidance,
        )

        if not hasattr(self, "_hdmi_distiller"):
            self._hdmi_distiller = get_hdmi_distiller("touch", device=self.device)
        if not hasattr(self, "_amp_discriminator"):
            self._amp_discriminator = get_amp_discriminator("touch", device=self.device)
        if not hasattr(self, "_protomotion_guidance"):
            self._protomotion_guidance = get_protomotion_guidance("touch", device=self.device)

        hdmi_features = collect_task_features(self, "touch")
        distill_reward, distill_stats = self._hdmi_distiller.compute_reward(hdmi_features, self.actions)
        amp_reward, amp_stats = self._amp_discriminator.compute_reward(hdmi_features)
        proto_reward, proto_stats = self._protomotion_guidance.compute_reward(hdmi_features)

        reward = (
            r_progress * is_standing
            + r_dist * is_standing
            + r_stable * is_standing
            + r_approach_smooth * is_standing
            + r_contact_awareness * is_standing
            + r_hold
            + stand_reward
            + r_center_dist * is_standing
            + r_hand_dist * is_standing
            - p_action
            - p_qd
            - p_limits
            + bonus
            - step_pen
        )
        reward = torch.nan_to_num(reward + distill_reward + amp_reward + proto_reward, nan=0.0, posinf=0.0, neginf=0.0)

        self.extras["r_terms"] = {
            "progress": r_progress.mean().item(),
            "dist":     r_dist.mean().item(),
            "center_dist": r_center_dist.mean().item(),
            "hand_dist":   r_hand_dist.mean().item(),
            "stand":    stand_reward.mean().item(),
            "hold":     r_hold.mean().item(),
            "stable":   r_stable.mean().item(),
            "p_action": p_action.mean().item(),
            "p_qd":     p_qd.mean().item(),
            "p_limits": p_limits.mean().item(),
            "bonus":    bonus.mean().item(),
            "distill":  distill_reward.mean().item(),
            "amp":      amp_reward.mean().item(),
            "proto":    proto_reward.mean().item(),
        }
        self.extras["distill_stats"] = distill_stats
        self.extras["amp_stats"] = amp_stats
        self.extras["proto_stats"] = proto_stats
        return reward
