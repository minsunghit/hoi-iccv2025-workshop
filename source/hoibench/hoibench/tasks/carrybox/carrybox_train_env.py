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

from ..sitchair.base import HOIEnv
from .carrybox_cfg import CarryboxEnvCfg


class CarryboxEnv(HOIEnv):
    cfg: CarryboxEnvCfg

    def __init__(self, cfg: CarryboxEnvCfg, render_mode: str | None = None, **kwargs):
        self.env_spacing = cfg.scene.env_spacing
        self.env_sample_len = self.env_spacing - 2

        super().__init__(cfg, render_mode, **kwargs)

        ndof = self.robot.data.joint_pos.shape[1]
        base_self_dim = 2 * ndof + 1 + 6 + 3 + 3
        inter_dim = 10
        obs_dim = base_self_dim + inter_dim + 2  # + goal_xy (obj->target XY)

        self.cfg.action_space = ndof
        self.cfg.observation_space = obs_dim
        self._configure_gym_env_spaces()

        # action scaling
        dof_lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        dof_upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        self.action_offset = 0.5 * (dof_upper + dof_lower)
        self.action_scale = (dof_upper - dof_lower).clamp_min(1e-6)
        
        # Action handling (without changing observations)
        self.use_roa = bool(getattr(self.cfg, "use_roa", True))
        self.roa_scale = float(getattr(self.cfg, "roa_scale", 0.25))
        self.q_stand = self.robot.data.default_joint_pos[0].clone().repeat(self.num_envs, 1)

        # caches
        self._obj_init_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self._target_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self._prev_target_dist = torch.full((self.num_envs,), -1.0, device=self.device)
        self._counted_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        
        # statistics
        self.stat_success_count = 0
        self.stat_timeout_count = 0
        self.stat_success_time_sum = 0.0
        self.stat_timeout_time_sum = 0.0
        self.stat_completed = 0
        self.stat_avg_time = 0.0

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.obj = RigidObject(self.cfg.obj)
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
        self.scene.rigid_objects["obj"] = self.obj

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

        obj_info = self._get_dims(env_ids)
        obj_r_all = obj_info["keepout_radius_xy"]

        root_state = self.robot.data.default_root_state[env_ids].clone()
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        obj_state = self.obj.data.default_root_state[env_ids].clone()

        origins = self.scene.env_origins[env_ids]

        N = len(env_ids)
        robot_xy = torch.zeros((N, 2), device=device)
        obj_xy = torch.zeros((N, 2), device=device)
        obj_yaw = torch.zeros((N,), device=device)
        use_default_quat = torch.zeros((N,), dtype=torch.bool, device=device)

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
            r_obj = float(obj_r_all[i].item())

            placed = False
            for _ in range(max_trials):
                rx, ry = _sample_xy(cx, cy, robot_r)
                ox, oy = _sample_xy(cx, cy, r_obj)
                if ((rx - ox) ** 2 + (ry - oy) ** 2) >= (robot_r + r_obj) ** 2:
                    robot_xy[i, 0], robot_xy[i, 1] = rx, ry
                    obj_xy[i, 0], obj_xy[i, 1] = ox, oy
                    obj_yaw[i] = torch.empty((), device=device).uniform_(-yaw_range, yaw_range)
                    placed = True
                    break

            if not placed:
                robot_xy[i, 0] = cx + float(root_state[i, 0].item())
                robot_xy[i, 1] = cy + float(root_state[i, 1].item())
                obj_xy[i, 0] = cx + float(obj_state[i, 0].item())
                obj_xy[i, 1] = cy + float(obj_state[i, 1].item())
                obj_yaw[i] = 0.0
                use_default_quat[i] = True

            world_z = cz + (root_state[i, 2].item() if root_state.ndim == 2 else 0.0)
            root_state[i, 0] = robot_xy[i, 0]
            root_state[i, 1] = robot_xy[i, 1]
            root_state[i, 2] = world_z

            obj_world_z = cz + (obj_state[i, 2].item() if obj_state.ndim == 2 else 0.0)
            obj_state[i, 0] = obj_xy[i, 0]
            obj_state[i, 1] = obj_xy[i, 1]
            obj_state[i, 2] = obj_world_z

        self.robot.write_root_link_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        cos, sin = torch.cos(0.5 * obj_yaw), torch.sin(0.5 * obj_yaw)
        obj_quat_rand = torch.stack([cos, torch.zeros_like(cos), torch.zeros_like(cos), sin], dim=-1)
        obj_quat_default = obj_state[:, 3:7]
        obj_quat = torch.where(use_default_quat.unsqueeze(-1), obj_quat_default, obj_quat_rand)
        obj_root_pose = torch.cat([obj_state[:, :3], obj_quat], dim=-1)
        self.obj.write_root_pose_to_sim(obj_root_pose, env_ids)

        # caches
        self._obj_init_pos[env_ids] = obj_state[:, :3]
        offset = torch.tensor(self.cfg.target_offset, device=device)
        self._target_xy[env_ids] = obj_state[:, :2] + offset
        self._prev_target_dist[env_ids] = -1.0
        
        # Reset counted mask for reset environments
        self._counted_mask[env_ids] = False

    def _get_dims(self, env_ids: Sequence[int] | None = None):
        import numpy as np
        import isaacsim.core.utils.bounds as bounds_utils
        import isaacsim.core.utils.stage as stage_utils

        device = self.device
        if env_ids is None:
            env_ids = list(range(self.num_envs))
        else:
            env_ids = list(env_ids) or [0]

        pat = self.obj.cfg.prim_path
        if "env_.*/" in pat:
            suffix = pat.split("env_.*/", 1)[1]
        elif "{ENV_REGEX_NS}/" in pat:
            suffix = pat.split("{ENV_REGEX_NS}/", 1)[1]
        else:
            if hasattr(self.scene, "env_ns") and f"{self.scene.env_ns}/env_0/" in pat:
                suffix = pat.split(f"{self.scene.env_ns}/env_0/", 1)[1]
            elif "/World/envs/env_0/" in pat:
                suffix = pat.split("/World/envs/env_0/", 1)[1]
            elif pat.startswith("/World/"):
                suffix = pat.split("/World/", 1)[1]
            else:
                suffix = pat.lstrip("/")

        env_ns = getattr(self.scene, "env_ns", "/World/envs")
        prim_paths = [f"{env_ns}/env_{int(i)}/{suffix}" for i in env_ids]

        stage = stage_utils.get_current_stage()
        cache = bounds_utils.create_bbox_cache()

        aabb_min_list, aabb_max_list = [], []
        size_aabb_list, size_obb_list = [], []
        keepout_list = []

        for p in prim_paths:
            prim = stage.GetPrimAtPath(p)
            if not prim.IsValid():
                raise RuntimeError(f"Invalid prim path: {p}")
            try:
                bounds_utils.recompute_extents(prim, include_children=True)
            except Exception:
                pass

            aabb = bounds_utils.compute_aabb(cache, prim_path=p, include_children=True)
            aabb = np.asarray(aabb, dtype=np.float32)
            a_min = torch.tensor(aabb[:3], device=device)
            a_max = torch.tensor(aabb[3:], device=device)
            a_size = a_max - a_min

            _, _, half_extent = bounds_utils.compute_obb(cache, prim_path=p)
            size_obb = torch.tensor(2.0 * np.asarray(half_extent, dtype=np.float32), device=device)

            r_xy = float(0.5 * torch.sqrt(size_obb[0] ** 2 + size_obb[1] ** 2).item())

            aabb_min_list.append(a_min)
            aabb_max_list.append(a_max)
            size_aabb_list.append(a_size)
            size_obb_list.append(size_obb)
            keepout_list.append(r_xy)

        aabb_min = torch.stack(aabb_min_list, dim=0)
        aabb_max = torch.stack(aabb_max_list, dim=0)
        size_aabb = torch.stack(size_aabb_list, dim=0)
        size_obb = torch.stack(size_obb_list, dim=0)
        keepout_radius_xy = torch.tensor(keepout_list, device=device)

        return {
            "size_obb": size_obb,
            "size_aabb": size_aabb,
            "aabb_min": aabb_min,
            "aabb_max": aabb_max,
            "keepout_radius_xy": keepout_radius_xy,
        }

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.device
        time_out = (self.episode_length_buf >= self.max_episode_length - 1).to(device)

        pos = self.obj.data.root_pos_w
        target_xy = self._target_xy

        aabb = self._get_dims(None)
        aabb_min_z = aabb["aabb_min"][:, 2]
        lift_ok = (pos[:, 2] - aabb_min_z) >= float(getattr(self.cfg, "lift_height", 0.15))
        dist_xy = torch.linalg.norm(pos[:, :2] - target_xy, dim=-1)
        xy_ok = dist_xy <= float(getattr(self.cfg, "success_xy_threshold", 0.25))
        done_success = lift_ok & xy_ok
        time_out = time_out & (~done_success)
        
        # Update statistics
        completed_now = done_success | time_out
        new_mask = completed_now & (~self._counted_mask)
        new_succ = done_success & new_mask
        new_to = time_out & new_mask

        dt = float(self.cfg.sim.dt) * int(self.cfg.decimation)
        step_times = (self.episode_length_buf.to(torch.float32) + 1.0) * dt

        self.stat_success_count += int(new_succ.sum().item())
        self.stat_timeout_count += int(new_to.sum().item())
        if new_succ.any():
            self.stat_success_time_sum += float(step_times[new_succ].sum().item())
        if new_to.any():
            self.stat_timeout_time_sum += float(step_times[new_to].sum().item())
        self.stat_completed = self.stat_success_count + self.stat_timeout_count
        if self.stat_completed > 0:
            total_time = self.stat_success_time_sum + self.stat_timeout_time_sum
            self.stat_avg_time = total_time / self.stat_completed

        self._counted_mask |= completed_now
        
        return done_success, time_out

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

    def _apply_action(self):
        # Action application
        if self.use_roa:
            # Residual-on-Action: a_final = a_ref + roa_scale * (action_scale * a_res)
            a_ref = self.q_stand  # Reference standing pose
            a_res = self.roa_scale * (self.action_scale * self.actions)
            target = a_ref + a_res
            # Clamp to joint limits
            dof_lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
            dof_upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
            target = torch.clamp(target, dof_lower, dof_upper)
        else:
            # Original 
            target = self.action_offset + self.action_scale * self.actions
        
        self.robot.set_joint_position_target(target)

    def _get_observations(self) -> VecEnvObs:
        device = self.device
        q = self.robot.data.joint_pos
        qd = self.robot.data.joint_vel

        ref_name = getattr(self.cfg, "reference_body", None)
        names = getattr(self.robot.data, "body_names", self.robot.data.body_names)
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

        ex = torch.zeros_like(root_pos_w); ex[:, 0] = 1.0
        ez = torch.zeros_like(root_pos_w); ez[:, 2] = 1.0
        tangent = quat_apply(root_quat_w, ex)
        normal = quat_apply(root_quat_w, ez)
        root_rot_6d = torch.cat([tangent, normal], dim=-1)
        root_z = root_pos_w[:, 2:3]

        obj_pos_w = self.obj.data.root_pos_w
        obj_quat_w = self.obj.data.root_quat_w
        obj_center_rel = obj_pos_w - root_pos_w

        if not hasattr(self, "_cached_obj_size_obb") or self._cached_obj_size_obb.shape[0] != self.num_envs:
            self._cached_obj_size_obb = self._get_dims(None)["size_obb"].to(device)
        obj_size_obb = self._cached_obj_size_obb

        # assemble policy obs: [self, inter, goal_xy]
        self_part = torch.cat([q, qd, root_z, root_rot_6d, root_lin_w, root_ang_w], dim=-1)
        inter_part = torch.cat([obj_center_rel, obj_size_obb, obj_quat_w], dim=-1)
        goal_xy = (self._target_xy - obj_pos_w[:, :2])
        policy_obs = torch.cat([self_part, inter_part, goal_xy], dim=-1)

        obs = {"policy": torch.nan_to_num(policy_obs)}
        self._last_obs = {k: v.clone() for k, v in obs.items()}
        return obs



    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)
        self.actions.clamp_(-1.0, 1.0)

    def _get_rewards(self) -> torch.Tensor:
        device = self.device
        eps = 1e-6

        # ========= 超参数（可在 cfg 里覆盖） =========
        lift_req = float(getattr(self.cfg, "carry_lift_min", 0.20))          # 抬起阈值 [m]
        wrist_thresh = float(getattr(self.cfg, "wrist_surface_thresh", 0.10))# 手腕贴近阈值 [m]
        wrist_sigma = float(getattr(self.cfg, "wrist_sigma", 0.05))          # 手腕距离塑形尺度

        # Reward weights 
        w_lift   = float(getattr(self.cfg, "w_lift", 3.0))      # Increased for better lift shaping
        w_wrist  = float(getattr(self.cfg, "w_wrist", 4.0))     # Increased for contact awareness
        w_action = float(getattr(self.cfg, "w_action", 1.5e-3)) # Reduced for ROA compatibility
        w_qd     = float(getattr(self.cfg, "w_qd", 0.8e-4))     # Reduced for smoother motion
        w_limits = float(getattr(self.cfg, "w_limits", 1.5e-2)) 

        # Additional rewards
        w_motion_smooth = float(getattr(self.cfg, "w_motion_smooth", 1.0))   # Motion smoothness
        w_balance = float(getattr(self.cfg, "w_balance", 2.0))               # Balance maintenance
        w_progress = float(getattr(self.cfg, "w_progress", 1.5))             # Progress tracking

        bonus_success   = float(getattr(self.cfg, "bonus_success", 10.0))    # Increased success bonus
        penalty_timeout = float(getattr(self.cfg, "penalty_timeout", 0.5))   # Reduced timeout penalty
        step_time_pen   = float(getattr(self.cfg, "step_time_pen", 0.005))   # Reduced step penalty

        # ========= 目标（抬箱高度：相对初始高度） =========
        obj_pos_w  = self.obj.data.root_pos_w
        obj_quat_w = self.obj.data.root_quat_w
        obj_init_z = self._obj_init_pos[:, 2]
        lift = (obj_pos_w[:, 2] - obj_init_z).clamp_min(0.0)

        # lift reward: enhanced with progress tracking
        lift_progress = lift / (lift_req + 1e-6)
        r_lift = w_lift * (1.0 - torch.exp(-lift_progress))
        
        # progress reward: reward for making progress towards lift goal
        r_progress = w_progress * torch.clamp(lift_progress, 0.0, 1.0)

        # ========= 手腕到箱体表面的距离（OBB 近似） =========
        names = self.robot.data.body_names
        cfg = self.cfg

        def _find_idx(cands: list[str | None], substrs: list[str]) -> int:
            # 精确名优先
            for c in cands:
                if isinstance(c, str) and c in names:
                    return names.index(c)
            # 次选：子串匹配
            for i, n in enumerate(names):
                nlow = n.lower()
                if all(s in nlow for s in substrs):
                    return i
            # 兜底：第一个包含 wrist/hand 的
            for i, n in enumerate(names):
                nlow = n.lower()
                if ("wrist" in nlow) or ("hand" in nlow):
                    return i
            return 0  # 万不得已兜底

        li = _find_idx(
            [getattr(cfg, "left_wrist_body", None), "left_wrist", "L_Wrist", "LeftWrist", "LeftHand", "L_Hand"],
            ["left", "wrist"],
        )
        ri = _find_idx(
            [getattr(cfg, "right_wrist_body", None), "right_wrist", "R_Wrist", "RightWrist", "RightHand", "R_Hand"],
            ["right", "wrist"],
        )

        lw_pos = self.robot.data.body_link_pos_w[:, li]
        rw_pos = self.robot.data.body_link_pos_w[:, ri]

        # 取箱体 OBB 尺寸（半长宽高）
        if not hasattr(self, "_cached_obj_size_obb") or self._cached_obj_size_obb.shape[0] != self.num_envs:
            self._cached_obj_size_obb = self._get_dims(None)["size_obb"].to(device)
        half = 0.5 * self._cached_obj_size_obb

        # 把点转到箱体局部坐标：p_local = conj(q) * (p - t)
        quat_conj = obj_quat_w.clone()
        quat_conj[:, 1:] *= -1.0
        lw_local = quat_apply(quat_conj, lw_pos - obj_pos_w)
        rw_local = quat_apply(quat_conj, rw_pos - obj_pos_w)

        def _dist_to_obb_surface(p_local: torch.Tensor) -> torch.Tensor:
            # 与 OBB 表面的最小外距；在盒子内部则为 0
            q = torch.clamp(torch.abs(p_local) - half, min=0.0)
            return torch.linalg.norm(q, dim=-1)

        dl = _dist_to_obb_surface(lw_local)
        dr = _dist_to_obb_surface(rw_local)

        # wrist contact reward: enhanced contact awareness
        wrist_close = 0.5 * torch.exp(-dl / wrist_sigma) + 0.5 * torch.exp(-dr / wrist_sigma)
        r_wrist = w_wrist * wrist_close
        
        # balance reward: reward for maintaining balance during manipulation
        root_lin_vel = self.robot.data.root_link_lin_vel_w
        root_ang_vel = self.robot.data.root_link_ang_vel_w
        balance_penalty = torch.linalg.norm(root_lin_vel[:, :2], dim=-1) + 0.5 * torch.linalg.norm(root_ang_vel, dim=-1)
        r_balance = w_balance * torch.exp(-balance_penalty / 0.5)

        # ========= Regularization =========
        p_action = w_action * (self.actions ** 2).sum(dim=-1)
        qd = self.robot.data.joint_vel
        p_qd = w_qd * (qd ** 2).sum(dim=-1)

        # Joint limit penalty: softer for ROA
        lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        q = self.robot.data.joint_pos
        rel = (q - lower) / (upper - lower + eps)
        margin = torch.clamp(0.95 - torch.minimum(rel, 1 - rel), min=0.0)
        p_limits = w_limits * (margin ** 2).sum(dim=-1)
        
        # Motion smoothness reward
        if hasattr(self, '_prev_actions'):
            action_diff = torch.linalg.norm(self.actions - self._prev_actions, dim=-1)
            r_motion_smooth = w_motion_smooth * torch.exp(-action_diff / 0.1)
        else:
            r_motion_smooth = torch.zeros_like(lift)
        self._prev_actions = self.actions.clone()

        # ========= 最终帧成功判定与奖励 =========
        lift_ok = lift >= lift_req
        wrists_ok = (dl <= wrist_thresh) & (dr <= wrist_thresh)

        is_final = torch.zeros_like(lift_ok)
        if hasattr(self, "reset_terminated"):
            is_final = is_final | self.reset_terminated
        if hasattr(self, "reset_time_outs"):
            is_final = is_final | self.reset_time_outs
        is_final = is_final | (self.episode_length_buf >= self.max_episode_length - 1)

        carry_success_final = is_final & lift_ok & wrists_ok

        bonus = torch.where(
            carry_success_final, torch.full_like(lift, bonus_success), torch.zeros_like(lift)
        )

        # 仅在最终帧且未达成标准时施加超时惩罚（可关）
        if hasattr(self, "reset_time_outs"):
            bonus = bonus - penalty_timeout * (self.reset_time_outs & (~(lift_ok & wrists_ok))).float()

        # ========= HDMI priors: distillation + AMP + ProtoMotion =========
        from hoibench.hdmi_bridge import (
            collect_task_features,
            get_hdmi_distiller,
            get_amp_discriminator,
            get_protomotion_guidance,
        )

        if not hasattr(self, "_hdmi_distiller"):
            self._hdmi_distiller = get_hdmi_distiller("carrybox", device=self.device)
        if not hasattr(self, "_amp_discriminator"):
            self._amp_discriminator = get_amp_discriminator("carrybox", device=self.device)
        if not hasattr(self, "_protomotion_guidance"):
            self._protomotion_guidance = get_protomotion_guidance("carrybox", device=self.device)

        hdmi_features = collect_task_features(self, "carrybox")
        distill_reward, distill_stats = self._hdmi_distiller.compute_reward(hdmi_features, self.actions)
        amp_reward, amp_stats = self._amp_discriminator.compute_reward(hdmi_features)
        proto_reward, proto_stats = self._protomotion_guidance.compute_reward(hdmi_features)

        # ========= Reward composition =========
        base_reward = (
            r_lift
            + r_wrist
            + r_balance
            + r_progress
            + r_motion_smooth
            - p_action
            - p_qd
            - p_limits
            + bonus
            - step_time_pen
        )
        reward = torch.nan_to_num(
            base_reward + distill_reward + amp_reward + proto_reward, nan=0.0, posinf=0.0, neginf=0.0
        )

        # Reward logging
        self.extras["r_terms"] = {
            "lift": r_lift.mean().item(),
            "wrist": r_wrist.mean().item(),
            "balance": r_balance.mean().item(),
            "progress": r_progress.mean().item(),
            "motion_smooth": r_motion_smooth.mean().item(),
            "p_action": p_action.mean().item(),
            "p_qd": p_qd.mean().item(),
            "p_limits": p_limits.mean().item(),
            "dl_mean": dl.mean().item(),
            "dr_mean": dr.mean().item(),
            "lift_ok": lift_ok.float().mean().item(),
            "wrists_ok": wrists_ok.float().mean().item(),
            "success_final": carry_success_final.float().mean().item(),
            "bonus": bonus.mean().item(),
            "distill": distill_reward.mean().item(),
            "amp": amp_reward.mean().item(),
            "proto": proto_reward.mean().item(),
        }
        self.extras["distill_stats"] = distill_stats
        self.extras["amp_stats"] = amp_stats
        self.extras["proto_stats"] = proto_stats
        return reward
