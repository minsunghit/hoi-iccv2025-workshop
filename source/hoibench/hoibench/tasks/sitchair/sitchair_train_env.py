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
from .sitchair_cfg import SitchairEnvCfg


class SitchairEnv(HOIEnv):
    cfg: SitchairEnvCfg

    def __init__(self, cfg: SitchairEnvCfg, render_mode: str | None = None, **kwargs):
        self.env_spacing = cfg.scene.env_spacing
        self.env_sample_len = self.env_spacing - 2

        super().__init__(cfg, render_mode, **kwargs)

        ndof = self.robot.data.joint_pos.shape[1]
        base_self_dim = 2 * ndof + 1 + 6 + 3 + 3   # q, qd, root_z, root_rot6d, root_lin, root_ang
        inter_dim = 10                              # obj_center_rel(3)+size_obb(3)+obj_quat(4)
        goal_dim = 2
        obs_dim = base_self_dim + inter_dim + goal_dim


        self.cfg.action_space = ndof
        self.cfg.observation_space = obs_dim
        self._configure_gym_env_spaces()

        # action scale/offset
        dof_lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        dof_upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        self.action_offset = 0.5 * (dof_upper + dof_lower)
        self.action_scale = (dof_upper - dof_lower).clamp_min(1e-6)
        
        # Action handling
        self.use_roa = bool(getattr(self.cfg, "use_roa", True))
        self.roa_scale = float(getattr(self.cfg, "roa_scale", 0.25))
        self.q_stand = self.robot.data.default_joint_pos[0].clone().repeat(self.num_envs, 1)



                                                    
        self._prev_xy_dist = torch.full((self.num_envs,), -1.0, device=self.device)

        self._sit_thr_z = self.cfg.sit_success_z
        self._sit_thr_xy = self.cfg.sit_success_xy
        self._sit_vel_thr = self.cfg.sit_success_vel
                                              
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

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

                                                      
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
        obj_r_all = obj_info["keepout_radius_xy"]  # (N,)

                    
        root_state = self.robot.data.default_root_state[env_ids].clone()  # (N,13)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = self.robot.data.default_joint_vel[env_ids].clone()
        obj_state = self.obj.data.default_root_state[env_ids].clone()     # (N,13)
        ground_clearance = 1e-3
        obj_state[:, 2] =obj_state[:, 2] - obj_info["aabb_min"][:, 2] + ground_clearance

        origins = self.scene.env_origins[env_ids]  # (N,3)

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

            world_z = cz + root_state[i, 2].item()
            root_state[i, 0] = robot_xy[i, 0]
            root_state[i, 1] = robot_xy[i, 1]
            root_state[i, 2] = world_z

            obj_world_z = cz + obj_state[i, 2].item()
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

                                     
         
        self._prev_xy_dist[env_ids] = -1.0                  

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
                suffix = pat
        env_ns = getattr(self.scene, "env_ns", "/World/envs")
        prim_paths = [f"{env_ns}/env_{int(i)}/{suffix.lstrip('/')}" for i in env_ids]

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

                                       
        thr_z = float(self._sit_thr_z)                   



                      
        names = self.robot.data.body_names
        cand = self.cfg.contact_body
        self._contact_index = names.index(cand)
        contact_pos = self.robot.data.body_link_pos_w[:, self._contact_index]      # (N, 3)
        contact_lin = self.robot.data.body_link_lin_vel_w[:, self._contact_index]  # (N, 3)


        if hasattr(self.cfg, "seat_height"):
            seat_z = torch.as_tensor(self.cfg.seat_height, device=device).expand_as(contact_pos[:, 2])
        else:
            dims = self._get_dims()["size_aabb"][:, 2].to(device)
            self._obj_half_height_z = 0.5 * dims
            seat_z = self.obj.data.root_pos_w[:, 2] + self._obj_half_height_z

        vertical_gap = (contact_pos[:, 2] - seat_z).abs()                         

        obj_pos_w = self.obj.data.root_pos_w
        dist_xy = torch.linalg.norm((obj_pos_w - contact_pos)[:, :2], dim=-1)
        slow_enough = contact_lin.norm(dim=-1) < self._sit_vel_thr
        done_success = (vertical_gap < thr_z) & (dist_xy < self._sit_thr_xy) & slow_enough

        time_out = time_out & (~done_success)

                               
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
            # Original absolute action mode
            target = self.action_offset + self.action_scale * self.actions
        
        self.robot.set_joint_position_target(target)

                              
    def _get_observations(self) -> VecEnvObs:
        device = self.device
        ndof = self.robot.data.joint_pos.shape[1]
        q = self.robot.data.joint_pos
        qd = self.robot.data.joint_vel

                                                                   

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

        self_part = torch.cat([q, qd, root_z, root_rot_6d, root_lin_w, root_ang_w], dim=-1)
        inter_part = torch.cat([obj_center_rel, obj_size_obb, obj_quat_w], dim=-1)
        goal_part = obj_center_rel[:, :2]
        policy_obs = torch.cat([self_part, inter_part, goal_part], dim=-1)

        obs = {"policy": torch.nan_to_num(policy_obs)}
                             
        # self._last_obs = {k: v.clone() for k, v in obs.items()}
        return obs

                                   
    def _pre_physics_step(self, actions: torch.Tensor):
                    
        self.actions = actions
                                
        self.actions = torch.nan_to_num(self.actions, nan=0.0, posinf=0.0, neginf=0.0)
        self.actions.clamp_(-1.0, 1.0)


                       
    def _get_rewards(self) -> torch.Tensor:
        import torch
        import torch.nn.functional as F
        from isaaclab.utils.math import quat_apply

        device = self.device
        eps = 1e-6

        # =========================
        # Weights & constants
        # =========================
        w_inseat      = 5.0     # Increased for better seat awareness
        w_height_win  = 5.0     # Increased for height tracking
        w_hold        = 35.0    # Increased for stability
        w_center      = 2.5     # Increased for centering
        w_stable      = 1.5     # Increased for stability

        w_action      = 1.5e-3  # Reduced for ROA compatibility
        w_qd          = 0.8e-4  # Reduced for smoother motion
        w_limits      = 1.5e-2  # Reduced for ROA

        bonus_success   = 60.0  # Increased success bonus
        penalty_timeout = 0.5   # Reduced timeout penalty
        step_time_pen   = 0.005 # Reduced step penalty
        
        # Additional rewards
        w_sit_smooth = 1.5     # Sitting motion smoothness
        w_balance = 1.2        # Balance maintenance

        hold_required = 0.3     # [s] 需要保持的最短时间
        height_span  = 0.27     # [m] 允许的高度窗口宽度（H ~ H+0.27）
        slow_v_thr    = float(getattr(self, "_sit_vel_thr", 0.3))  # 速度阈值，fallback 0.3 m/s

        # =========================
        # States (根/参考体, 物体, 骨盆)
        # =========================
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

        obj_pos_w  = self.obj.data.root_pos_w         # (N,3)
        obj_quat_w = self.obj.data.root_quat_w        # (N,4)

        pelvis_idx = self.robot.data.body_names.index(self.cfg.contact_body)  # 这里假设为骨盆
        pelvis_pos = self.robot.data.body_link_pos_w[:, pelvis_idx]           # (N,3)
        pelvis_lin = self.robot.data.body_link_lin_vel_w[:, pelvis_idx]       # (N,3)

        # =========================
        # Seat height (H)
        # =========================
        if hasattr(self.cfg, "seat_height"):
            seat_z = torch.as_tensor(self.cfg.seat_height, device=device).expand_as(pelvis_pos[:, 2])
        else:
            # 从物体 AABB 推 seat 高度（物体中心 + 半高）
            if not hasattr(self, "_obj_half_height_z"):
                dims = self._get_dims(None)["size_aabb"][:, 2].to(device)
                self._obj_half_height_z = 0.5 * dims
            seat_z = self.obj.data.root_pos_w[:, 2] + self._obj_half_height_z

        # =========================
        # 座面平面 XY 区域判定（基于物体 OBB）
        # =========================
        if not hasattr(self, "_cached_obj_size_obb") or self._cached_obj_size_obb.shape[0] != self.num_envs:
            self._cached_obj_size_obb = self._get_dims(None)["size_obb"].to(device)  # (N,3)
        size_obb = self._cached_obj_size_obb
        half_xy = 0.5 * size_obb[:, :2]  # (N,2)

        # 把骨盆位置变换到物体局部坐标（便于用 OBB 判定）
        def quat_conj(q: torch.Tensor) -> torch.Tensor:
            # q: (N,4) [w, x, y, z]
            return torch.stack([q[:, 0], -q[:, 1], -q[:, 2], -q[:, 3]], dim=-1)

        rel_pelvis_w = pelvis_pos - obj_pos_w                  # (N,3)
        rel_pelvis_o = quat_apply(quat_conj(obj_quat_w), rel_pelvis_w)  # 物体系 (N,3)
        rel_xy = rel_pelvis_o[:, :2].abs()                     # 顶视 XY 距离中心的绝对值

        # 在 OBB XY 投影内：|x| <= hx 且 |y| <= hy
        within_xy = (rel_xy[:, 0] <= half_xy[:, 0]) & (rel_xy[:, 1] <= half_xy[:, 1])

        # “越界量”用于打造平滑奖励（在框内奖励接近 1，框外按外溢距离指数衰减）
        overflow_xy = torch.clamp(rel_xy - half_xy, min=0.0)           # (N,2) 负数截断
        d_out = torch.linalg.norm(overflow_xy, dim=-1)                 # (N,)
        r_inseat = w_inseat * torch.exp(-d_out / (0.15 + eps))

        # =========================
        # 高度窗口 [H, H+0.27] 判定（平滑奖励）
        # =========================
        dz = pelvis_pos[:, 2] - seat_z
        below = torch.clamp(-dz, min=0.0)                  # 在 H 以下的外溢
        above = torch.clamp(dz - height_span, min=0.0)     # 超出 H+0.27 的外溢
        z_overflow = below + above
        r_height = w_height_win * torch.exp(-z_overflow / (0.10 + eps))
        within_height = (dz >= 0.0) & (dz <= height_span)

        # =========================
        # 姿态保持（≥ 0.3 s）
        # 需要：在座面内 + 高度在窗内 + 足够慢
        # =========================
        slow_enough = pelvis_lin.norm(dim=-1) < slow_v_thr
        pose_ok = within_xy & within_height & slow_enough

        # 维护每个 env 的保持时长（秒）
        if (not hasattr(self, "_sit_hold_time")) or (self._sit_hold_time.shape[0] != self.num_envs):
            self._sit_hold_time = torch.zeros(self.num_envs, device=device)

        self._sit_hold_time = torch.where(
            pose_ok, self._sit_hold_time + self.physics_dt, torch.zeros_like(self._sit_hold_time)
        )
        hold_frac = torch.clamp(self._sit_hold_time / hold_required, max=1.0)
        r_hold = w_hold * hold_frac

        # =========================
        # 额外 shaping：靠近座面中心（XY），稳定性（近座面更关注）
        # =========================
        center_dist = torch.linalg.norm(rel_pelvis_o[:, :2], dim=-1)
        r_center = w_center * torch.exp(-center_dist / (0.30 + eps))

        near_mask = (dz.abs() < 0.15).float()
        r_stable = w_stable * near_mask * (
            1.0 / (1.0 + root_lin_w.norm(dim=-1)) + 1.0 / (1.0 + root_ang_w.norm(dim=-1))
        )

        # =========================
        # 惩罚：动作、关节速度、贴限
        # =========================
        p_action = w_action * (self.actions ** 2).sum(dim=-1)
        qd = self.robot.data.joint_vel
        p_qd = w_qd * (qd ** 2).sum(dim=-1)

        lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        q     = self.robot.data.joint_pos
        rel   = (q - lower) / (upper - lower + eps)
        margin = torch.clamp(0.95 - torch.minimum(rel, 1 - rel), min=0.0)
        p_limits = w_limits * (margin ** 2).sum(dim=-1)

        # =========================
        # 终止/超时奖励（若使用 reset_terminated / reset_time_outs）
        # =========================
        bonus = torch.zeros_like(r_hold)
        if hasattr(self, "reset_terminated"):
            bonus = bonus + bonus_success * self.reset_terminated.float()
        if hasattr(self, "reset_time_outs"):
            bonus = bonus - penalty_timeout * self.reset_time_outs.float()

        step_pen = step_time_pen * torch.ones_like(r_hold)

        # Sitting motion smoothness reward
        if hasattr(self, '_prev_root_pos'):
            root_vel = torch.linalg.norm(root_pos_w - self._prev_root_pos, dim=-1)
            r_sit_smooth = w_sit_smooth * torch.exp(-root_vel / 0.05)
        else:
            r_sit_smooth = torch.zeros_like(r_hold)
        self._prev_root_pos = root_pos_w.clone()

        # Balance maintenance reward
        root_lin_vel = self.robot.data.root_link_lin_vel_w
        root_ang_vel = self.robot.data.root_link_ang_vel_w
        balance_penalty = torch.linalg.norm(root_lin_vel[:, :2], dim=-1) + 0.5 * torch.linalg.norm(root_ang_vel, dim=-1)
        r_balance = w_balance * torch.exp(-balance_penalty / 0.3)

        # =========================
        # HDMI priors: distillation + AMP + ProtoMotion
        # =========================
        from hoibench.hdmi_bridge import (
            collect_task_features,
            get_hdmi_distiller,
            get_amp_discriminator,
            get_protomotion_guidance,
        )

        if not hasattr(self, "_hdmi_distiller"):
            self._hdmi_distiller = get_hdmi_distiller("sitchair", device=self.device)
        if not hasattr(self, "_amp_discriminator"):
            self._amp_discriminator = get_amp_discriminator("sitchair", device=self.device)
        if not hasattr(self, "_protomotion_guidance"):
            self._protomotion_guidance = get_protomotion_guidance("sitchair", device=self.device)

        hdmi_features = collect_task_features(self, "sitchair")
        distill_reward, distill_stats = self._hdmi_distiller.compute_reward(hdmi_features, self.actions)
        amp_reward, amp_stats = self._amp_discriminator.compute_reward(hdmi_features)
        proto_reward, proto_stats = self._protomotion_guidance.compute_reward(hdmi_features)

        # =========================
        # Adds-up
        # =========================
        base_reward = (
            r_inseat
            + r_height
            + r_hold
            + r_center
            + r_stable
            + r_sit_smooth
            + r_balance
            - p_action
            - p_qd
            - p_limits
            + bonus
            - step_pen
        )
        reward = torch.nan_to_num(
            base_reward + distill_reward + amp_reward + proto_reward, nan=0.0, posinf=0.0, neginf=0.0
        )

        # 记录 extras 便于监控
        self.extras["r_terms"] = {
            "inseat":      r_inseat.mean().item(),
            "height_win":  r_height.mean().item(),
            "hold":        r_hold.mean().item(),
            "center":      r_center.mean().item(),
            "stable":      r_stable.mean().item(),
            "p_action":    p_action.mean().item(),
            "p_qd":        p_qd.mean().item(),
            "p_limits":    p_limits.mean().item(),
            "bonus":       bonus.mean().item(),
            "hold_time":   self._sit_hold_time.mean().item(),
            "within_xy%":  within_xy.float().mean().item(),
            "within_h%":   within_height.float().mean().item(),
            "pose_ok%":    pose_ok.float().mean().item(),
            "distill":     distill_reward.mean().item(),
            "amp":         amp_reward.mean().item(),
            "proto":       proto_reward.mean().item(),
        }
        self.extras["distill_stats"] = distill_stats
        self.extras["amp_stats"] = amp_stats
        self.extras["proto_stats"] = proto_stats
        return reward
