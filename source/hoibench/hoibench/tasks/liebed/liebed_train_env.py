# Copyright (c) 2022-2025
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations
import torch
import torch.nn.functional as F
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import quat_apply, quat_mul, quat_from_angle_axis
from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn
from collections.abc import Sequence
from math import pi

from .base import HOIEnv
from .liebed_cfg import LiebedEnvCfg


class LiebedEnv(HOIEnv):
    cfg: LiebedEnvCfg

    def __init__(self, cfg: LiebedEnvCfg, render_mode: str | None = None, **kwargs):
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
        
        # action handling
        self.use_roa = bool(getattr(self.cfg, "use_roa", True))
        self.roa_scale = float(getattr(self.cfg, "roa_scale", 0.25))
        self.q_stand = self.robot.data.default_joint_pos[0].clone().repeat(self.num_envs, 1)

        self._dof_lower = dof_lower
        self._dof_upper = dof_upper

        self.surface_distance_threshold = 0.02
        self.surface_distance_xy = 0.02                    
                
        self._prev_xy_dist = torch.full((self.num_envs,), -1.0, device=self.device)

        self.reset_joint_pos_noise = 0.02      # rad
        self.reset_joint_vel_noise = 0.5       # rad/s
        self.reset_root_linvel_noise = 0.1     # m/s
        self.reset_root_angvel_noise = 0.4     # rad/s

                                              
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

        # === 场景/采样参数 ===
        half_x = half_y = 0.5 * float(self.env_sample_len)   # env 内可采样边界
        robot_r = 1.0
        max_trials = 1000
        yaw_range = pi

        # === 计算对象尺寸（用来设置 keepout 半径）===
        obj_info = self._get_dims(env_ids)
        obj_r_all = obj_info["keepout_radius_xy"]        # (N,)

        # === 取默认状态（每个 env 一行）===
        root_state = self.robot.data.default_root_state[env_ids].clone()  # (N, 13)
        joint_pos  = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel  = self.robot.data.default_joint_vel[env_ids].clone()
        obj_state  = self.obj.data.default_root_state[env_ids].clone()    # (N, 13)

        # 对象落地（aabb 对齐地面/床面）
        ground_clearance = 1e-3
        obj_state[:, 2] = obj_state[:, 2] - obj_info["aabb_min"][:, 2] + ground_clearance

        # 每个 env 的世界原点（克隆时的平移）
        origins = self.scene.env_origins[env_ids]  # (N, 3)

        # 采样容器
        N = len(env_ids)
        robot_xy = torch.zeros((N, 2), device=device)
        obj_xy   = torch.zeros((N, 2), device=device)
        obj_yaw  = torch.zeros((N,), device=device)
        use_default_quat = torch.zeros((N,), dtype=torch.bool, device=device)

        def _sample_xy(cx: float, cy: float, r_keepout: float):
            x_lo, x_hi = cx - (half_x - r_keepout), cx + (half_x - r_keepout)
            y_lo, y_hi = cy - (half_y - r_keepout), cy + (half_y - r_keepout)
            if x_hi < x_lo or y_hi < y_lo:
                return cx, cy
            rx = torch.empty((), device=device).uniform_(x_lo, x_hi).item()
            ry = torch.empty((), device=device).uniform_(y_lo, y_hi).item()
            return rx, ry

        # === 逐 env 采样 (x,y) 并组合成 world 位姿 ===
        for i in range(N):
            cx, cy, cz = origins[i].tolist()
            r_obj = float(obj_r_all[i].item())

            placed = False
            for _ in range(max_trials):
                rx, ry = _sample_xy(cx, cy, robot_r)
                ox, oy = _sample_xy(cx, cy, r_obj)
                if ((rx - ox) ** 2 + (ry - oy) ** 2) >= (robot_r + r_obj) ** 2:
                    robot_xy[i, 0], robot_xy[i, 1] = rx, ry
                    obj_xy[i, 0],   obj_xy[i, 1]   = ox, oy
                    obj_yaw[i] = torch.empty((), device=device).uniform_(-yaw_range, yaw_range)
                    placed = True
                    break

            if not placed:
                # 回退：用默认相对位移加上 origin
                robot_xy[i, 0] = cx + float(root_state[i, 0].item())
                robot_xy[i, 1] = cy + float(root_state[i, 1].item())
                obj_xy[i, 0]   = cx + float(obj_state[i, 0].item())
                obj_xy[i, 1]   = cy + float(obj_state[i, 1].item())
                obj_yaw[i] = 0.0
                use_default_quat[i] = True

            # 写回 world Z（origin 的 z 偏移 + 默认 z）
            world_z = cz + root_state[i, 2].item()
            root_state[i, 0] = robot_xy[i, 0]
            root_state[i, 1] = robot_xy[i, 1]
            root_state[i, 2] = world_z

            obj_world_z = cz + obj_state[i, 2].item()
            obj_state[i, 0] = obj_xy[i, 0]
            obj_state[i, 1] = obj_xy[i, 1]
            obj_state[i, 2] = obj_world_z

        # === 把根位姿/速度、关节状态写回到每个 env（注意 env_ids 对齐）===
        self.robot.write_root_link_pose_to_sim(root_state[:, :7], env_ids)       # (N,7) + env_ids
        self.robot.write_root_com_velocity_to_sim(root_state[:, 7:], env_ids)    # (N,6) + env_ids
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)  # 全 DOF，(N, dof)

        # === 设置对象朝向（每个 env 一个 yaw），并写回 ===
        cos, sin = torch.cos(0.5 * obj_yaw), torch.sin(0.5 * obj_yaw)
        obj_quat_rand = torch.stack([cos, torch.zeros_like(cos), torch.zeros_like(cos), sin], dim=-1)  # (w,x,y,z)
        obj_quat_default = obj_state[:, 3:7]
        obj_quat = torch.where(use_default_quat.unsqueeze(-1), obj_quat_default, obj_quat_rand)
        obj_root_pose = torch.cat([obj_state[:, :3], obj_quat], dim=-1)  # (N,7)
        self.obj.write_root_pose_to_sim(obj_root_pose, env_ids)

        # 刷新内部缓存
        self.robot.reset(env_ids)
        self.obj.reset(env_ids)

        # 轨迹度量缓存清零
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

                                        
        thr = self.surface_distance_threshold
        thr_xy = self.surface_distance_xy

                      
        names = self.robot.data.body_names
        cand = self.cfg.contact_body
        self._contact_index = names.index(cand)
        contact_pos = self.robot.data.body_link_pos_w[:, self._contact_index]  # (N, 3)

                                                       
        height_val = getattr(self.cfg, "bed_height", getattr(self.cfg, "seat_height", None))  # [MOD]
        if height_val is not None:  # [MOD]
            seat_z = torch.as_tensor(height_val, device=device).expand_as(contact_pos[:, 2])   # [MOD]
        else:
            if not hasattr(self, "_obj_half_height_z"):
                dims = self._get_dims(None)["size_aabb"][:, 2].to(device)
                self._obj_half_height_z = 0.5 * dims
            seat_z = self.obj.data.root_pos_w[:, 2] + self._obj_half_height_z

        vertical_gap = (contact_pos[:, 2] - seat_z).abs()

                                          
        root_pos = self.robot.data.root_link_pos_w
        root_quat = self.robot.data.root_link_quat_w

        # speed data
        # root_lin_w = self.robot.data.root_link_lin_vel_w   
        # root_ang_w = self.robot.data.root_link_ang_vel_w 

        ex = torch.zeros_like(root_pos); ex[:, 0] = 1.0
        ez = torch.zeros_like(root_pos); ez[:, 2] = 1.0
        normal = quat_apply(root_quat, ez)               
        world_up = torch.zeros_like(root_pos); world_up[:, 2] = 1.0
        cos_flat = F.cosine_similarity(normal, world_up, dim=-1)
        flat_cos_threshold = float(getattr(self.cfg, "flat_cos_threshold", 0.95))  # [MOD]
        flat_ok = cos_flat > flat_cos_threshold  # [MOD]

        obj_pos_w = self.obj.data.root_pos_w
        dist_xy = torch.linalg.norm((obj_pos_w - contact_pos)[:, :2], dim=-1)

                         
        done_success = (vertical_gap < thr) & flat_ok  & ( dist_xy < thr_xy)# [MOD]
        # slow_enough = root_lin_w.norm(dim=-1) < 0.2   # speed threshold
        # done_success = (vertical_gap < 0.05) & (dist_xy < 0.35) & slow_enough & flat_ok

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
            target = torch.max(torch.min(target, self._dof_upper), self._dof_lower)
        else:
            # Original absolute action mode
            target = self.action_offset + self.action_scale * self.actions
            # Clamp to joint limits
            target = torch.max(torch.min(target, self._dof_upper), self._dof_lower)
        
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

                                 
        if isinstance(self.cfg.observation_space, int):
            assert policy_obs.shape[1] == self.cfg.observation_space,\
                f"Obs length mismatch: got {policy_obs.shape[1]}, expect {self.cfg.observation_space}"

        obs = {"policy": torch.nan_to_num(policy_obs)}

        return obs

                      
    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = actions
        self.actions = torch.nan_to_num(self.actions, nan=0.0, posinf=0.0, neginf=0.0)
        self.actions.clamp_(-1.0, 1.0)

        # exponential smoothing and delta tracking
        if not hasattr(self, "_prev_actions"):
            ndof_local = self.actions.shape[-1]
            self._prev_actions = torch.zeros((self.num_envs, ndof_local), device=self.device)
            self._last_delta_actions = torch.zeros((self.num_envs, ndof_local), device=self.device)
        alpha = float(getattr(self, "action_smooth_alpha", 0.3))
        self.actions_filtered = alpha * self._prev_actions + (1.0 - alpha) * self.actions
        self._last_delta_actions = self.actions - self._prev_actions
        self._prev_actions = self.actions_filtered.detach()

                  
    def _get_rewards(self) -> torch.Tensor:
        device = self.device
        eps = 1e-6

        # ---------- Weights ----------
        w_progress      = 2.5  # Increased for better progress tracking
        w_align_xy      = 2.0  # Increased for alignment
        w_height        = 2.5  # Increased for height tracking
        w_heading       = 0.8  # Increased for heading
        w_stable        = 0.8  # Increased for stability
        w_goal_xy       = 1200.0  # Increased for goal tracking
        w_pelvis_xy     = 1.5  # Increased for pelvis tracking
        w_flat          = 1.2  # Increased for flatness

        # Surface rewards
        w_inside_xy     = 2.5      # Increased for surface awareness
        w_on_surface    = 2.5      # Increased for surface contact
        w_head_window   = 2.5      # Increased for head positioning
        bonus_hold_hit  = 8.0      # Increased success bonus
        w_hold_progress = 2.0      # Increased for stability

        # Regularizers (adjusted for ROA)
        w_action        = 1.5e-3  # Reduced for ROA compatibility
        w_qd            = 0.8e-4  # Reduced for smoother motion
        w_limits        = 1.5e-2  # Reduced for ROA
        w_daction       = 0.8e-3  # Reduced for smoother actions
        
        # Additional rewards
        w_lie_smooth = 1.2  # Lying motion smoothness
        w_comfort = 1.0     # Comfort awareness

        bonus_success   = 10.0
        penalty_timeout = 1.0
        step_time_pen   = 0.01

        # ---------- 缓存/索引 ----------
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

        obj_pos_w = self.obj.data.root_pos_w
        obj_quat_w = self.obj.data.root_quat_w

        # 床面尺寸（OBB 尺寸缓存）
        if not hasattr(self, "_cached_obj_size_obb") or self._cached_obj_size_obb.shape[0] != self.num_envs:
            self._cached_obj_size_obb = self._get_dims(None)["size_obb"].to(device)
        obj_size_obb = self._cached_obj_size_obb
        half_x = 0.5 * obj_size_obb[:, 0]
        half_y = 0.5 * obj_size_obb[:, 1]

        # 床面高度 H（bed height）
        height_val = getattr(self.cfg, "bed_height", getattr(self.cfg, "seat_height", None))
        if height_val is not None:
            seat_z = torch.as_tensor(height_val, device=device).expand_as(obj_pos_w[:, 2])
        else:
            if not hasattr(self, "_obj_half_height_z"):
                dims = self._get_dims(None)["size_aabb"][:, 2].to(device)
                self._obj_half_height_z = 0.5 * dims
            seat_z = self.obj.data.root_pos_w[:, 2] + self._obj_half_height_z  # H

        # ---------- 找关键连杆：骨盆、左右踝、头 ----------
        if not hasattr(self, "_liebed_idx_cache"):
            nl = [n.lower() for n in names]
            def find_any(cands):
                for c in cands:
                    for i, n in enumerate(nl):
                        if c in n:
                            return i
                return None

            pelvis_idx = names.index(self.cfg.contact_body) if self.cfg.contact_body in names else find_any(["pelvis", "hip"])
            head_idx   = find_any(["head"])
            lankle_idx = find_any(["l_ankle", "left_ankle", "ankle_l", "l_foot", "left_foot", "foot_l"])
            rankle_idx = find_any(["r_ankle", "right_ankle", "ankle_r", "r_foot", "right_foot", "foot_r"])

            # 容错：若未找到，退化到 pelvis 索引以避免崩溃（奖励会偏弱但可训练）
            if pelvis_idx is None: pelvis_idx = 0
            if head_idx   is None: head_idx   = pelvis_idx
            if lankle_idx is None: lankle_idx = pelvis_idx
            if rankle_idx is None: rankle_idx = pelvis_idx

            self._liebed_idx_cache = {
                "pelvis": pelvis_idx,
                "head": head_idx,
                "lankle": lankle_idx,
                "rankle": rankle_idx,
            }

        idx = self._liebed_idx_cache
        body_pos = self.robot.data.body_link_pos_w
        pelvis_pos = body_pos[:, idx["pelvis"]]
        head_pos   = body_pos[:, idx["head"]]
        la_pos     = body_pos[:, idx["lankle"]]
        ra_pos     = body_pos[:, idx["rankle"]]

        # ---------- 原有到目标中心/朝向等 ----------
        to_obj_root   = obj_pos_w - root_pos_w
        diff_xy       = to_obj_root[:, :2]
        dist_xy       = torch.linalg.norm(diff_xy, dim=-1)
        goal_xy       = diff_xy
        dist_goal     = torch.linalg.norm(goal_xy, dim=-1)

        ex = torch.zeros_like(root_pos_w); ex[:, 0] = 1.0
        tangent = quat_apply(root_quat_w, ex)
        to_obj_dir = F.normalize(diff_xy, dim=-1)
        heading_xy = F.normalize(tangent[:, :2], dim=-1)
        cos_heading = (heading_xy * to_obj_dir).sum(-1).clamp(-1.0, 1.0)

        # ---------- 原有塑形项 ----------
        prev = torch.where(getattr(self, "_prev_xy_dist", torch.full_like(dist_xy, -1.0)) < 0.0,
                        dist_xy.detach(), getattr(self, "_prev_xy_dist", torch.zeros_like(dist_xy)))
        r_progress   = w_progress * (prev - dist_xy)
        self._prev_xy_dist = dist_xy.detach()

        sigma_xy     = 0.30
        sigma_zshape = 0.20
        # 用 pelvis 的 z 与床面差的软塑形（与硬约束并存，不冲突）
        gap_z_pelvis = (pelvis_pos[:, 2] - seat_z).abs()
        r_align_xy   = w_align_xy * torch.exp(-dist_xy / (sigma_xy + eps))
        r_height     = w_height   * torch.exp(-gap_z_pelvis / (sigma_zshape + eps))
        r_heading    = w_heading  * (0.5 * (cos_heading + 1.0))

        # 骨盆 xy 对齐
        pelvis_diff_xy = (obj_pos_w - pelvis_pos)[:, :2]
        pelvis_dist_xy = torch.linalg.norm(pelvis_diff_xy, dim=-1)
        r_pelvis_xy = w_pelvis_xy * torch.exp(-pelvis_dist_xy / (0.25 + eps))

        # 姿态平躺
        ez_local = torch.zeros_like(root_pos_w); ez_local[:, 2] = 1.0
        normal = quat_apply(root_quat_w, ez_local)
        world_up = torch.zeros_like(root_pos_w); world_up[:, 2] = 1.0
        cos_flat = F.cosine_similarity(normal, world_up, dim=-1)
        flat_thr = float(getattr(self.cfg, "flat_cos_threshold", 0.95))
        flat_scaled = ((cos_flat - flat_thr) / (1.0 - flat_thr + eps)).clamp(min=0.0, max=1.0)
        r_flat = w_flat * flat_scaled

        # 稳定性（靠近床面时鼓励速度小）
        near_mask = (gap_z_pelvis < 0.15).float()
        r_stable = w_stable * near_mask * (
            1.0 / (1.0 + root_lin_w.norm(dim=-1)) + 1.0 / (1.0 + root_ang_w.norm(dim=-1))
        )

        # ---------- 新增：标准约束塑形 ----------
        # 1) bird’s-eye view 范围（给 2cm 边界余量，避免数值抖动导致误判在边缘外）
        edge_margin = 0.02
        def inside_xy(p):
            dx = (p[:, 0] - obj_pos_w[:, 0]).abs()
            dy = (p[:, 1] - obj_pos_w[:, 1]).abs()
            return (dx <= (half_x - edge_margin)) & (dy <= (half_y - edge_margin))

        inside_pelvis = inside_xy(pelvis_pos)
        inside_la     = inside_xy(la_pos)
        inside_ra     = inside_xy(ra_pos)
        inside_head   = inside_xy(head_pos)
        inside_stack  = torch.stack([inside_pelvis, inside_la, inside_ra, inside_head], dim=-1).float()
        r_inside = w_inside_xy * inside_stack.mean(dim=-1)

        # 2) 在床面上（骨盆与双踝）：|z - H| < 2cm
        thr_surface = float(getattr(self, "surface_distance_threshold", 0.02))
        on_pelvis   = (pelvis_pos[:, 2] - seat_z).abs() < thr_surface
        on_la       = (la_pos[:, 2]     - seat_z).abs() < thr_surface
        on_ra       = (ra_pos[:, 2]     - seat_z).abs() < thr_surface
        on_stack    = torch.stack([on_pelvis, on_la, on_ra], dim=-1).float()
        r_surface   = w_on_surface * on_stack.mean(dim=-1)

        # 3) 头部高度窗口：H ≤ z_head ≤ H + 0.4
        head_low_ok  = head_pos[:, 2] >= seat_z
        head_high_ok = head_pos[:, 2] <= (seat_z + 0.4)
        head_win     = (head_low_ok & head_high_ok).float()
        r_head       = w_head_window * head_win

        # 4) 连续保持 ≥ 0.3 s
        if not hasattr(self, "_stay_counter"):
            self._stay_counter = torch.zeros((self.num_envs,), device=device)
        if not hasattr(self, "_hold_steps_req"):
            step_dt = float(self.physics_dt) * int(getattr(self.cfg, "decimation", 1))
            steps = max(1, int(round(0.3 / max(step_dt, 1e-6))))
            self._hold_steps_req = steps

        # 环境已 reset 的清零
        if hasattr(self, "reset_buf"):
            self._stay_counter = torch.where(self.reset_buf, torch.zeros_like(self._stay_counter), self._stay_counter)

        # 同时满足“XY 内 + 骨盆/踝在表面 + 头在窗口”
        frame_ok = (inside_pelvis & inside_la & inside_ra & inside_head & on_pelvis & on_la & on_ra & (head_win > 0))
        self._stay_counter = torch.where(frame_ok, self._stay_counter + 1.0, torch.zeros_like(self._stay_counter))
        hold_progress = (self._stay_counter / float(self._hold_steps_req)).clamp(0.0, 1.0)
        hold_hit = self._stay_counter >= self._hold_steps_req
        r_hold = w_hold_progress * hold_progress + bonus_hold_hit * hold_hit.float()

        # ---------- 动作/边界惩罚 ----------
        p_action = w_action * (self.actions ** 2).sum(dim=-1)
        qd = self.robot.data.joint_vel
        p_qd = w_qd * (qd ** 2).sum(dim=-1)
        if hasattr(self, "_last_delta_actions"):
            p_daction = w_daction * (self._last_delta_actions ** 2).sum(dim=-1)
        else:
            p_daction = torch.zeros_like(p_qd)

        lower = self.robot.data.soft_joint_pos_limits[0, :, 0]
        upper = self.robot.data.soft_joint_pos_limits[0, :, 1]
        q     = self.robot.data.joint_pos
        rel   = (q - lower) / (upper - lower + eps)
        margin = torch.clamp(0.95 - torch.minimum(rel, 1 - rel), min=0.0)
        p_limits = w_limits * (margin ** 2).sum(dim=-1)

        # ---------- 终止/超时奖励 ----------
        bonus = torch.zeros_like(dist_xy)
        if hasattr(self, "reset_terminated"):
            bonus = bonus + bonus_success * self.reset_terminated.float()
        if hasattr(self, "reset_time_outs"):
            bonus = bonus - penalty_timeout * self.reset_time_outs.float()

        step_pen = step_time_pen * torch.ones_like(dist_xy)

        # ---------- 目标 XY 贴近 ----------
        sigma_goal = 0.30
        r_goal_xy  = w_goal_xy * torch.exp(-dist_goal / (sigma_goal + eps))

        # Lying motion smoothness reward
        if hasattr(self, '_prev_root_pos'):
            root_vel = torch.linalg.norm(root_pos_w - self._prev_root_pos, dim=-1)
            r_lie_smooth = w_lie_smooth * torch.exp(-root_vel / 0.05)
        else:
            r_lie_smooth = torch.zeros_like(dist_xy)
        self._prev_root_pos = root_pos_w.clone()

        # comfort awareness reward
        # Reward for maintaining comfortable joint configurations
        joint_comfort = torch.exp(-torch.abs(self.robot.data.joint_pos - self.q_stand).mean(dim=-1) / 0.5)
        r_comfort = w_comfort * joint_comfort

        # ---------- HDMI priors: distillation + AMP + ProtoMotion ----------
        from hoibench.hdmi_bridge import (
            collect_task_features,
            get_hdmi_distiller,
            get_amp_discriminator,
            get_protomotion_guidance,
        )

        if not hasattr(self, "_hdmi_distiller"):
            self._hdmi_distiller = get_hdmi_distiller("liebed", device=self.device)
        if not hasattr(self, "_amp_discriminator"):
            self._amp_discriminator = get_amp_discriminator("liebed", device=self.device)
        if not hasattr(self, "_protomotion_guidance"):
            self._protomotion_guidance = get_protomotion_guidance("liebed", device=self.device)

        hdmi_features = collect_task_features(self, "liebed")
        distill_reward, distill_stats = self._hdmi_distiller.compute_reward(hdmi_features, self.actions)
        amp_reward, amp_stats = self._amp_discriminator.compute_reward(hdmi_features)
        proto_reward, proto_stats = self._protomotion_guidance.compute_reward(hdmi_features)

        # ---------- reward composition ----------
        base_reward = (
            r_progress
            + r_align_xy
            + r_height
            + r_heading
            + r_stable
            + r_goal_xy
            + r_pelvis_xy
            + r_flat
            + r_inside
            + r_surface
            + r_head
            + r_hold
            + r_lie_smooth
            + r_comfort
            - p_action
            - p_qd
            - p_limits
            - p_daction
            + bonus
            - step_pen
        )
        reward = torch.nan_to_num(
            base_reward + distill_reward + amp_reward + proto_reward, nan=0.0, posinf=0.0, neginf=0.0
        )

        # ---------- 统计 ----------
        self.extras["r_terms"] = {
            "progress":   r_progress.mean().item(),
            "align_xy":   r_align_xy.mean().item(),
            "height":     r_height.mean().item(),
            "heading":    r_heading.mean().item(),
            "stable":     r_stable.mean().item(),
            "goal_xy":    r_goal_xy.mean().item(),
            "pelvis_xy":  r_pelvis_xy.mean().item(),
            "flat":       r_flat.mean().item(),
            # 新增
            "inside_xy":  r_inside.mean().item(),
            "on_surface": r_surface.mean().item(),
            "head_win":   r_head.mean().item(),
            "hold_prog":  (w_hold_progress * hold_progress).mean().item(),
            "hold_hit":   (bonus_hold_hit * hold_hit.float()).mean().item(),
            # 惩罚
            "p_action":   p_action.mean().item(),
            "p_qd":       p_qd.mean().item(),
            "p_limits":   p_limits.mean().item(),
            "p_daction":  p_daction.mean().item(),
            "bonus":      bonus.mean().item(),
            "distill":    distill_reward.mean().item(),
            "amp":        amp_reward.mean().item(),
            "proto":      proto_reward.mean().item(),
        }
        self.extras["distill_stats"] = distill_stats
        self.extras["amp_stats"] = amp_stats
        self.extras["proto_stats"] = proto_stats
        return reward
