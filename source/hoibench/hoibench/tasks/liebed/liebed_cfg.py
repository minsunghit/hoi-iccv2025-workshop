# Copyright (c) 2022-2025
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.utils import configclass
from .base import HOIEnvCfg
from isaaclab_assets import HUMANOID_28_CFG, G1_CFG, H1_CFG


@configclass
class LiebedEnvCfg(HOIEnvCfg):

    obj: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/home/chris/workstation/zjy/hoi_challenges/hoibench111/Object/bed/3FO3WITD70DJ/Instance.usda",
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                rigid_body_enabled=True,
                kinematic_enabled=True,
                angular_damping=0.0,
                linear_damping=0.0,
                max_linear_velocity=100.0,
                max_angular_velocity=100.0,
                retain_accelerations=False,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=0.002,
                rest_offset=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(density=1000.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # 根（pelvis）位置：放在地面/床面上方，使脚面恰好着地
            # 如果用地面（z=0），站立时 pelvis 高度通常 ~0.9–1.1 m（视模型而定）；
            # 如果要从地面起步，可用 (0, 0, 1.0)。若要在床上起步，请把 (x,y) 放到床面上方：(2.0, 2.0, 1.0~1.1)。
            pos=(0.0, 0.0, 1.0),
            # 站立姿势（轻屈膝、轻背屈），名称对齐你实际 SMPL 关节名
            # 注：knee/elbow 是标量关节（无 x/y/z 后缀）；hip/ankle/shoulder 是 3 轴。
            joint_pos={
                # 躯干与颈部中性
                "abdomen_x": 0.0, "abdomen_y": 0.0, "abdomen_z": 0.0,
                "neck_x": 0.0,    "neck_y": 0.0,    "neck_z": 0.0,

                # 髋：轻微屈髋（约 +0.10 rad），外展/内旋保持 0
                "right_hip_x": 0.0, "right_hip_y": 0.10, "right_hip_z": 0.0,
                "left_hip_x":  0.0, "left_hip_y":  0.10, "left_hip_z":  0.0,

                # 膝：轻微屈膝（约 +0.20 rad）
                "right_knee": 0.20,
                "left_knee":  0.20,

                # 踝：轻背屈（约 -0.05 rad）——若轴向与期望相反，可把符号翻转
                "right_ankle_x": 0.0, "right_ankle_y": -0.05, "right_ankle_z": 0.0,
                "left_ankle_x":  0.0, "left_ankle_y":  -0.05, "left_ankle_z":  0.0,

                # 肩与肘：手臂自然下垂、轻屈肘（避免“横展 T 姿”带来稳定性问题）
                "right_shoulder_x": 0.0, "right_shoulder_y": 0.0, "right_shoulder_z": 0.0,
                "left_shoulder_x":  0.0, "left_shoulder_y":  0.0, "left_shoulder_z":  0.0,
                "right_elbow": 0.10,
                "left_elbow":  0.10,
            },
        ),
    )

    

@configclass
class LiebedSmplEnvCfg(LiebedEnvCfg):
    reference_body: str = "torso"
    contact_body: str = "pelvis"
    key_body_names = ["right_hand", "left_hand", "right_foot", "left_foot"]
    robot: ArticulationCfg = HUMANOID_28_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    ).replace(
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[r"(right|left)_hip_(x|y|z)$", r"(right|left)_knee$", r"(right|left)_ankle_(x|y|z)$"],
                stiffness=220.0, damping=6.0,
            ),
            "spine": ImplicitActuatorCfg(
                joint_names_expr=[r"abdomen_(x|y|z)$", r"neck_(x|y|z)$"],
                stiffness=120.0, damping=4.0,
            ),
            "arms": ImplicitActuatorCfg(
                joint_names_expr=[r"(right|left)_shoulder_(x|y|z)$", r"(right|left)_elbow$"],
                stiffness=40.0, damping=2.0,
            ),
        },
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.3),
            joint_pos={".*": 0.0},
        ),
    )




@configclass
class LiebedG1EnvCfg(LiebedEnvCfg):
    reference_body: str = "torso_link"
    contact_body: str = "pelvis"
    key_body_names = ["right_palm_link", "left_palm_link", "right_ankle_roll_link", "left_ankle_roll_link"]
    robot: ArticulationCfg = G1_CFG.replace(prim_path="/World/envs/env_.*/Robot")


@configclass
class LiebedH1EnvCfg(LiebedEnvCfg):
    reference_body: str = "torso_link"
    contact_body: str = "pelvis"
    key_body_names = ["right_elbow_link", "left_elbow_link", "right_ankle_link", "left_ankle_link"]
    robot: ArticulationCfg = H1_CFG.replace(prim_path="/World/envs/env_.*/Robot")

