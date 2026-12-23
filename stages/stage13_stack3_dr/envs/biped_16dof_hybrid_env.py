from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

NUM_LEG_DOF: int = 12   # 6 per leg: yaw, roll, pitch, knee, ankle_pitch, ankle_roll
NUM_TOTAL_DOF: int = 16 # + 4 shoulders (L/R pitch, roll)
STACK_SIZE: int = 3

NOMINAL_QPOS_LEGS = np.deg2rad(
    np.array(
        [
            0.0, 0.0, -30.0, 55.0, -25.0, 0.0,  # Left leg
            0.0, 0.0, -30.0, 55.0, -25.0, 0.0,  # Right leg
        ],
        dtype=np.float64,
    )
)
NEUTRAL_ARMS = np.array([0.15, 0.12, 0.15, -0.12], dtype=np.float64)
NOMINAL_PELVIS_Z: float = 0.293127

# Selective action_scale per joint (16 DOF)
SELECTIVE_ACTION_SCALE = np.array(
    [
        0.14, 0.26, 0.26, 0.16, 0.26, 0.26,  # Left leg: yaw(SG92R), roll, pitch, knee, ankle_p, ankle_r
        0.14, 0.26, 0.26, 0.16, 0.26, 0.26,  # Right leg
        0.21, 0.21, 0.21, 0.21,              # Shoulders (SG92R)
    ],
    dtype=np.float64,
)

# Max angular velocity per joint (rad/s): MG996R ~ 5 rad/s, SG92R ~ 7 rad/s
MAX_JOINT_SPEED = np.array(
    [
        7.0, 5.0, 5.0, 5.0, 5.0, 5.0,
        7.0, 5.0, 5.0, 5.0, 5.0, 5.0,
        7.0, 7.0, 7.0, 7.0,
    ],
    dtype=np.float64,
)

# Servo torque limits (N*m): MG996R = 0.70, SG92R = 0.18
SERVO_TORQUE_LIMITS = np.array(
    [
        0.18, 0.70, 0.70, 0.70, 0.70, 0.70,
        0.18, 0.70, 0.70, 0.70, 0.70, 0.70,
        0.18, 0.18, 0.18, 0.18,
    ],
    dtype=np.float64,
)
MG996R_IDX = np.array([1, 2, 3, 4, 5, 7, 8, 9, 10, 11], dtype=int)
SG92R_IDX = np.array([0, 6, 12, 13, 14, 15], dtype=int)

LEG_POS_SENSORS = (
    "hip_yaw_left_pos", "hip_roll_left_pos", "left_hip_pitch_pos", "left_knee_pitch_pos", "left_ankle_pitch_pos", "ankle_roll_left_pos",
    "hip_yaw_right_pos", "hip_roll_right_pos", "right_hip_pitch_pos", "right_knee_pitch_pos", "right_ankle_pitch_pos", "ankle_roll_right_pos",
)
LEG_VEL_SENSORS = (
    "hip_yaw_left_vel", "hip_roll_left_vel", "left_hip_pitch_vel", "left_knee_pitch_vel", "left_ankle_pitch_vel", "ankle_roll_left_vel",
    "hip_yaw_right_vel", "hip_roll_right_vel", "right_hip_pitch_vel", "right_knee_pitch_vel", "right_ankle_pitch_vel", "ankle_roll_right_vel",
)


class Biped16DofHybridWalkEnv(gym.Env):
    """Stage 13 Clean Walk: 16-DOF Hybrid (10x MG996R +-0.70 N*m + 6x SG92R +-0.18 N*m),
    kp=12.0, Frame Stacking (stack=3, 150D obs), Selective action_scale, NO DR / NO pushes.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | Path | None = None,
        frame_skip: int = 10,
        gait_freq: float = 1.0,
        target_vx: float = 0.15,
        roll_amp_deg: float = 5.0,
        hip_amp_deg: float = 14.0,
        knee_amp_deg: float = 22.0,
        arm_swing_amp_deg: float = 15.0,
        max_episode_steps: int | None = 500,
        reset_noise_scale: float = 0.01,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if xml_path is None:
            xml_path = (
                Path(__file__).resolve().parent.parent.parent.parent
                / "assets"
                / "biped_16dof_stage13_hybrid.xml"
            )
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.frame_skip = int(frame_skip)
        self.dt = float(self.model.opt.timestep) * self.frame_skip  # 0.02 s (50 Hz)
        self.max_step_delta = MAX_JOINT_SPEED * self.dt
        self.gait_freq = float(gait_freq)
        self.target_vx = float(target_vx)
        self.roll_amp = float(np.deg2rad(roll_amp_deg))
        self.hip_amp = float(np.deg2rad(hip_amp_deg))
        self.knee_amp = float(np.deg2rad(knee_amp_deg))
        self.arm_swing_amp = float(np.deg2rad(arm_swing_amp_deg))
        self.max_episode_steps = max_episode_steps
        self.reset_noise_scale = float(reset_noise_scale)
        self.render_mode = render_mode

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.left_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom")
        self.right_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom")
        self.left_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_site")
        self.right_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_site")
        self.nominal_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "nominal")

        self._sensor_slices = {
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i): slice(
                int(self.model.sensor_adr[i]), int(self.model.sensor_adr[i]) + int(self.model.sensor_dim[i])
            )
            for i in range(self.model.nsensor)
        }

        self.action_dim = NUM_TOTAL_DOF
        self.base_obs_dim = 50  # 3+3+2+12+12+16+2
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.base_obs_dim * STACK_SIZE,), dtype=np.float32
        )

        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._prev_ctrl = np.concatenate([NOMINAL_QPOS_LEGS, NEUTRAL_ARMS])
        self._phase: float = 0.0
        self._step_count: int = 0
        self._stack_buf: deque[np.ndarray] = deque(maxlen=STACK_SIZE)

    def _sensor(self, name: str) -> np.ndarray:
        return self.data.sensordata[self._sensor_slices[name]]

    def compute_cpg_legs(self, phase: float) -> np.ndarray:
        q_ref = NOMINAL_QPOS_LEGS.copy()
        s = float(np.sin(phase))
        roll_cmd = self.roll_amp * s
        # Left leg: [0:yaw, 1:roll, 2:hip_p, 3:knee_p, 4:ankle_p, 5:ankle_r]
        q_ref[1] += roll_cmd
        q_ref[5] -= roll_cmd
        # Right leg: [6:yaw, 7:roll, 8:hip_p, 9:knee_p, 10:ankle_p, 11:ankle_r]
        q_ref[7] += roll_cmd
        q_ref[11] -= roll_cmd

        swing_l = max(0.0, s)
        d_hip_l = -self.hip_amp * s
        d_knee_l = self.knee_amp * swing_l
        q_ref[2] += d_hip_l
        q_ref[3] += d_knee_l
        q_ref[4] += -(d_hip_l + d_knee_l)

        swing_r = max(0.0, -s)
        d_hip_r = -self.hip_amp * (-s)
        d_knee_r = self.knee_amp * swing_r
        q_ref[8] += d_hip_r
        q_ref[9] += d_knee_r
        q_ref[10] += -(d_hip_r + d_knee_r)
        return q_ref

    def compute_cpg_arms(self, phase: float) -> np.ndarray:
        q_arms = NEUTRAL_ARMS.copy()
        s = float(np.sin(phase))
        q_arms[0] += self.arm_swing_amp * s
        q_arms[2] -= self.arm_swing_amp * s
        return q_arms

    def _get_projected_gravity(self) -> np.ndarray:
        rot = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, self._sensor("imu_quat"))
        return rot.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def _get_base_obs(self) -> np.ndarray:
        proj_grav = self._get_projected_gravity()
        imu_gyro = self._sensor("imu_gyro").copy()
        pelvis_vel_xy = self.data.qvel[0:2].copy()
        leg_pos_rel = np.array([self._sensor(s)[0] for s in LEG_POS_SENSORS], dtype=np.float64) - NOMINAL_QPOS_LEGS
        leg_vel = np.array([self._sensor(s)[0] for s in LEG_VEL_SENSORS], dtype=np.float64)
        phase_vec = np.array([np.sin(self._phase), np.cos(self._phase)], dtype=np.float64)
        return np.concatenate(
            [proj_grav, imu_gyro, pelvis_vel_xy, leg_pos_rel, leg_vel, self._prev_action, phase_vec]
        ).astype(np.float32)

    def _get_stacked_obs(self) -> np.ndarray:
        return np.concatenate([self._stack_buf[2], self._stack_buf[1], self._stack_buf[0]], axis=0).astype(np.float32)

    def _feet_in_contact(self) -> tuple[bool, bool]:
        lc, rc = False, False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self.floor_geom_id and g2 == self.left_foot_geom_id) or (g2 == self.floor_geom_id and g1 == self.left_foot_geom_id):
                lc = True
            if (g1 == self.floor_geom_id and g2 == self.right_foot_geom_id) or (g2 == self.floor_geom_id and g1 == self.right_foot_geom_id):
                rc = True
        return lc, rc

    def _site_linear_velocity(self, site_id: int) -> np.ndarray:
        vel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site_id, vel, 0)
        return vel[3:6]

    def _compute_reward(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        pelvis_z = float(self.data.xpos[self.pelvis_body_id, 2])
        vx, vy = float(self.data.qvel[0]), float(self.data.qvel[1])
        proj_grav = self._get_projected_gravity()
        imu_gyro = self._sensor("imu_gyro")

        r_vx = float(np.exp(-12.0 * ((vx - self.target_vx) ** 2)))
        p_vy = -1.5 * (vy**2)
        p_yaw = -0.35 * float(imu_gyro[2] ** 2)
        r_height = float(np.exp(-20.0 * ((pelvis_z - NOMINAL_PELVIS_Z) ** 2)))
        r_upright = float(np.exp(-8.0 * float(proj_grav[0] ** 2 + proj_grav[1] ** 2)))
        p_roll = -1.2 * float(proj_grav[1] ** 2) - 0.05 * float(imu_gyro[0] ** 2)

        left_c, right_c = self._feet_in_contact()
        left_z = float(self.data.site_xpos[self.left_foot_site_id, 2])
        right_z = float(self.data.site_xpos[self.right_foot_site_id, 2])
        s = float(np.sin(self._phase))

        r_swing = 0.0
        if s > 0.15:
            r_swing = float(np.clip(min(max(left_z, 0.0), 0.035) / 0.030, 0.0, 1.0)) * (1.0 if right_c else 0.3)
        elif s < -0.15:
            r_swing = float(np.clip(min(max(right_z, 0.0), 0.035) / 0.030, 0.0, 1.0)) * (1.0 if left_c else 0.3)
        p_excess_clear = -25.0 * (max(left_z - 0.035, 0.0) ** 2 + max(right_z - 0.035, 0.0) ** 2)
        p_flight = -1.2 if (not left_c and not right_c) else 0.0

        slip_sq = 0.0
        if left_c:
            vl = self._site_linear_velocity(self.left_foot_site_id)
            slip_sq += float(vl[0] ** 2 + vl[1] ** 2)
        if right_c:
            vr = self._site_linear_velocity(self.right_foot_site_id)
            slip_sq += float(vr[0] ** 2 + vr[1] ** 2)
        p_slip = -1.0 * slip_sq

        # Normalized torque & saturation per servo type (MG996R 0.70 N*m, SG92R 0.18 N*m)
        tau_norm = np.abs(self.data.actuator_force) / SERVO_TORQUE_LIMITS
        p_torque = -0.06 * float(np.sum(tau_norm**2))
        p_sat = -2.0 * float(np.sum(np.maximum(tau_norm - 0.90, 0.0) ** 2)) - 0.10 * float(np.sum(tau_norm > 0.95))

        p_action_rate = -0.18 * float(np.sum((action - self._prev_action) ** 2))
        p_arm_reg = -0.04 * float(np.sum(action[NUM_LEG_DOF:] ** 2))

        reward = (
            2.4 * r_vx + 1.0 * r_height + 1.2 * r_upright + 0.6 * r_swing + 0.4
            + p_vy + p_yaw + p_roll + p_excess_clear + p_flight + p_slip
            + p_torque + p_sat + p_action_rate + p_arm_reg
        )
        return float(reward), {
            "vx": vx, "vy": vy, "pelvis_z": pelvis_z,
            "pelvis_x": float(self.data.xpos[self.pelvis_body_id, 0]),
            "pelvis_y": float(self.data.xpos[self.pelvis_body_id, 1]),
            "left_foot_z": left_z, "right_foot_z": right_z,
            "left_contact": float(left_c), "right_contact": float(right_c),
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.nominal_key_id)

        if self.reset_noise_scale > 0.0:
            self.data.qpos[7 : 7 + NUM_LEG_DOF] += self.np_random.uniform(-self.reset_noise_scale, self.reset_noise_scale, size=NUM_LEG_DOF)
            self.data.qvel[:] = self.np_random.uniform(-0.5 * self.reset_noise_scale, 0.5 * self.reset_noise_scale, size=self.model.nv)
            self.data.ctrl[:NUM_LEG_DOF] = np.clip(self.data.qpos[7 : 7 + NUM_LEG_DOF], self.model.actuator_ctrlrange[:NUM_LEG_DOF, 0], self.model.actuator_ctrlrange[:NUM_LEG_DOF, 1])
            self.data.ctrl[NUM_LEG_DOF:] = NEUTRAL_ARMS

        mujoco.mj_forward(self.model, self.data)
        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._prev_ctrl = self.data.ctrl.copy()
        self._phase = 0.0
        self._step_count = 0

        obs0 = self._get_base_obs()
        self._stack_buf = deque([obs0.copy(), obs0.copy(), obs0.copy()], maxlen=STACK_SIZE)
        return self._get_stacked_obs(), {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._phase = (self._phase + 2.0 * np.pi * self.gait_freq * self.dt) % (2.0 * np.pi)

        q_cpg = np.concatenate([self.compute_cpg_legs(self._phase), self.compute_cpg_arms(self._phase)])
        q_target = np.clip(
            q_cpg + SELECTIVE_ACTION_SCALE * action,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )
        # Respect real servo max speed (MG996R ~5 rad/s, SG92R ~7 rad/s)
        q_cmd = np.clip(q_target, self._prev_ctrl - self.max_step_delta, self._prev_ctrl + self.max_step_delta)
        self._prev_ctrl = q_cmd.copy()
        self.data.ctrl[:] = q_cmd

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        reward, info = self._compute_reward(action)
        self._prev_action = action.copy()

        proj_grav = self._get_projected_gravity()
        terminated = bool(info["pelvis_z"] < 0.18 or proj_grav[2] > -0.707)
        truncated = bool(self.max_episode_steps is not None and self._step_count >= self.max_episode_steps)

        self._stack_buf.append(self._get_base_obs())
        return self._get_stacked_obs(), reward, terminated, truncated, info
