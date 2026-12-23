from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

DEFAULT_TORQUE_LIMIT: float = 1.1
DEFAULT_KP: float = 8.4
DEFAULT_KV: float = 0.55
DEFAULT_ACTION_SCALE: float = 0.15
NUM_LEG_DOF: int = 10
NEUTRAL_ARMS = np.array([0.15, 0.12, -0.45, 0.15, -0.12, -0.45], dtype=np.float64)

NOMINAL_QPOS_JOINTS = np.deg2rad(
    np.array(
        [0.0, -30.0, 55.0, -25.0, 0.0, 0.0, -30.0, 55.0, -25.0, 0.0],
        dtype=np.float64,
    )
)
NOMINAL_PELVIS_Z: float = 0.293127

JOINT_POS_SENSORS = (
    "hip_roll_left_pos",
    "left_hip_pitch_pos",
    "left_knee_pitch_pos",
    "left_ankle_pitch_pos",
    "ankle_roll_left_pos",
    "hip_roll_right_pos",
    "right_hip_pitch_pos",
    "right_knee_pitch_pos",
    "right_ankle_pitch_pos",
    "ankle_roll_right_pos",
)

JOINT_VEL_SENSORS = (
    "hip_roll_left_vel",
    "left_hip_pitch_vel",
    "left_knee_pitch_vel",
    "left_ankle_pitch_vel",
    "ankle_roll_left_vel",
    "hip_roll_right_vel",
    "right_hip_pitch_vel",
    "right_knee_pitch_vel",
    "right_ankle_pitch_vel",
    "ankle_roll_right_vel",
)


class Biped14DofWalkEnv(gym.Env):
    """Entorno Stage 11 Upper Body (14 GDL: 10 piernas + 4 hombros).

    Con `freeze_arms=True` (modo peso muerto), los 4 hombros quedan fijos en
    pose neutra y los espacios de observacion (40D) y accion (10D) se mantienen
    100% compatibles con el checkpoint de `stage10_soft_kp`.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | Path | None = None,
        torque_limit: float = DEFAULT_TORQUE_LIMIT,
        kp: float | None = None,
        kv: float | None = None,
        frame_skip: int = 10,
        action_scale: float = DEFAULT_ACTION_SCALE,
        gait_freq: float = 1.0,
        target_vx: float = 0.15,
        roll_amp_deg: float = 5.0,
        hip_amp_deg: float = 14.0,
        knee_amp_deg: float = 22.0,
        max_episode_steps: int | None = 500,
        reset_noise_scale: float = 0.015,
        freeze_arms: bool = True,
        arm_swing: bool = True,
        arm_swing_amp_deg: float = 15.0,
        enable_dr: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.freeze_arms = bool(freeze_arms)
        self.arm_swing = bool(arm_swing)
        self.arm_swing_amp = float(np.deg2rad(arm_swing_amp_deg))
        self.enable_dr = bool(enable_dr)

        if xml_path is None:
            xml_path = (
                Path(__file__).resolve().parent.parent.parent.parent
                / "assets"
                / "biped_16dof_stage11.xml"
            )
        self.xml_path = Path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"No se encontro el modelo MJCF en: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        self.torque_limit = float(torque_limit)
        self.model.actuator_forcerange[:NUM_LEG_DOF, 0] = -self.torque_limit
        self.model.actuator_forcerange[:NUM_LEG_DOF, 1] = self.torque_limit
        if kp is not None:
            self.model.actuator_gainprm[:NUM_LEG_DOF, 0] = float(kp)
            self.model.actuator_biasprm[:NUM_LEG_DOF, 1] = -float(kp)
        if kv is not None:
            self.model.actuator_biasprm[:NUM_LEG_DOF, 2] = -float(kv)

        self.kp = float(self.model.actuator_gainprm[0, 0])
        self.kv = float(-self.model.actuator_biasprm[0, 2])

        self.frame_skip = int(frame_skip)
        self.dt = float(self.model.opt.timestep) * self.frame_skip
        self.action_scale = float(action_scale)
        self.gait_freq = float(gait_freq)
        self.target_vx = float(target_vx)
        self.roll_amp = float(np.deg2rad(roll_amp_deg))
        self.hip_amp = float(np.deg2rad(hip_amp_deg))
        self.knee_amp = float(np.deg2rad(knee_amp_deg))
        self.max_episode_steps = max_episode_steps
        self.reset_noise_scale = float(reset_noise_scale)
        self.render_mode = render_mode

        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._base_gainprm = self.model.actuator_gainprm[:, 0].copy()
        self._base_biasprm = self.model.actuator_biasprm[:, 1].copy()
        self._base_friction = float(self.model.geom_friction[self.floor_geom_id, 0])
        self._episodes_seen: int = 0
        self._obs_delay: int = 0
        self._obs_buf: deque[np.ndarray] = deque(maxlen=2)
        self._push_countdown: int = 100
        self._push_remaining: int = 0
        self._push_force = np.zeros(3, dtype=np.float64)
        self.left_foot_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_geom"
        )
        self.right_foot_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_geom"
        )
        self.left_foot_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot_site"
        )
        self.right_foot_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot_site"
        )
        self.nominal_key_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, "nominal"
        )

        self._sensor_slices = self._build_sensor_slices()

        self.action_dim = NUM_LEG_DOF if self.freeze_arms else self.model.nu
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(40,), dtype=np.float32
        )

        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._phase: float = 0.0
        self._step_count: int = 0
        self._renderer: mujoco.Renderer | None = None

    def _build_sensor_slices(self) -> dict[str, slice]:
        slices: dict[str, slice] = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            adr = int(self.model.sensor_adr[i])
            dim = int(self.model.sensor_dim[i])
            slices[name] = slice(adr, adr + dim)
        return slices

    def _sensor(self, name: str) -> np.ndarray:
        return self.data.sensordata[self._sensor_slices[name]]

    def compute_cpg_reference(self, phase: float) -> np.ndarray:
        q_ref = NOMINAL_QPOS_JOINTS.copy()
        s = float(np.sin(phase))

        roll_cmd = self.roll_amp * s
        q_ref[0] += roll_cmd
        q_ref[4] -= roll_cmd
        q_ref[5] += roll_cmd
        q_ref[9] -= roll_cmd

        swing_l = max(0.0, s)
        d_hip_l = -self.hip_amp * s
        d_knee_l = self.knee_amp * swing_l
        d_ankle_l = -(d_hip_l + d_knee_l)
        q_ref[1] += d_hip_l
        q_ref[2] += d_knee_l
        q_ref[3] += d_ankle_l

        swing_r = max(0.0, -s)
        d_hip_r = -self.hip_amp * (-s)
        d_knee_r = self.knee_amp * swing_r
        d_ankle_r = -(d_hip_r + d_knee_r)
        q_ref[6] += d_hip_r
        q_ref[7] += d_knee_r
        q_ref[8] += d_ankle_r

        return q_ref

    def compute_cpg_arms(self, phase: float) -> np.ndarray:
        """Referencia CPG de brazos en contrafase con las piernas (6 GDL: L[pitch,roll,elbow], R[pitch,roll,elbow])."""
        q_arms = NEUTRAL_ARMS.copy()
        if not self.arm_swing:
            return q_arms
        s = float(np.sin(phase))
        # Pierna izq avanza con s > 0 -> brazo der avanza (-pitch), brazo izq retrocede (+pitch)
        q_arms[0] += self.arm_swing_amp * s
        q_arms[2] += 0.08 * s
        q_arms[3] -= self.arm_swing_amp * s
        q_arms[5] -= 0.08 * s
        return q_arms

    def _get_projected_gravity(self) -> np.ndarray:
        quat = self._sensor("imu_quat")
        rot_mat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_mat, quat)
        rot_mat = rot_mat.reshape(3, 3)
        return rot_mat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def _get_joint_pos(self) -> np.ndarray:
        return np.array([self._sensor(s)[0] for s in JOINT_POS_SENSORS], dtype=np.float64)

    def _get_joint_vel(self) -> np.ndarray:
        return np.array([self._sensor(s)[0] for s in JOINT_VEL_SENSORS], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        proj_grav = self._get_projected_gravity()
        imu_gyro = self._sensor("imu_gyro").copy()
        pelvis_vel_xy = self.data.qvel[0:2].copy()
        joint_pos_rel = self._get_joint_pos() - NOMINAL_QPOS_JOINTS
        joint_vel = self._get_joint_vel()
        phase_vec = np.array([np.sin(self._phase), np.cos(self._phase)], dtype=np.float64)

        obs = np.concatenate(
            [
                proj_grav,
                imu_gyro,
                pelvis_vel_xy,
                joint_pos_rel,
                joint_vel,
                self._prev_action,
                phase_vec,
            ]
        )
        return obs.astype(np.float32)

    def _feet_in_contact(self) -> tuple[bool, bool]:
        left_contact = False
        right_contact = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self.floor_geom_id and g2 == self.left_foot_geom_id) or (
                g2 == self.floor_geom_id and g1 == self.left_foot_geom_id
            ):
                left_contact = True
            if (g1 == self.floor_geom_id and g2 == self.right_foot_geom_id) or (
                g2 == self.floor_geom_id and g1 == self.right_foot_geom_id
            ):
                right_contact = True
        return left_contact, right_contact

    def _site_linear_velocity(self, site_id: int) -> np.ndarray:
        vel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site_id, vel, 0
        )
        return vel[3:6]

    def _compute_reward(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        pelvis_z = float(self.data.xpos[self.pelvis_body_id, 2])
        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        proj_grav = self._get_projected_gravity()
        imu_gyro = self._sensor("imu_gyro")

        # 1. Seguimiento de velocidad hacia adelante (vx objetivo = 0.15 m/s)
        vx_err = vx - self.target_vx
        r_vx = float(np.exp(-12.0 * (vx_err**2)))
        p_vy = -1.5 * (vy**2)
        p_yaw = -0.25 * float(imu_gyro[2] ** 2)

        # 2. Altura y verticalidad del torso + refuerzo contra picos de |roll|
        height_err = pelvis_z - NOMINAL_PELVIS_Z
        r_height = float(np.exp(-20.0 * (height_err**2)))
        tilt_err = float(proj_grav[0] ** 2 + proj_grav[1] ** 2)
        r_upright = float(np.exp(-8.0 * tilt_err))
        p_roll = -1.2 * float(proj_grav[1] ** 2) - 0.05 * float(imu_gyro[0] ** 2)

        # 3. Despeje acotado a [2.5, 3.5] cm
        left_c, right_c = self._feet_in_contact()
        left_z = float(self.data.site_xpos[self.left_foot_site_id, 2])
        right_z = float(self.data.site_xpos[self.right_foot_site_id, 2])
        s = float(np.sin(self._phase))

        target_clearance = 0.030
        max_clearance = 0.035
        r_swing = 0.0
        if s > 0.15:
            z_clamped = min(max(left_z, 0.0), max_clearance)
            r_swing = float(np.clip(z_clamped / target_clearance, 0.0, 1.0)) * (
                1.0 if right_c else 0.3
            )
        elif s < -0.15:
            z_clamped = min(max(right_z, 0.0), max_clearance)
            r_swing = float(np.clip(z_clamped / target_clearance, 0.0, 1.0)) * (
                1.0 if left_c else 0.3
            )

        excess_l = max(left_z - max_clearance, 0.0)
        excess_r = max(right_z - max_clearance, 0.0)
        p_excess_clear = -25.0 * (excess_l**2 + excess_r**2)

        # 4. Mantener fase de vuelo <= 1%
        p_flight = -1.2 if (not left_c and not right_c) else 0.0

        # 5. Penalizacion por deslizamiento horizontal del pie en contacto
        slip_sq = 0.0
        if left_c:
            v_l = self._site_linear_velocity(self.left_foot_site_id)
            slip_sq += float(v_l[0] ** 2 + v_l[1] ** 2)
        if right_c:
            v_r = self._site_linear_velocity(self.right_foot_site_id)
            slip_sq += float(v_r[0] ** 2 + v_r[1] ** 2)
        p_slip = -1.0 * slip_sq

        # 6. Penalizacion suave de torque + saturacion explicita > 0.95 N*m
        tau = self.data.actuator_force
        tau_norm = tau / self.torque_limit
        p_torque = -0.08 * float(np.sum(tau_norm**2))

        sat_thresh = min(0.95, 0.865 * self.torque_limit)
        tau_abs = np.abs(tau)
        tau_excess = np.maximum(tau_abs - sat_thresh, 0.0)
        p_sat = -4.0 * float(np.sum(tau_excess**2)) - 0.15 * float(np.sum(tau_abs > sat_thresh))

        # 7. Suavidad de accion
        action_delta_sq = float(np.sum((action - self._prev_action) ** 2))
        p_action_rate = -0.12 * action_delta_sq

        r_alive = 0.4

        reward = (
            2.2 * r_vx
            + 1.0 * r_height
            + 1.2 * r_upright
            + 0.6 * r_swing
            + r_alive
            + p_vy
            + p_yaw
            + p_roll
            + p_excess_clear
            + p_flight
            + p_slip
            + p_torque
            + p_sat
            + p_action_rate
        )

        info = {
            "vx": vx,
            "vy": vy,
            "pelvis_z": pelvis_z,
            "pelvis_x": float(self.data.xpos[self.pelvis_body_id, 0]),
            "left_foot_z": left_z,
            "right_foot_z": right_z,
            "left_contact": float(left_c),
            "right_contact": float(right_c),
        }
        return float(reward), info

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        mujoco.mj_resetDataKeyframe(self.model, self.data, self.nominal_key_id)

        if self.reset_noise_scale > 0.0:
            q_noise = self.np_random.uniform(
                -self.reset_noise_scale, self.reset_noise_scale, size=NUM_LEG_DOF
            )
            self.data.qpos[7 : 7 + NUM_LEG_DOF] += q_noise
            self.data.qvel[:] = self.np_random.uniform(
                -0.5 * self.reset_noise_scale,
                0.5 * self.reset_noise_scale,
                size=self.model.nv,
            )
            self.data.ctrl[:NUM_LEG_DOF] = np.clip(
                self.data.qpos[7 : 7 + NUM_LEG_DOF],
                self.model.actuator_ctrlrange[:NUM_LEG_DOF, 0],
                self.model.actuator_ctrlrange[:NUM_LEG_DOF, 1],
            )
            self.data.ctrl[NUM_LEG_DOF:] = NEUTRAL_ARMS

        mujoco.mj_forward(self.model, self.data)
        self._prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self._phase = 0.0
        self._step_count = 0
        self.data.xfrc_applied[self.torso_body_id, :] = 0.0
        self._push_remaining = 0
        self._push_force[:] = 0.0

        # Domain Randomization per episode
        if self.enable_dr:
            self._episodes_seen += 1
            # Friction [0.5, 1.2]
            self.model.geom_friction[self.floor_geom_id, 0] = float(
                self.np_random.uniform(0.5, 1.2)
            )
            # Servo kp +-12%
            kp_scale = self.np_random.uniform(0.88, 1.12, size=self.model.nu)
            self.model.actuator_gainprm[:, 0] = self._base_gainprm * kp_scale
            self.model.actuator_biasprm[:, 1] = self._base_biasprm * kp_scale
            # Observation latency: 0 or 1 step (20 ms)
            self._obs_delay = int(self.np_random.integers(0, 2))
            # Next push in 2.0–3.0 s (100–150 steps)
            self._push_countdown = int(self.np_random.integers(90, 150))
        else:
            self.model.geom_friction[self.floor_geom_id, 0] = self._base_friction
            self.model.actuator_gainprm[:, 0] = self._base_gainprm
            self.model.actuator_biasprm[:, 1] = self._base_biasprm
            self._obs_delay = 0
            self._push_countdown = 10_000

        obs0 = self._get_obs()
        self._obs_buf = deque([obs0.copy(), obs0.copy()], maxlen=2)
        return obs0, {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)

        self._phase = (self._phase + 2.0 * np.pi * self.gait_freq * self.dt) % (2.0 * np.pi)
        q_cpg = self.compute_cpg_reference(self._phase)
        q_target_legs = q_cpg + self.action_scale * action[:NUM_LEG_DOF]
        q_target_legs = np.clip(
            q_target_legs,
            self.model.actuator_ctrlrange[:NUM_LEG_DOF, 0],
            self.model.actuator_ctrlrange[:NUM_LEG_DOF, 1],
        )

        self.data.ctrl[:NUM_LEG_DOF] = q_target_legs
        q_arms_cpg = self.compute_cpg_arms(self._phase)
        if self.freeze_arms:
            self.data.ctrl[NUM_LEG_DOF:] = np.clip(
                q_arms_cpg,
                self.model.actuator_ctrlrange[NUM_LEG_DOF:, 0],
                self.model.actuator_ctrlrange[NUM_LEG_DOF:, 1],
            )
        else:
            q_target_arms = q_arms_cpg + self.action_scale * action[NUM_LEG_DOF:]
            self.data.ctrl[NUM_LEG_DOF:] = np.clip(
                q_target_arms,
                self.model.actuator_ctrlrange[NUM_LEG_DOF:, 0],
                self.model.actuator_ctrlrange[NUM_LEG_DOF:, 1],
            )
        # Apply progressive random torso pushes (0.15 s = 8 steps, every 2–3 s)
        self.data.xfrc_applied[self.torso_body_id, :] = 0.0
        if self.enable_dr:
            if self._push_remaining > 0:
                self.data.xfrc_applied[self.torso_body_id, 0:3] = self._push_force
                self._push_remaining -= 1
            else:
                self._push_countdown -= 1
                if self._push_countdown <= 0:
                    # Progressive curriculum: max push grows from 2.0 N -> 4.0 N over ~150 episodes/env
                    prog = min(1.0, self._episodes_seen / 150.0)
                    max_f = 2.0 + 2.0 * prog
                    mag = float(self.np_random.uniform(1.5, max_f))
                    sign = float(self.np_random.choice([-1.0, 1.0]))
                    axis = int(self.np_random.choice([0, 1]))  # X (front/back) or Y (lateral)
                    self._push_force[:] = 0.0
                    self._push_force[axis] = sign * mag
                    self._push_remaining = 8  # ~0.16 s
                    self._push_countdown = int(self.np_random.integers(100, 150))
                    self.data.xfrc_applied[self.torso_body_id, 0:3] = self._push_force

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        reward, info = self._compute_reward(action)
        self._prev_action = action.copy()

        proj_grav = self._get_projected_gravity()
        pelvis_z = info["pelvis_z"]

        terminated = bool(pelvis_z < 0.18 or proj_grav[2] > -0.707)
        truncated = bool(
            self.max_episode_steps is not None and self._step_count >= self.max_episode_steps
        )

        obs_now = self._get_obs()
        if self.enable_dr:
            # Mild IMU noise (~0.5 deg orientation + 0.02 rad/s gyro)
            obs_now[0:3] += self.np_random.normal(0.0, 0.0087, size=3).astype(np.float32)
            obs_now[3:6] += self.np_random.normal(0.0, 0.02, size=3).astype(np.float32)
        self._obs_buf.append(obs_now.copy())
        obs_out = self._obs_buf[0] if self._obs_delay == 1 else self._obs_buf[-1]

        return obs_out, reward, terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
