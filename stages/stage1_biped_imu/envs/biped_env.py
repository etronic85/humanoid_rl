from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

# =============================================================================
# ParÃ¡metro principal de torque de actuadores (NÂ·m)
#   1.1 NÂ·m â‰ˆ MG996R a 6V
#   2.0 NÂ·m â‰ˆ servo de mayor torque (opcional)
# =============================================================================
DEFAULT_TORQUE_LIMIT: float = 1.1

NOMINAL_QPOS_JOINTS = np.deg2rad(
    np.array([-20.0, 35.0, -15.0, -20.0, 35.0, -15.0], dtype=np.float64)
)
NOMINAL_PELVIS_Z: float = 0.311787


class BipedEnv(gym.Env):
    """Entorno Gymnasium para bÃ­pedo de 6 GDL con IMU en cadera (pelvis).

    Control: 50 Hz (timestep = 0.002 s, frame_skip = 10).
    Observaciones (24D):
      - gravedad proyectada en el frame de la IMU (3)
      - velocidad angular de la IMU (3)
      - posiciones articulares relativas a la postura nominal (6)
      - velocidades articulares (6)
      - acciÃ³n previa (6)
    Acciones (6D):
      - offsets normalizados en [-1, 1] alrededor de la postura nominal.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | Path | None = None,
        torque_limit: float = DEFAULT_TORQUE_LIMIT,
        frame_skip: int = 10,
        action_scale: float = 0.35,
        max_episode_steps: int | None = 500,
        reset_noise_scale: float = 0.02,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        if xml_path is None:
            xml_path = Path(__file__).resolve().parent.parent / "assets" / "biped_hip_imu.xml"
        self.xml_path = Path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"No se encontrÃ³ el modelo MJCF en: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        # Aplicar lÃ­mite de torque parametrizable en los 6 actuadores
        self.torque_limit = float(torque_limit)
        self.model.actuator_forcerange[:, 0] = -self.torque_limit
        self.model.actuator_forcerange[:, 1] = self.torque_limit

        self.frame_skip = int(frame_skip)
        self.dt = float(self.model.opt.timestep) * self.frame_skip
        self.action_scale = float(action_scale)
        self.max_episode_steps = max_episode_steps
        self.reset_noise_scale = float(reset_noise_scale)
        self.render_mode = render_mode

        # IDs de cuerpos, geoms y sites
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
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

        # Slices de sensores
        self._sensor_slices = self._build_sensor_slices()

        # Espacios Gymnasium
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32
        )

        self._prev_action = np.zeros(self.model.nu, dtype=np.float64)
        self._step_count = 0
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

    def _get_projected_gravity(self) -> np.ndarray:
        quat = self._sensor("imu_quat")  # (w, x, y, z)
        rot_mat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_mat, quat)
        rot_mat = rot_mat.reshape(3, 3)
        # Vector gravedad unitario [0, 0, -1] expresado en el frame de la IMU
        return rot_mat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    def _get_joint_pos(self) -> np.ndarray:
        return np.array(
            [
                self._sensor("left_hip_pos")[0],
                self._sensor("left_knee_pos")[0],
                self._sensor("left_ankle_pos")[0],
                self._sensor("right_hip_pos")[0],
                self._sensor("right_knee_pos")[0],
                self._sensor("right_ankle_pos")[0],
            ],
            dtype=np.float64,
        )

    def _get_joint_vel(self) -> np.ndarray:
        return np.array(
            [
                self._sensor("left_hip_vel")[0],
                self._sensor("left_knee_vel")[0],
                self._sensor("left_ankle_vel")[0],
                self._sensor("right_hip_vel")[0],
                self._sensor("right_knee_vel")[0],
                self._sensor("right_ankle_vel")[0],
            ],
            dtype=np.float64,
        )

    def _get_obs(self) -> np.ndarray:
        proj_grav = self._get_projected_gravity()
        imu_gyro = self._sensor("imu_gyro").copy()
        joint_pos_rel = self._get_joint_pos() - NOMINAL_QPOS_JOINTS
        joint_vel = self._get_joint_vel()
        obs = np.concatenate(
            [proj_grav, imu_gyro, joint_pos_rel, joint_vel, self._prev_action]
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
        # mj_objectVelocity devuelve [rot_x, rot_y, rot_z, lin_x, lin_y, lin_z]
        return vel[3:6]

    def _compute_reward(self, action: np.ndarray) -> tuple[float, dict[str, float]]:
        pelvis_z = float(self.data.xpos[self.pelvis_body_id, 2])
        proj_grav = self._get_projected_gravity()
        imu_gyro = self._sensor("imu_gyro")
        joint_pos = self._get_joint_pos()

        # 1. Mantener altura nominal en cuclillas
        height_err = pelvis_z - NOMINAL_PELVIS_Z
        r_height = float(np.exp(-25.0 * (height_err**2)))

        # 2. OrientaciÃ³n vertical de la pelvis (proj_grav cerca de [0, 0, -1])
        tilt_err = float(proj_grav[0] ** 2 + proj_grav[1] ** 2)
        r_upright = float(np.exp(-8.0 * tilt_err))

        # 3. Postura nominal de las 6 juntas
        posture_err = float(np.sum((joint_pos - NOMINAL_QPOS_JOINTS) ** 2))
        r_posture = float(np.exp(-2.0 * posture_err))

        # 4. Pies planos y apoyados en z = 0
        left_z = float(self.data.site_xpos[self.left_foot_site_id, 2])
        right_z = float(self.data.site_xpos[self.right_foot_site_id, 2])
        left_z_axis = self.data.site_xmat[self.left_foot_site_id].reshape(3, 3)[:, 2]
        right_z_axis = self.data.site_xmat[self.right_foot_site_id].reshape(3, 3)[:, 2]
        # Si el pie estÃ¡ plano, su eje Z apunta a [0, 0, 1] -> z_axis[2] == 1.0
        flat_err = float((1.0 - left_z_axis[2]) ** 2 + (1.0 - right_z_axis[2]) ** 2)
        foot_z_err = float(left_z**2 + right_z**2)
        r_feet_flat = float(np.exp(-15.0 * flat_err - 40.0 * foot_z_err))

        # 5. PenalizaciÃ³n por deslizamiento horizontal del pie en contacto
        left_c, right_c = self._feet_in_contact()
        slip_sq = 0.0
        if left_c:
            v_l = self._site_linear_velocity(self.left_foot_site_id)
            slip_sq += float(v_l[0] ** 2 + v_l[1] ** 2)
        if right_c:
            v_r = self._site_linear_velocity(self.right_foot_site_id)
            slip_sq += float(v_r[0] ** 2 + v_r[1] ** 2)
        p_slip = -1.5 * slip_sq

        # 6. PenalizaciÃ³n por cambios bruscos de acciÃ³n y velocidad angular de cadera
        action_delta_sq = float(np.sum((action - self._prev_action) ** 2))
        p_action_rate = -0.05 * action_delta_sq
        p_gyro = -0.02 * float(np.sum(imu_gyro**2))

        # Bonus por mantenerse en pie con ambos pies en contacto
        r_alive = 0.25 if (left_c and right_c) else 0.10

        reward = (
            1.5 * r_height
            + 1.5 * r_upright
            + 0.8 * r_posture
            + 1.0 * r_feet_flat
            + r_alive
            + p_slip
            + p_action_rate
            + p_gyro
        )

        info = {
            "pelvis_z": pelvis_z,
            "left_foot_z": left_z,
            "right_foot_z": right_z,
            "left_contact": float(left_c),
            "right_contact": float(right_c),
            "r_height": r_height,
            "r_upright": r_upright,
            "r_posture": r_posture,
            "r_feet_flat": r_feet_flat,
            "p_slip": p_slip,
            "p_action_rate": p_action_rate,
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
            # PequeÃ±a perturbaciÃ³n en articulaciones y velocidades iniciales
            q_noise = self.np_random.uniform(
                -self.reset_noise_scale, self.reset_noise_scale, size=self.model.nu
            )
            self.data.qpos[7 : 7 + self.model.nu] += q_noise
            self.data.qvel[:] = self.np_random.uniform(
                -0.5 * self.reset_noise_scale,
                0.5 * self.reset_noise_scale,
                size=self.model.nv,
            )
            self.data.ctrl[:] = np.clip(
                self.data.qpos[7 : 7 + self.model.nu],
                self.model.actuator_ctrlrange[:, 0],
                self.model.actuator_ctrlrange[:, 1],
            )

        mujoco.mj_forward(self.model, self.data)
        self._prev_action = np.zeros(self.model.nu, dtype=np.float64)
        self._step_count = 0

        return self._get_obs(), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        q_target = NOMINAL_QPOS_JOINTS + self.action_scale * action
        q_target = np.clip(
            q_target,
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1],
        )

        self.data.ctrl[:] = q_target
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1
        reward, info = self._compute_reward(action)
        self._prev_action = action.copy()

        proj_grav = self._get_projected_gravity()
        pelvis_z = info["pelvis_z"]

        # TerminaciÃ³n por caÃ­da o inclinaciÃ³n > ~45Â°
        terminated = bool(pelvis_z < 0.18 or proj_grav[2] > -0.707)
        truncated = bool(
            self.max_episode_steps is not None and self._step_count >= self.max_episode_steps
        )

        return self._get_obs(), reward, terminated, truncated, info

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
