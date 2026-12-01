"""Tabletop rearrangement environment built on panda-gym's PyBullet wrapper + Panda robot.

N cubes sit on a table; each cube has a target marker on the table. Targets can be
moved at any time with `set_target` (this is the "user correction").

Action (4,) in [-1, 1]: end-effector displacement (dx, dy, dz) * 5 cm, gripper open/close.
Control rate is 25 Hz (dt = 0.04 s).
"""
from __future__ import annotations

import numpy as np
import pybullet as pb
from panda_gym.envs.robots.panda import Panda
from panda_gym.pybullet import PyBullet

CUBE = 0.04  # cube edge (m)
TABLE_Z = CUBE / 2  # resting height of a cube centre
X_RANGE = (-0.16, 0.16)
Y_RANGE = (-0.24, 0.24)
MIN_SEP = 0.10  # minimum spacing between any two cubes / targets when sampling
SUCCESS_TOL = 0.02  # xy distance (m) for "placed"
COLORS = [(0.91, 0.33, 0.24), (0.20, 0.56, 0.86), (0.30, 0.72, 0.42), (0.95, 0.72, 0.18)]
MAX_OBJECTS = len(COLORS)


class RearrangeEnv:
    def __init__(self, n_objects: int = 1, seed: int | None = None):
        self.sim = PyBullet(render_mode="rgb_array")
        self.robot = Panda(self.sim, block_gripper=False, base_position=np.array([-0.6, 0.0, 0.0]), control_type="ee")
        self.pc = self.sim.physics_client
        with self.sim.no_rendering():
            self.sim.create_plane(z_offset=-0.4)
            self.sim.create_table(length=1.1, width=0.7, height=0.4, x_offset=-0.3)
            for i in range(MAX_OBJECTS):
                self.sim.create_box(
                    body_name=f"cube{i}",
                    half_extents=np.ones(3) * CUBE / 2,
                    mass=1.0,
                    position=np.array([0.0, 0.0, -1.0 - i]),
                    rgba_color=np.array([*COLORS[i], 1.0]),
                )
        self.rng = np.random.default_rng(seed)
        self.n = n_objects
        self.targets = np.zeros((MAX_OBJECTS, 3))
        self.t = 0
        self.reset(n_objects)

    # ------------------------------------------------------------------ setup
    def _sample_points(self, k: int, avoid: list[np.ndarray]) -> np.ndarray:
        pts: list[np.ndarray] = []
        for _ in range(k):
            for _try in range(2000):
                p = np.array([self.rng.uniform(*X_RANGE), self.rng.uniform(*Y_RANGE)])
                if all(np.linalg.norm(p - q) >= MIN_SEP for q in avoid + pts):
                    break
            pts.append(p)
        return np.array(pts)

    def reset(self, n_objects: int | None = None, seed: int | None = None, random_ee: bool = False) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if n_objects is not None:
            self.n = int(np.clip(n_objects, 1, MAX_OBJECTS))
        with self.sim.no_rendering():
            self.robot.reset()
            starts = self._sample_points(self.n, [])
            goals = self._sample_points(self.n, list(starts))
            for i in range(MAX_OBJECTS):
                if i < self.n:
                    pos = np.array([starts[i, 0], starts[i, 1], TABLE_Z])
                    self.targets[i] = [goals[i, 0], goals[i, 1], TABLE_Z]
                else:
                    pos = np.array([0.0, 0.0, -1.0 - i])  # parked under the floor
                self.sim.set_base_pose(f"cube{i}", pos, np.array([0.0, 0.0, 0.0, 1.0]))
                self.pc.resetBaseVelocity(self.sim._bodies_idx[f"cube{i}"], [0, 0, 0], [0, 0, 0])
        if random_ee:  # start the hand somewhere random over the table (state diversity)
            goal = np.array([self.rng.uniform(-0.15, 0.15), self.rng.uniform(-0.2, 0.2), self.rng.uniform(0.1, 0.25)])
            for _ in range(25):
                d = goal - self.robot.get_ee_position()
                self.step(np.array([*np.clip(d * 10, -1, 1), 1.0]))
        self.t = 0

    # ------------------------------------------------------------------ state
    def cube_pos(self, i: int) -> np.ndarray:
        return np.array(self.sim.get_base_position(f"cube{i}"))

    def state(self) -> dict:
        return {
            "ee": np.array(self.robot.get_ee_position()),
            "width": float(self.robot.get_fingers_width()),
            "cubes": np.array([self.cube_pos(i) for i in range(self.n)]),
            "targets": self.targets[: self.n].copy(),
            "t": self.t,
        }

    def set_target(self, i: int, xy) -> None:
        self.targets[i, 0] = float(np.clip(xy[0], X_RANGE[0] - 0.02, X_RANGE[1] + 0.02))
        self.targets[i, 1] = float(np.clip(xy[1], Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02))

    def errors(self) -> np.ndarray:
        """xy placement error of every cube (m)."""
        s = self.state()
        return np.linalg.norm(s["cubes"][:, :2] - s["targets"][:, :2], axis=1)

    def step(self, action: np.ndarray) -> None:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        arm = self.robot.ee_displacement_to_target_arm_angles(a[:3])
        # Fingers: panda-gym commands "current width +- 20 cm", which saturates both finger
        # motors and lets a grasped cube slide freely between them. Holding each finger at a
        # fixed position slightly inside the cube keeps the grasp centred.
        w = float(np.clip(self.robot.get_fingers_width() + a[3] * 0.2, CUBE - 0.012, 0.08))
        self.robot.control_joints(target_angles=np.concatenate((arm, [w / 2, w / 2])))
        self.sim.step()
        self.t += 1

    # -------------------------------------------------------- for the web viewer
    def link_poses(self) -> list[list[float]]:
        """World pose (x,y,z, qx,qy,qz,qw) of the URDF frame of every Panda link (base first)."""
        body = self.sim._bodies_idx["panda"]
        bp, bq = self.pc.getBasePositionAndOrientation(body)
        dyn = self.pc.getDynamicsInfo(body, -1)
        ip, iq = self.pc.invertTransform(dyn[3], dyn[4])
        bp, bq = self.pc.multiplyTransforms(bp, bq, ip, iq)
        out = [[*bp, *bq]]
        for j in range(self.pc.getNumJoints(body)):
            ls = self.pc.getLinkState(body, j)
            out.append([*ls[4], *ls[5]])
        return out

    def cube_poses(self) -> list[list[float]]:
        out = []
        for i in range(self.n):
            p, q = self.pc.getBasePositionAndOrientation(self.sim._bodies_idx[f"cube{i}"])
            out.append([*p, *q])
        return out

    def close(self) -> None:
        self.sim.close()
