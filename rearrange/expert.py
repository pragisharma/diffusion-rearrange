"""Scripted demonstration controller and the shared task logic.

The expert is *stateless*: its action depends only on the current simulator state
(plus two per-demonstration style parameters, lift height and gain). Because of that
it automatically handles a target that moves mid-episode, and it can label any state.

Every policy (expert, MLP, diffusion) works on ONE active cube at a time. The
`Sequencer` decides which cube is active, so a policy trained on single-cube
demonstrations can rearrange several cubes.
"""
from __future__ import annotations

import numpy as np

from .env import CUBE, SUCCESS_TOL, TABLE_Z

OBS_DIM = 13
FINE = 0.02
ACT_DIM = 4
MAX_SPEED = 0.4  # action-norm cap -> 2 cm per control step (0.5 m/s)
PLACE_TOL = 0.006  # the expert aims tighter than the success tolerance


def make_obs(state: dict, i: int) -> np.ndarray:
    """Object-centric observation for active cube i:
    [ee_z, gripper_width, cube - ee (3), target - cube (3),
     tanh((cube - ee) / 2cm) (3), tanh((target - cube)_xy / 2cm) (2)]
    The tanh terms repeat the offsets at a fine scale: they saturate beyond a few
    centimetres, so they only carry the last-centimetre detail needed to grasp and place."""
    ee, cube, tgt = state["ee"], state["cubes"][i], state["targets"][i]
    return np.concatenate((
        [ee[2], state["width"]], cube - ee, tgt - cube,
        np.tanh((cube - ee) / FINE), np.tanh((tgt - cube)[:2] / FINE),
    )).astype(np.float32)


def is_holding(state: dict, i: int) -> bool:
    d = state["cubes"][i] - state["ee"]
    return bool(state["width"] < CUBE + 0.006 and np.linalg.norm(d[:2]) < 0.02 and abs(d[2]) < 0.02)


class Sequencer:
    """Chooses the active cube: the lowest-index cube that is not at its target.
    It only switches once the gripper has let go and lifted clear."""

    def __init__(self):
        self.active = 0

    def reset(self):
        self.active = 0

    def update(self, state: dict) -> int:
        err = np.linalg.norm(state["cubes"][:, :2] - state["targets"][:, :2], axis=1)
        n = len(err)
        self.active = min(self.active, n - 1)
        a = self.active
        released = state["width"] > 0.06 and state["ee"][2] > state["cubes"][a][2] + 0.04
        if err[a] < SUCCESS_TOL and released:
            pending = [j for j in range(n) if err[j] >= SUCCESS_TOL]
            if pending:
                self.active = pending[0]
        return self.active


def all_placed(state: dict) -> bool:
    err = np.linalg.norm(state["cubes"][:, :2] - state["targets"][:, :2], axis=1)
    return bool(np.all(err < SUCCESS_TOL) and np.all(state["cubes"][:, 2] < TABLE_Z + 0.01) and state["width"] > 0.06)


def expert_action(state: dict, i: int, lift: float = 0.12, gain: float = 8.0) -> np.ndarray:
    ee, w = state["ee"], state["width"]
    cube, tgt = state["cubes"][i], state["targets"][i]
    to_tgt = tgt[:2] - cube[:2]
    d_tgt = float(np.linalg.norm(to_tgt))
    holding = is_holding(state, i)

    def go(xy, z, grip, xy_gate=1.0):
        delta = np.array([xy[0] - ee[0], xy[1] - ee[1], z - ee[2]]) * gain
        delta[:2] *= xy_gate
        n = np.linalg.norm(delta)
        if n > MAX_SPEED:
            delta *= MAX_SPEED / n
        return np.array([delta[0], delta[1], delta[2], grip])

    def funnel(d):  # desired height as a function of horizontal distance still to travel
        return float(np.clip(3.0 * (d - PLACE_TOL), 0.0, lift))

    if holding:
        if d_tgt < PLACE_TOL and cube[2] < TABLE_Z + 0.006:
            return np.array([0.0, 0.0, 0.0, 1.0])  # release
        z_des = TABLE_Z + funnel(d_tgt)
        # do not travel sideways until high enough (avoids dragging cubes across the table)
        gate = float(np.clip(1.0 - (z_des - ee[2] - 0.02) / 0.03, 0.0, 1.0))
        return go(ee[:2] + to_tgt, z_des, -1.0, gate)

    if d_tgt < PLACE_TOL * 2.5 and cube[2] < TABLE_Z + 0.01:
        # placed: open and retreat straight up
        z_des = cube[2] + 0.10
        if w < 0.06:
            return np.array([0.0, 0.0, 0.0, 1.0])
        return go(ee[:2], z_des, 1.0)

    # reach for the cube
    d_ee = float(np.linalg.norm(cube[:2] - ee[:2]))
    if d_ee < 0.008 and abs(ee[2] - cube[2]) < 0.008:
        return np.array([0.0, 0.0, 0.0, -1.0])  # close
    z_des = cube[2] + funnel(d_ee)
    gate = float(np.clip(1.0 - (z_des - ee[2] - 0.02) / 0.03, 0.0, 1.0))
    grip = 1.0 if w < 0.075 or d_ee > 0.008 else 0.0
    return go(cube[:2], z_des, grip, gate)
