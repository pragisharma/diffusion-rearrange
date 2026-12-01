"""Receding-horizon execution shared by evaluation and the live demo.

A policy predicts HORIZON actions; the runner executes the first `k` of them
("action horizon") and then replans. Small k = frequent replanning = fast reaction to
a moved target but more model calls. k = HORIZON is the "finish the set sequence" case.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from .expert import Sequencer, expert_action, make_obs
from .models import HORIZON, OBS_HORIZON


class Runner:
    def __init__(self, policy, k: int = 8, replan_on_correction: bool = False, ddim_steps: int = 10, seed: int = 0):
        self.policy = policy  # nn.Module, or the string "expert"
        self.k = int(np.clip(k, 1, HORIZON))
        self.replan_on_correction = replan_on_correction
        self.ddim_steps = ddim_steps
        self.gen = torch.Generator().manual_seed(seed)
        self.seq = Sequencer()
        self.reset()

    def reset(self):
        self.seq.reset()
        self.queue: list[np.ndarray] = []
        self.plan = np.zeros((0, 4))  # last full predicted chunk (for visualisation)
        self.hist: list[np.ndarray] = []
        self.active = 0
        self.n_infer = 0
        self.infer_ms = 0.0
        self.last_infer_ms = 0.0
        self.replanned = False

    def notify_correction(self):
        """Called when a target moved. Only matters in event-triggered mode."""
        if self.replan_on_correction:
            self.queue = []

    def step(self, state: dict) -> np.ndarray:
        self.replanned = False
        prev = self.active
        self.active = self.seq.update(state)
        if self.active != prev:  # new cube: old plan and history are meaningless
            self.queue, self.hist = [], []
        if isinstance(self.policy, str):
            self.replanned = True
            return expert_action(state, self.active)
        obs = make_obs(state, self.active)
        self.hist.append(obs)
        self.hist = self.hist[-OBS_HORIZON:]
        if not self.queue:
            h = [self.hist[0]] * (OBS_HORIZON - len(self.hist)) + self.hist
            t0 = time.perf_counter()
            x = torch.from_numpy(np.stack(h))[None]
            chunk = self.policy.predict(x, steps=self.ddim_steps, generator=self.gen)[0].numpy()
            self.last_infer_ms = (time.perf_counter() - t0) * 1000
            self.infer_ms += self.last_infer_ms
            self.n_infer += 1
            self.plan = chunk
            self.queue = list(chunk[: self.k])
            self.replanned = True
        return self.queue.pop(0)
