"""Interactive demo server.

    python -m server.app            # then open http://localhost:8765

The simulation runs in a background thread at 25 Hz. The browser receives the scene
over a WebSocket, renders it with three.js, and sends back target drags and settings.
"""
from __future__ import annotations

import asyncio
import os
import queue
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager

import numpy as np
import pybullet_data
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from rearrange.env import COLORS, CUBE, MAX_OBJECTS, SUCCESS_TOL, X_RANGE, Y_RANGE, RearrangeEnv
from rearrange.expert import all_placed
from rearrange.models import HORIZON, load_policy
from rearrange.runner import Runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANDA_DIR = os.path.join(pybullet_data.getDataPath(), "franka_panda")
DT = 0.04


def panda_visuals(env: RearrangeEnv) -> list[dict]:
    """Mesh + offset for every Panda link that has a visual, keyed by index into link_poses()."""
    body = env.sim._bodies_idx["panda"]
    idx = {"panda_link0": 0}
    for j in range(env.pc.getNumJoints(body)):
        idx[env.pc.getJointInfo(body, j)[12].decode()] = j + 1
    out = []
    for link in ET.parse(os.path.join(PANDA_DIR, "panda.urdf")).getroot().findall("link"):
        vis = link.find("visual")
        if vis is None or vis.find("geometry/mesh") is None:
            continue
        origin = vis.find("origin")
        xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0, 0, 0]
        rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0, 0, 0]
        mesh = os.path.basename(vis.find("geometry/mesh").get("filename")).replace(".obj", "")
        if os.path.exists(os.path.join(PANDA_DIR, "meshes", "visual", mesh + ".obj")):
            out.append({"link": idx[link.get("name")], "mesh": mesh, "xyz": xyz, "rpy": rpy})
    return out


class Sim(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        torch.set_num_threads(2)
        self.env = RearrangeEnv(2, seed=int(time.time()))
        self.policies = {"expert": "expert"}
        for name in ("mlp", "diffusion"):
            path = os.path.join(ROOT, "checkpoints", f"{name}.pt")
            if os.path.exists(path):
                try:
                    self.policies[name] = load_policy(path)
                except Exception as e:  # e.g. a checkpoint from an older observation layout
                    print(f"could not load {path}: {e}")
        self.policy = "diffusion" if "diffusion" in self.policies else "expert"
        self.k, self.event, self.paused = 8, False, False
        self.cmds: queue.Queue = queue.Queue()
        self.events: list[dict] = []
        self.event_id = 0
        self.latest: dict = {}
        self.visuals = panda_visuals(self.env)
        self._new_runner()
        self._new_episode()

    # ------------------------------------------------------------- helpers
    def log(self, msg: str):
        self.event_id += 1
        t = self.env.t * DT
        self.events = (self.events + [{"id": self.event_id, "t": round(t, 2), "msg": msg}])[-200:]
        print(f"[{t:6.2f}s] {msg}", flush=True)

    def _new_runner(self):
        self.runner = Runner(self.policies[self.policy], k=self.k, replan_on_correction=self.event, seed=int(time.time()))

    def _new_episode(self):
        self.done_t = None
        self.corr = None  # {"t": step, "delay": steps or None, "recovery": steps or None}
        self.n_corr = 0
        self.was_placed = [False] * self.env.n
        self.trail: list[list[float]] = []
        self.log(f"new scene: {self.env.n} cube(s), policy={self.policy}, action horizon k={self.k}"
                 f"{', replan on correction' if self.event else ''}")

    def _handle(self, c: dict):
        kind = c.get("type")
        if kind == "target":
            i = int(c["i"])
            if 0 <= i < self.env.n:
                self.env.set_target(i, (float(c["x"]), float(c["y"])))
                self.runner.notify_correction()
                if c.get("final"):
                    self.n_corr += 1
                    self.corr = {"t": self.env.t, "delay": None, "recovery": None, "cube": i}
                    self.done_t = None
                    tx, ty = self.env.targets[i, :2]
                    self.log(f"CORRECTION #{self.n_corr}: target {i + 1} moved to ({tx:+.2f}, {ty:+.2f})")
        elif kind == "reset":
            self.env.reset(int(c.get("n", self.env.n)), seed=int(time.time() * 1000) % 2**31)
            self._new_runner()
            self._new_episode()
        elif kind == "config":
            if c.get("policy") in self.policies:
                self.policy = c["policy"]
            self.k = int(np.clip(c.get("k", self.k), 1, HORIZON))
            self.event = bool(c.get("event", self.event))
            active = self.runner.seq.active
            self._new_runner()
            self.runner.seq.active = self.runner.active = active
            self.log(f"settings: policy={self.policy}, k={self.k}, replan on correction={'on' if self.event else 'off'}")
        elif kind == "pause":
            self.paused = bool(c["paused"])
        elif kind == "nudge":  # random 10 cm correction, for hands-free demos
            i = int(np.random.randint(self.env.n))
            ang = np.random.uniform(0, 2 * np.pi)
            xy = self.env.targets[i, :2] + 0.10 * np.array([np.cos(ang), np.sin(ang)])
            xy = np.clip(xy, [X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
            self._handle({"type": "target", "i": i, "x": xy[0], "y": xy[1], "final": True})

    # ---------------------------------------------------------------- loop
    def _tick(self):
        env, r = self.env, self.runner
        s = env.state()
        if self.policy != "expert" and all_placed(s):
            # Task supervisor: once everything is in place the arm waits (gripper open)
            # until a target moves again, instead of letting the policy fidget.
            a, r.queue, r.replanned = np.array([0.0, 0.0, 0.0, 1.0]), [], False
        else:
            a = r.step(s)
        if r.replanned and self.corr and self.corr["delay"] is None:
            self.corr["delay"] = env.t - self.corr["t"]
            if self.policy != "expert":
                self.log(f"replanned {self.corr['delay']} step(s) = {self.corr['delay'] * DT * 1000:.0f} ms after the correction")
        env.step(a)
        s = env.state()
        err = np.linalg.norm(s["cubes"][:, :2] - s["targets"][:, :2], axis=1)
        placed = [bool(e < SUCCESS_TOL and c[2] < CUBE) for e, c in zip(err, s["cubes"])]
        for i, (was, now) in enumerate(zip(self.was_placed, placed)):
            if now and not was and not (r.active == i and s["width"] < 0.06):
                self.log(f"cube {i + 1} placed, error {err[i] * 1000:.1f} mm")
                self.was_placed[i] = True
            elif was and not now:
                self.was_placed[i] = False
        if self.done_t is None and all_placed(s):
            self.done_t = env.t
            msg = f"ARRANGEMENT COMPLETE at {env.t * DT:.2f}s, max error {err.max() * 1000:.1f} mm, {r.n_infer} model calls"
            if self.corr and self.corr["recovery"] is None:
                self.corr["recovery"] = env.t - self.corr["t"]
                msg += f", recovered {self.corr['recovery'] * DT:.2f}s after the correction"
            self.log(msg)
        self.trail = (self.trail + [[round(float(v), 4) for v in s["ee"]]])[-60:]

    def snapshot(self) -> dict:
        env, r = self.env, self.runner
        s = env.state()
        err = np.linalg.norm(s["cubes"][:, :2] - s["targets"][:, :2], axis=1)
        # predicted hand path: integrate the actions that are still queued for execution
        pts, p = [], s["ee"].copy()
        for a in r.queue:
            p = p + np.asarray(a[:3]) * 0.05
            pts.append([round(float(v), 4) for v in p])
        rd = lambda poses: [[round(float(v), 4) for v in q] for q in poses]
        return {
            "t": env.t, "time": round(env.t * DT, 2), "links": rd(env.link_poses()), "cubes": rd(env.cube_poses()),
            "targets": rd(s["targets"][:, :2]), "err": [round(float(e), 4) for e in err],
            "placed": [bool(e < SUCCESS_TOL) for e in err], "active": int(r.active), "plan": pts, "trail": self.trail,
            "policy": self.policy, "k": self.k, "event": self.event, "paused": self.paused,
            "done": self.done_t is not None, "done_time": None if self.done_t is None else round(self.done_t * DT, 2),
            "n_infer": r.n_infer, "infer_ms": round(r.infer_ms / max(r.n_infer, 1), 2), "n_corr": self.n_corr,
            "corr": None if not self.corr else {
                "cube": self.corr["cube"],
                "delay_ms": None if self.corr["delay"] is None else round(self.corr["delay"] * DT * 1000),
                "recovery_s": None if self.corr["recovery"] is None else round(self.corr["recovery"] * DT, 2)},
            "events": self.events[-40:],
        }

    def run(self):
        nxt = time.perf_counter()
        while True:
            while not self.cmds.empty():
                try:
                    self._handle(self.cmds.get_nowait())
                except Exception as e:  # a bad message must not kill the simulation
                    print("bad command:", e)
            if not self.paused:
                self._tick()
            self.latest = self.snapshot()
            nxt += DT
            time.sleep(max(0.0, nxt - time.perf_counter()))
            nxt = max(nxt, time.perf_counter() - 0.2)


sim: Sim | None = None


@asynccontextmanager
async def lifespan(_app):
    global sim
    sim = Sim()
    sim.start()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "index.html"))


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    await sock.send_json({
        "type": "init", "visuals": sim.visuals, "colors": COLORS, "cube": CUBE, "max_objects": MAX_OBJECTS,
        "policies": list(sim.policies), "horizon": HORIZON, "tol": SUCCESS_TOL,
        "bounds": {"x": [X_RANGE[0] - 0.02, X_RANGE[1] + 0.02], "y": [Y_RANGE[0] - 0.02, Y_RANGE[1] + 0.02]},
    })

    async def sender():
        last = -1
        while True:
            snap = sim.latest
            if snap and (snap["t"] != last or snap["paused"]):
                last = snap["t"]
                await sock.send_json(snap)
            await asyncio.sleep(DT / 2)

    task = asyncio.create_task(sender())
    try:
        while True:
            sim.cmds.put(await sock.receive_json())
    except WebSocketDisconnect:
        pass
    finally:
        task.cancel()


app.mount("/meshes", StaticFiles(directory=os.path.join(PANDA_DIR, "meshes", "visual")), name="meshes")
app.mount("/", StaticFiles(directory=os.path.join(ROOT, "web")), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8765)), log_level="warning")
