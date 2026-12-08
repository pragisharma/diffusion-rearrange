"""Build the static, browser-only version of the demo into docs/ (served by GitHub Pages).

    python -m scripts.build_web            # then commit and push docs/ (see README)
    python -m scripts.build_web --out public   # or build elsewhere, e.g. to upload by hand
    python -m scripts.build_web --tests    # also write reference data for `node site/test.mjs`

Everything runs in the visitor's browser: the trained MLP and diffusion networks (weights
exported here, inference written in plain JavaScript), the scripted expert, and a light
kinematic stand-in for PyBullet (site/sim.js). No server, no build tools, no CDN.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pybullet_data
import torch

from rearrange.models import load_policy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PANDA = os.path.join(pybullet_data.getDataPath(), "franka_panda")


def export_robot() -> dict:
    """Kinematic chain + visual meshes of the Panda, from the URDF PyBullet loads."""
    root = ET.parse(os.path.join(PANDA, "panda.urdf")).getroot()
    vec = lambda e, k: [float(v) for v in e.get(k, "0 0 0").split()] if e is not None else [0.0, 0.0, 0.0]
    links = ["panda_link0"]
    joints = []
    for j in root.findall("joint"):
        o = j.find("origin")
        lim = j.find("limit")
        joints.append(dict(
            name=j.get("name"), type=j.get("type"), parent=links.index(j.find("parent").get("link")),
            xyz=vec(o, "xyz"), rpy=vec(o, "rpy"), axis=vec(j.find("axis"), "xyz") if j.find("axis") is not None else [0, 0, 1],
            lower=float(lim.get("lower", 0)) if lim is not None else 0.0, upper=float(lim.get("upper", 0)) if lim is not None else 0.0,
        ))
        links.append(j.find("child").get("link"))
    visuals = []
    for link in root.findall("link"):
        vis = link.find("visual")
        if vis is None or vis.find("geometry/mesh") is None:
            continue
        mesh = os.path.basename(vis.find("geometry/mesh").get("filename")).replace(".obj", "")
        if os.path.exists(os.path.join(PANDA, "meshes", "visual", mesh + ".obj")):
            visuals.append(dict(link=links.index(link.get("name")), mesh=mesh, xyz=vec(vis.find("origin"), "xyz"),
                                rpy=vec(vis.find("origin"), "rpy")))
    return dict(base=[-0.6, 0.0, 0.0], links=links, joints=joints, visuals=visuals, ee_link=links.index("panda_grasptarget"),
                neutral=[0.0, 0.41, 0.0, -1.85, 0.0, 2.26, 0.79])


def export_policy(name: str, out_dir: str) -> dict:
    """All tensors of a checkpoint in one little-endian float32 file + a JSON index."""
    pol = load_policy(os.path.join(ROOT, "checkpoints", f"{name}.pt"))
    sd = {k: v.detach().float().cpu().numpy() for k, v in pol.state_dict().items()}
    index, blobs, off = {}, [], 0
    for k, v in sd.items():
        index[k] = [off, list(v.shape)]
        blobs.append(v.astype("<f4").ravel())
        off += v.size
    np.concatenate(blobs).tofile(os.path.join(out_dir, f"{name}.bin"))
    meta = dict(kind=pol.name, tensors=index, floats=int(off))
    if pol.name == "mlp":
        meta["depth"] = sum(1 for k in sd if k.startswith("net.") and k.endswith(".weight"))
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump(meta, f)
    return dict(name=name, kind=pol.name, mb=round(off * 4 / 1e6, 2))


def reference_tests(robot: dict, path: str) -> None:
    """Values computed by PyTorch / PyBullet, for checking the JavaScript ports."""
    from rearrange.env import RearrangeEnv
    out = {}
    env = RearrangeEnv(1, seed=0)
    pc, body = env.pc, env.sim._bodies_idx["panda"]
    rng = np.random.default_rng(0)
    fk = []
    for _ in range(4):
        q = [float(rng.uniform(j["lower"], j["upper"])) for j in robot["joints"][:7]]
        f = float(rng.uniform(0, 0.04))
        for j, v in enumerate(q + [0, 0, f, f]):
            if j < pc.getNumJoints(body):
                pc.resetJointState(body, j, v)
        fk.append(dict(q=q, finger=f, poses=env.link_poses()))
    out["fk"] = fk
    env.close()
    pol_tests = {}
    for name in ("mlp", "diffusion"):
        pol = load_policy(os.path.join(ROOT, "checkpoints", f"{name}.pt"))
        d = np.load(os.path.join(ROOT, "data", "demos.npz"))
        obs = torch.from_numpy(d["obs"][[1000, 1001]][None]).float()  # one 2-frame history
        noise = torch.randn((1, 16, 4), generator=torch.Generator().manual_seed(1))
        if name == "diffusion":
            # same sampler as DiffusionPolicy.predict, but with the starting noise given
            cond = pol.norm.obs(obs)
            x, T = noise.clone(), pol.T
            ts = torch.linspace(T - 1, 0, 10).round().long().tolist()
            with torch.no_grad():
                eps0 = pol.net(noise, torch.tensor([ts[0]]), cond)
                for i, t in enumerate(ts):
                    ab = pol.alpha_bar[t]
                    eps = pol.net(x, torch.full((1,), t), cond)
                    x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1.2, 1.2)
                    x = x0 if i == len(ts) - 1 else pol.alpha_bar[ts[i + 1]].sqrt() * x0 + (1 - pol.alpha_bar[ts[i + 1]]).sqrt() * eps
            act = pol.norm.unact(x).clamp(-1, 1)
            pol_tests[name] = dict(obs=obs[0].tolist(), noise=noise[0].tolist(), eps0=eps0[0].tolist(), t0=ts[0], act=act[0].tolist())
        else:
            pol_tests[name] = dict(obs=obs[0].tolist(), act=pol.predict(obs)[0].tolist())
    out["policies"] = pol_tests
    with open(path, "w") as f:
        json.dump(out, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--out", default="docs", help="output folder (GitHub Pages serves /docs)")
    a = ap.parse_args()
    global OUT
    OUT = os.path.join(ROOT, a.out)
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    for sub in ("models", "meshes"):
        os.makedirs(os.path.join(OUT, sub))
    robot = export_robot()
    with open(os.path.join(OUT, "robot.json"), "w") as f:
        json.dump(robot, f)
    models = [export_policy(n, os.path.join(OUT, "models")) for n in ("mlp", "diffusion")]
    for v in robot["visuals"]:
        for ext in (".obj", ".mtl"):
            src = os.path.join(PANDA, "meshes", "visual", v["mesh"] + ext)
            if os.path.exists(src):
                with open(src) as f:  # drop stray "l" (line) records: three.js would draw the whole part as lines
                    lines = [ln for ln in f if not (ext == ".obj" and ln.startswith("l "))]
                with open(os.path.join(OUT, "meshes", os.path.basename(src)), "w") as f:
                    f.writelines(lines)
    shutil.copy(os.path.join(PANDA, "meshes", "visual", "colors.png"), os.path.join(OUT, "meshes"))  # texture the .mtl files use
    shutil.copytree(os.path.join(ROOT, "web", "vendor"), os.path.join(OUT, "vendor"))
    for f in os.listdir(os.path.join(ROOT, "site")):
        if f.endswith((".html", ".js", ".css")):
            shutil.copy(os.path.join(ROOT, "site", f), OUT)
    open(os.path.join(OUT, ".nojekyll"), "w").close()  # serve files as they are
    if a.tests:
        reference_tests(robot, os.path.join(ROOT, "site", "test", "reference.json"))
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    print(f"{a.out}/ ready: {size / 1e6:.1f} MB; models {models}")


if __name__ == "__main__":
    main()
