"""Close-up render of one hand + bottle from a saved trajectory step."""
import argparse
import numpy as np, pinocchio as pin, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from h2_ik import H2SharpaIK

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--step", type=int, default=-1); ap.add_argument("--side", default="left")
ap.add_argument("--bottle", type=float, nargs=3, default=(0.40, 0.18, 0.15)); ap.add_argument("--radius", type=float, default=0.033)
ap.add_argument("--out", default="out/closeup.png")
a = ap.parse_args()
ik = H2SharpaIK(); q = np.load(a.npz)["q_full"][a.step]
gm = pin.buildGeomFromUrdf(ik.model, "h2_sharpa.urdf", pin.GeometryType.VISUAL); gd = pin.GeometryData(gm)
pin.framesForwardKinematics(ik.model, ik.data, q); pin.updateGeometryPlacements(ik.model, ik.data, gm, gd, q)
c = ik.palm_pose(q, a.side).translation; b = np.array(a.bottle)
fig = plt.figure(figsize=(13, 4.5))
for k, (e, az, t) in enumerate(((0, -90 if a.side == "left" else 90, "outside"), (90, -90, "top"), (0, 0, "front (+x)"))):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    for go, M in zip(gm.geometryObjects, gd.oMg):
        if not go.name.startswith(a.side) or not go.meshPath: continue
        mesh = trimesh.load(go.meshPath, force="mesh"); w = (M.rotation @ (mesh.vertices * go.meshScale).T).T + M.translation
        if np.linalg.norm(w.mean(0) - c) > 0.2: continue
        col = "tab:red" if "thumb" in go.name else ("tab:blue" if any(f in go.name for f in ("index", "middle", "ring", "pinky")) else "0.6")
        ax.plot_trisurf(w[:, 0], w[:, 1], w[:, 2], triangles=mesh.faces, color=col, alpha=0.9, linewidth=0)
    th = np.linspace(0, 2 * np.pi, 30); T, Z = np.meshgrid(th, np.linspace(b[2] - 0.1, b[2] + 0.1, 8))
    ax.plot_surface(b[0] + a.radius * np.cos(T), b[1] + a.radius * np.sin(T), Z, color="tab:orange", alpha=0.3)
    ax.set_xlim(c[0] - 0.12, c[0] + 0.12); ax.set_ylim(c[1] - 0.12, c[1] + 0.12); ax.set_zlim(c[2] - 0.12, c[2] + 0.12)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(e, az); ax.set_title(t); ax.set_axis_off()
fig.savefig(a.out, dpi=110, bbox_inches="tight"); print(a.out)
