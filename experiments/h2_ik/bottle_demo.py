"""Scripted bimanual bottle grasp with IK -> joint trajectory.

Mode "two": each hand side-grasps its own bottle (palms face inward).
Mode "one": both palms clamp one large bottle from the left and right.

Phases: home -> pregrasp (offset along the palm normal) -> grasp -> close
fingers -> lift. Output: npz with time, 14 arm angles, 2x22 hand angles (Sharpa
SDK order) and per-step IK errors; optional keyframe PNGs.

Positions are in the pelvis frame (x forward, y left, z up), so a "table" is
whatever height you pass. Nothing here talks to the robot.
"""
import argparse
import os

import numpy as np
import pinocchio as pin

from h2_ik import SIDES, H2SharpaIK, PALM_OFFSET

HERE = os.path.dirname(os.path.abspath(__file__))


def palm_target(center, side, inward):
    """Palm frame at `center`, fingers forward (+x), palm normal facing `inward`
    (unit vector in the horizontal plane), thumb up."""
    n = np.asarray(inward, float); n /= np.linalg.norm(n)
    up = np.array([0.0, 0.0, 1.0])
    fingers = np.cross(up, n) if side == "left" else np.cross(n, up)
    # flange frame columns: x = palm normal, y = thumb side (left -y / right +y), z = fingers
    y = np.cross(fingers, n)
    R = np.column_stack([n, y, fingers])
    return pin.SE3(R, np.asarray(center, float))


def plan(mode, bottle_xy, z, bottle_radius, approach=0.10, lift=0.10, hz=30.0, clamp=0.0, max_close=1.0,
         seg_s=(2.0, 2.0, 1.5, 1.5, 2.0)):
    ik = H2SharpaIK()
    q0 = ik.neutral()
    # palm surface stands off the bottle axis by radius (+ small clearance)
    # clamp > 0 commands the palms that far *into* the bottle so the arm PD squeezes it
    standoff = bottle_radius + 0.005 - clamp
    goals = {}
    if mode == "two":
        for side, (bx, by) in zip(SIDES, bottle_xy):
            inward = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
            # bottle is grasped from the outside: palm sits outboard of the bottle
            center = np.array([bx, by, z]) - inward * standoff
            goals[side] = (center, inward, np.array([bx, by, z]))
    else:
        bx, by = bottle_xy[0]
        for side in SIDES:
            inward = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
            center = np.array([bx, by, z]) - inward * standoff
            goals[side] = (center, inward, np.array([bx, by, z]))

    def targets(offset_out=0.0, dz=0.0):
        return {s: palm_target(c - n * offset_out + np.array([0, 0, dz]), s, n) for s, (c, n, _) in goals.items()}

    keyframes = [("pregrasp", targets(approach), 0.0), ("grasp", targets(0.0), 0.0),
                 ("close", targets(0.0), 1.0), ("lift", targets(0.0, lift), 1.0)]

    T, Q, ERR, PHASE = [], [], [], []
    t, q = 0.0, q0.copy()
    start = {s: ik.palm_pose(q0, s) for s in SIDES}
    prev_alpha = 0.0
    closed, closure = {}, {}
    for (name, tgt, alpha), dur in zip(keyframes, seg_s[1:]):
        if alpha > 0 and not closed:
            # fingers close on the bottle from the grasp pose reached so far
            for side in SIDES:
                qc, closure[side] = ik.close_on_cylinder(q, side, goals[side][2], bottle_radius - clamp,
                                                            max_frac=max_close)
                closed[side] = ik.hand_angles(qc, side)
        n = max(2, int(round(dur * hz)))
        for k in range(1, n + 1):
            u = k / n
            s_ = 0.5 - 0.5 * np.cos(np.pi * u)  # smooth start/stop
            step_t = {side: pin.SE3.Interpolate(start[side], tgt[side], s_) for side in SIDES}
            q, info = ik.solve(q, step_t)
            a = prev_alpha + (alpha - prev_alpha) * s_
            for side in SIDES:
                q = ik.set_hand(q, side, closed.get(side, np.zeros(22)), a)
            t += 1.0 / hz
            T.append(t); Q.append(q.copy()); PHASE.append(name)
            ERR.append([info[sd][0] for sd in SIDES] + [info[sd][1] for sd in SIDES])
        start, prev_alpha = tgt, alpha
    return ik, np.array(T), np.array(Q), np.array(ERR), PHASE, closure


def collision_report(ik, Q, every=5):
    """Mesh self-collision along the trajectory (pairs touching at q=neutral are ignored)."""
    gm = pin.buildGeomFromUrdf(ik.model, os.path.join(HERE, "h2_sharpa.urdf"), pin.GeometryType.COLLISION)
    gm.addAllCollisionPairs()
    gd = pin.GeometryData(gm)
    pin.computeCollisions(ik.model, ik.data, gm, gd, ik.neutral(), False)
    ignore = {k for k, r in enumerate(gd.collisionResults) if r.isCollision()}
    hits = {}
    for i in range(0, len(Q), every):
        pin.computeCollisions(ik.model, ik.data, gm, gd, Q[i], False)
        for k, r in enumerate(gd.collisionResults):
            if k not in ignore and r.isCollision():
                cp = gm.collisionPairs[k]
                pair = (gm.geometryObjects[cp.first].name, gm.geometryObjects[cp.second].name)
                hits.setdefault(pair, i)
    return hits


def render(ik, q, bottles, radius, height, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh

    gm = pin.buildGeomFromUrdf(ik.model, os.path.join(HERE, "h2_sharpa.urdf"), pin.GeometryType.VISUAL)
    gd = pin.GeometryData(gm)
    pin.updateGeometryPlacements(ik.model, ik.data, gm, gd, q)
    fig = plt.figure(figsize=(10, 5))
    for k, (elev, azim) in enumerate(((20, -60), (85, -90))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        for go, M in zip(gm.geometryObjects, gd.oMg):
            if not go.meshPath or "leg" in go.name or "hip" in go.name or "knee" in go.name or "ankle" in go.name:
                continue
            mesh = trimesh.load(go.meshPath, force="mesh")
            v = mesh.vertices * go.meshScale
            if len(v) > 400:
                v = v[np.random.default_rng(0).choice(len(v), 400, replace=False)]
            w = (M.rotation @ v.T).T + M.translation
            hand = "sharpa" in go.meshPath or "wave" in go.meshPath
            ax.scatter(w[:, 0], w[:, 1], w[:, 2], s=0.4, c="tab:blue" if hand else "0.55")
        th = np.linspace(0, 2 * np.pi, 40)
        for bx, by, bz in bottles:
            for zz in (bz - height / 2, bz + height / 2):
                ax.plot(bx + radius * np.cos(th), by + radius * np.sin(th), zz, c="tab:orange")
        for side in SIDES:
            p = ik.palm_pose(q, side).translation
            ax.scatter(*p, c="red", s=20)
        ax.set_xlim(-0.1, 0.7); ax.set_ylim(-0.4, 0.4); ax.set_zlim(-0.2, 0.6)
        ax.set_box_aspect((0.8, 0.8, 0.8)); ax.view_init(elev, azim)
        ax.set_xlabel("x fwd"); ax.set_ylabel("y left"); ax.set_zlabel("z")
    fig.suptitle(title)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("two", "one"), default="two")
    ap.add_argument("--x", type=float, default=0.40, help="bottle x (pelvis frame), m")
    ap.add_argument("--y", type=float, default=0.18, help="mode two: bottles at +/-y (mode one: bottle on the midline)")
    ap.add_argument("--z", type=float, default=0.15, help="grasp height (pelvis frame), m")
    ap.add_argument("--radius", type=float, default=None, help="bottle radius, m")
    ap.add_argument("--clamp", type=float, default=None, help="palm squeeze depth, m (default 0.015 for mode one)")
    ap.add_argument("--max_close", type=float, default=None,
                    help="cap on finger closure, fraction of the wrap preset (default 1.0 two / 0.35 one)")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    args = ap.parse_args()
    radius = args.radius or (0.033 if args.mode == "two" else 0.08)
    max_close = args.max_close if args.max_close is not None else (1.0 if args.mode == "two" else 0.35)
    clamp = args.clamp if args.clamp is not None else (0.0 if args.mode == "two" else 0.015)
    bottle_xy = [(args.x, args.y), (args.x, -args.y)] if args.mode == "two" else [(args.x, 0.0)]

    os.makedirs(args.out, exist_ok=True)
    ik, T, Q, ERR, PHASE, closure = plan(args.mode, bottle_xy, args.z, radius, clamp=clamp, max_close=max_close)
    arm = np.concatenate([Q[:, ik.arm_q[s]] for s in SIDES], axis=1)
    hands = np.stack([Q[:, ik.hand_q[s]] for s in SIDES], axis=1)
    np.savez(os.path.join(args.out, f"bottle_{args.mode}.npz"), t=T, q_full=Q, arm=arm, hands=hands,
             arm_joint_names=np.array([n for n in ik.active_names]),
             q_names=np.array([ik.model.names[j] for j in range(1, ik.model.njoints)]), err=ERR, phase=np.array(PHASE))

    worst = ERR.max(axis=0)
    print("finger closure until bottle contact (fraction of wrap preset):",
          {s: {f: round(v, 2) for f, v in c.items()} for s, c in closure.items()})
    print(f"steps {len(T)}  duration {T[-1]:.1f}s")
    print(f"max IK error  pos L {worst[0]*1000:.1f} mm  R {worst[1]*1000:.1f} mm   rot L {np.degrees(worst[2]):.1f} deg  R {np.degrees(worst[3]):.1f} deg")
    lim = np.concatenate([ik.model.lowerPositionLimit[ik.active_q][None], ik.model.upperPositionLimit[ik.active_q][None]])
    margin = np.minimum(arm - lim[0], lim[1] - arm).min(axis=0)
    print("min joint-limit margin (deg):", {n.replace("_joint", ""): round(float(np.degrees(m_)), 1) for n, m_ in zip(ik.active_names, margin) if np.degrees(m_) < 10} or "all > 10")
    hits = collision_report(ik, Q)
    print("self-collisions:", hits or "none")

    bottles = [(bx, by, args.z) for bx, by in bottle_xy]
    for name in ("pregrasp", "grasp", "lift"):
        i = max(k for k, p in enumerate(PHASE) if p == name)
        render(ik, Q[i], bottles, radius, 0.20, os.path.join(args.out, f"{args.mode}_{name}.png"), f"{args.mode}: {name}  t={T[i]:.1f}s")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
