"""Bimanual IK for H2 + two Sharpa Wave hands (Pinocchio, damped least squares).

Base (pelvis) is fixed, legs are held at their nominal values, and only the
7-DoF arms (optionally the 3 waist joints) are solved. Hand fingers are set
directly from grasp presets; they are not part of the IK.
"""
import os

import numpy as np
import pinocchio as pin

HERE = os.path.dirname(os.path.abspath(__file__))
SIDES = ("left", "right")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw")
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

# Sharpa SDK joint order (index 0..21), same as the URDF order and the table in
# H2_Sharpa_Hands_Guide.md.
HAND_JOINTS = ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
               "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
               "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
               "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
               "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP")

# Grasp frame relative to <side>_hand_flange: on the palm surface (+x = 25 mm),
# 30 mm short of the MCP knuckles along the fingers (+z). A bottle placed here
# (axis offset by its radius along the palm normal) touches the palm.
# Approximate; check against the meshes / real hand.
PALM_OFFSET = np.array([0.025, 0.0, 0.095])

# Radians, SDK order. "wrap" is the direction/limit of a cylindrical power
# grasp; close_on_cylinder() moves each finger along it only until contact.
# Untuned: check in simulation with contacts before real use.
HAND_PRESETS = {
    "open": np.zeros(22),
    "wrap": np.radians([95, 0, 45, 0, 60,
                        85, 0, 95, 70,
                        85, 0, 95, 70,
                        85, 0, 95, 70,
                        0, 85, 0, 95, 70]),
}


class H2SharpaIK:
    def __init__(self, urdf=os.path.join(HERE, "h2_sharpa.urdf"), use_waist=False):
        self.model = pin.buildModelFromUrdf(urdf)
        self.data = self.model.createData()
        m = self.model
        for side in SIDES:
            flange = m.getFrameId(f"{side}_hand_flange")
            fr = m.frames[flange]
            m.addFrame(pin.Frame(f"{side}_palm", fr.parentJoint, flange,
                                 fr.placement * pin.SE3(np.eye(3), PALM_OFFSET), pin.FrameType.OP_FRAME))
        self.data = m.createData()

        self.arm_q = {s: [self._qidx(f"{s}_{j}_joint") for j in ARM_JOINTS] for s in SIDES}
        self.hand_q = {s: [self._qidx(f"{s}_{j}") for j in HAND_JOINTS] for s in SIDES}
        names = [f"{s}_{j}_joint" for s in SIDES for j in ARM_JOINTS] + (list(WAIST_JOINTS) if use_waist else [])
        self.active_names = names
        self.active_q = np.array([self._qidx(n) for n in names])
        self.active_v = np.array([m.joints[m.getJointId(n)].idx_v for n in names])
        self.lo = m.lowerPositionLimit[self.active_q]
        self.hi = m.upperPositionLimit[self.active_q]
        self.palm = {s: m.getFrameId(f"{s}_palm") for s in SIDES}

    def _qidx(self, joint_name):
        jid = self.model.getJointId(joint_name)
        assert jid < self.model.njoints, f"no joint {joint_name}"
        return self.model.joints[jid].idx_q

    def neutral(self):
        """Forearms forward, elbows bent ~90 deg (H2 zero pose), hands open."""
        return pin.neutral(self.model)

    def palm_pose(self, q, side):
        pin.framesForwardKinematics(self.model, self.data, q)
        return self.data.oMf[self.palm[side]].copy()

    def set_hand(self, q, side, preset_or_angles, alpha=1.0):
        target = HAND_PRESETS[preset_or_angles] if isinstance(preset_or_angles, str) else np.asarray(preset_or_angles)
        q = q.copy()
        idx = self.hand_q[side]
        lo, hi = self.model.lowerPositionLimit[idx], self.model.upperPositionLimit[idx]
        q[idx] = np.clip(alpha * target, lo, hi)
        return q

    def hand_angles(self, q, side):
        """22 joint angles for <side> in Sharpa SDK order."""
        return q[self.hand_q[side]].copy()

    def _finger_points(self):
        """Sampled collision-mesh vertices per finger link, in link-local coordinates."""
        if getattr(self, "_fpts", None) is None:
            import trimesh
            gm = pin.buildGeomFromUrdf(self.model, os.path.join(HERE, "h2_sharpa.urdf"), pin.GeometryType.COLLISION)
            rng = np.random.default_rng(0)
            self._fpts = {}
            for go in gm.geometryObjects:
                fid = go.parentFrame
                name = self.model.frames[fid].name
                if not any(f in name for f in ("thumb", "index", "middle", "ring", "pinky")):
                    continue
                v = trimesh.load(go.meshPath, force="mesh").vertices * go.meshScale
                if len(v) > 150:
                    v = v[rng.choice(len(v), 150, replace=False)]
                pts = (go.placement.rotation @ v.T).T + go.placement.translation
                self._fpts.setdefault(fid, []).append(pts)
            self._fpts = {k: np.vstack(v) for k, v in self._fpts.items()}
        return self._fpts

    def close_on_cylinder(self, q, side, axis_point, radius, axis_dir=(0, 0, 1),
                          preset="wrap", clearance=0.002, steps=50, max_frac=1.0):
        """Close each finger along `preset` until it touches a cylinder
        (bottle). Returns (q, per-finger closure fraction in [0, 1])."""
        m, d = self.model, self.data
        a = np.asarray(axis_dir, float); a /= np.linalg.norm(a)
        c = np.asarray(axis_point, float)
        target = HAND_PRESETS[preset]
        pts = self._finger_points()
        q = q.copy()
        frac = {}
        q, frac["thumb"] = self._oppose_thumb(q, side, c, a, radius, clearance)
        for finger in ("index", "middle", "ring", "pinky"):
            jsel = [k for k, j in enumerate(HAND_JOINTS) if j.startswith(finger)]
            qidx = [self.hand_q[side][k] for k in jsel]
            fids = [f for f in pts if m.frames[f].name.startswith(f"{side}_{finger}")]
            best = 0.0
            for s in np.linspace(0, max_frac, steps + 1)[1:]:
                q[qidx] = s * target[jsel]
                pin.framesForwardKinematics(m, d, q)
                hit = False
                for f in fids:
                    w = (d.oMf[f].rotation @ pts[f].T).T + d.oMf[f].translation
                    r = w - c
                    radial = np.linalg.norm(r - np.outer(r @ a, a), axis=1)
                    if (radial < radius + clearance).any():
                        hit = True
                        break
                if hit:
                    break
                best = s
            q[qidx] = best * target[jsel]
            frac[finger] = best
        return q, frac

    def _thumb_self_pairs(self, side, q):
        """Collision pairs between the thumb and the rest of the same hand
        (pairs already touching at `q`, e.g. adjacent links, are skipped)."""
        if not hasattr(self, "_gm"):
            self._gm = pin.buildGeomFromUrdf(self.model, os.path.join(HERE, "h2_sharpa.urdf"), pin.GeometryType.COLLISION)
            self._gm.addAllCollisionPairs()
            self._gd = pin.GeometryData(self._gm)
        gm, gd = self._gm, self._gd
        pin.framesForwardKinematics(self.model, self.data, self.neutral())
        pin.updateGeometryPlacements(self.model, self.data, gm, gd)
        pairs = []
        for k, cp in enumerate(gm.collisionPairs):
            a, b = gm.geometryObjects[cp.first].name, gm.geometryObjects[cp.second].name
            if not (a.startswith(side) and b.startswith(side)) or (("thumb" in a) == ("thumb" in b)):
                continue
            if not pin.computeCollision(gm, gd, k):
                pairs.append(k)
        return gm, gd, pairs

    def _oppose_thumb(self, q, side, c, a, radius, clearance, n=7):
        """Grid-search the 5 thumb joints for a pose that touches the bottle on
        the side away from the palm without penetrating it. Returns (q, score)
        where score is how far around the bottle the thumb tip reaches (0..1)."""
        m, d = self.model, self.data
        pts = self._finger_points()
        jsel = [k for k, j in enumerate(HAND_JOINTS) if j.startswith("thumb")]
        qidx = [self.hand_q[side][k] for k in jsel]
        fids = [f for f in pts if m.frames[f].name.startswith(f"{side}_thumb")]
        tip = m.getFrameId(f"{side}_thumb_fingertip")
        lo, hi = m.lowerPositionLimit[qidx], m.upperPositionLimit[qidx]
        gm, gd, pairs = self._thumb_self_pairs(side, q)
        pin.framesForwardKinematics(m, d, q)
        palm_n = d.oMf[self.palm[side]].rotation[:, 0]  # flange +x = palm normal
        grids = [np.linspace(lo[k], hi[k], n) for k in range(5)]
        best, best_q = -np.inf, q[qidx].copy()
        qt = q.copy()
        for g0 in grids[0]:
            for g1 in grids[1][::2]:
                for g2 in grids[2]:
                    for g4 in grids[4][::2]:
                        qt[qidx] = (g0, g1, g2, 0.0, g4)
                        pin.framesForwardKinematics(m, d, qt)
                        pen = False
                        for f in fids:
                            w = (d.oMf[f].rotation @ pts[f].T).T + d.oMf[f].translation
                            r = w - c
                            if (np.linalg.norm(r - np.outer(r @ a, a), axis=1) < radius + clearance).any():
                                pen = True
                                break
                        if pen:
                            continue
                        pin.updateGeometryPlacements(m, d, gm, gd)
                        if any(pin.computeCollision(gm, gd, k) for k in pairs):
                            continue
                        r = d.oMf[tip].translation - c
                        radial = r - (r @ a) * a
                        gap = np.linalg.norm(radial) - radius
                        wrap = float(radial @ palm_n) / max(np.linalg.norm(radial), 1e-9)  # +1 = far side
                        score = wrap - 20.0 * max(gap - 0.01, 0.0)
                        if score > best:
                            best, best_q = score, qt[qidx].copy()
        q = q.copy()
        q[qidx] = best_q
        return q, round(float(best), 2)

    def solve(self, q_init, targets, iters=200, tol=(1e-3, 1e-2), damping=1e-3,
              rot_weight=0.5, posture_weight=1e-3, step=0.5):
        """targets: {side: pin.SE3 of <side>_palm in the pelvis frame}.

        Returns (q, info) where info[side] = (position error m, rotation error rad).
        """
        m, d = self.model, self.data
        q = q_init.copy()
        q_ref = q_init[self.active_q].copy()
        W = np.diag([1, 1, 1, rot_weight, rot_weight, rot_weight])
        for _ in range(iters):
            pin.computeJointJacobians(m, d, q)
            pin.updateFramePlacements(m, d)
            errs, jacs, done = [], [], True
            for side, T in targets.items():
                fid = self.palm[side]
                dM = d.oMf[fid].actInv(T)
                e = pin.log6(dM).vector  # local frame error
                if np.linalg.norm(e[:3]) > tol[0] or np.linalg.norm(e[3:]) > tol[1]:
                    done = False
                J = pin.getFrameJacobian(m, d, fid, pin.LOCAL)[:, self.active_v]
                J = -pin.Jlog6(dM.inverse()) @ J
                errs.append(W @ e)
                jacs.append(W @ J)
            if done:
                break
            e = np.concatenate(errs)
            J = np.vstack(jacs)
            n = J.shape[1]
            H = J.T @ J + (damping + posture_weight) * np.eye(n)
            g = -J.T @ e + posture_weight * (q_ref - q[self.active_q])
            dq = np.linalg.solve(H, g)
            qa = np.clip(q[self.active_q] + step * dq, self.lo, self.hi)
            q[self.active_q] = qa
        info = {}
        pin.framesForwardKinematics(m, d, q)
        for side, T in targets.items():
            e = pin.log6(d.oMf[self.palm[side]].actInv(T)).vector
            info[side] = (float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:])))
        return q, info
