"""Compose H2 + two Sharpa Wave hands into one URDF.

The H2 hand_link frames are the mount points. Their stock visual/collision
(H2's own hand) is dropped and a Sharpa Wave "with_flange" hand is attached
with MOUNT_XYZ / MOUNT_RPY.

The mount transform is a placeholder: it puts the flange on hand_link with
fingers along +x (the forearm direction) and the palm facing the body midline
when the arm hangs. Measure the real adapter plate + wrist-camera bracket and
replace these values before trusting contact or camera geometry.
"""
import argparse
import copy
import math
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
H2_DIR = os.path.join(HERE, "third_party/unitree_ros/robots/h2_description")
SHARPA_DIR = os.path.join(HERE, "third_party/sharpa-urdf-usd-xml/wave_01")

# hand_link -> <side>_hand_flange, per side. In the Sharpa flange frame the
# fingers point +z, the palm normal is +x and the thumb sits on -y (left) /
# +y (right). These rotations map fingers -> hand_link +x, palm -> body
# midline, thumb -> +z (up when the forearm points forward at q = 0).
MOUNT_XYZ = {"left": (0.0, 0.0, 0.0), "right": (0.0, 0.0, 0.0)}
MOUNT_RPY = {"left": (-math.pi / 2, 0.0, -math.pi / 2), "right": (math.pi / 2, 0.0, math.pi / 2)}

# Wrist camera (SENSING SG3S-ISX031C-GMSL2F-H190XA, body 25 x 25 x 18.6 mm) on a
# clamp around the Sharpa wrist ring. Pose of the lens optical centre in
# <side>_hand_link (x along the fingers, z = thumb side), view axis = +x pitched
# toward the hand. Estimated from photos -- measure and replace. The Isaac sim
# camera uses these same numbers.
WRIST_CAM_XYZ = (0.0, 0.0, 0.085)
WRIST_CAM_PITCH_DEG = 10.0
CAM_BODY = (0.0186, 0.025, 0.025)  # depth (along view axis), width, height
LENS_R, LENS_L = 0.008, 0.010


def _box_link(root, name, size, xyz=(0, 0, 0), rpy=(0, 0, 0), mass=0.02, color=(0.1, 0.1, 0.1)):
    link = ET.SubElement(root, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value=str(mass))
    ET.SubElement(inertial, "inertia", ixx="1e-6", iyy="1e-6", izz="1e-6", ixy="0", ixz="0", iyz="0")
    for tag in ("visual", "collision"):
        el = ET.SubElement(link, tag)
        ET.SubElement(el, "origin", xyz=" ".join(map(str, xyz)), rpy=" ".join(map(str, rpy)))
        g = ET.SubElement(ET.SubElement(el, "geometry"), "box", size=" ".join(map(str, size)))
        if tag == "visual":
            m = ET.SubElement(el, "material", name="cam_black")
            ET.SubElement(m, "color", rgba=" ".join(map(str, color + (1.0,))))
    return link


def _add_wrist_camera(root, side):
    """Camera body + lens + clamp arm as visual/collision geometry on <side>_hand_link."""
    pitch = math.radians(WRIST_CAM_PITCH_DEG)
    cam = _box_link(root, f"{side}_wrist_cam_link", CAM_BODY, xyz=(-LENS_L - CAM_BODY[0] / 2, 0, 0))
    lens = ET.SubElement(cam, "visual")
    ET.SubElement(lens, "origin", xyz=f"{-LENS_L / 2} 0 0", rpy=f"0 {math.pi / 2} 0")
    ET.SubElement(ET.SubElement(lens, "geometry"), "cylinder", radius=str(LENS_R), length=str(LENS_L))
    lc = ET.SubElement(cam, "collision")
    ET.SubElement(lc, "origin", xyz=f"{-LENS_L / 2} 0 0", rpy=f"0 {math.pi / 2} 0")
    ET.SubElement(ET.SubElement(lc, "geometry"), "cylinder", radius=str(LENS_R), length=str(LENS_L))
    j = ET.SubElement(root, "joint", name=f"{side}_wrist_cam_joint", type="fixed")
    ET.SubElement(j, "origin", xyz=" ".join(map(str, WRIST_CAM_XYZ)), rpy=f"0 {pitch} 0")
    ET.SubElement(j, "parent", link=f"{side}_hand_link")
    ET.SubElement(j, "child", link=f"{side}_wrist_cam_link")
    # clamp arm: from the Sharpa wrist ring (r ~ 22 mm) out to the middle of the camera body
    x = WRIST_CAM_XYZ[0] - LENS_L - CAM_BODY[0] / 2
    z0, z1 = 0.022, WRIST_CAM_XYZ[2] + CAM_BODY[2] / 2
    _box_link(root, f"{side}_wrist_cam_clamp", (0.01, 0.02, z1 - z0), xyz=(x, 0, (z0 + z1) / 2), mass=0.03)
    j = ET.SubElement(root, "joint", name=f"{side}_wrist_cam_clamp_joint", type="fixed")
    ET.SubElement(j, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(j, "parent", link=f"{side}_hand_link")
    ET.SubElement(j, "child", link=f"{side}_wrist_cam_clamp")


def _abs_mesh_paths(root, base_dir, package_dirs):
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename")
        if fn.startswith("package://"):
            pkg, rel = fn[len("package://"):].split("/", 1)
            fn = os.path.join(package_dirs[pkg], rel)
        elif not os.path.isabs(fn):
            fn = os.path.join(base_dir, fn)
        mesh.set("filename", fn)


def build(out_path, mount_xyz=MOUNT_XYZ, mount_rpy=MOUNT_RPY, wrist_cams=True):
    h2 = ET.parse(os.path.join(H2_DIR, "H2.urdf")).getroot()
    _abs_mesh_paths(h2, H2_DIR, {})
    h2.set("name", "h2_sharpa")

    for side in ("left", "right"):
        hand_link = h2.find(f"link[@name='{side}_hand_link']")
        for tag in ("visual", "collision"):
            for el in hand_link.findall(tag):
                hand_link.remove(el)

        pkg = f"{side}_sharpa_wave"
        hand = ET.parse(os.path.join(SHARPA_DIR, pkg, f"{pkg}_with_flange.urdf")).getroot()
        _abs_mesh_paths(hand, os.path.join(SHARPA_DIR, pkg), {pkg: os.path.join(SHARPA_DIR, pkg)})
        for el in hand:
            if el.tag in ("link", "joint"):
                h2.append(copy.deepcopy(el))

        mount = ET.SubElement(h2, "joint", name=f"{side}_sharpa_mount_joint", type="fixed")
        ET.SubElement(mount, "origin", xyz=" ".join(map(str, mount_xyz[side])),
                      rpy=" ".join(map(str, mount_rpy[side])))
        ET.SubElement(mount, "parent", link=f"{side}_hand_link")
        ET.SubElement(mount, "child", link=f"{side}_hand_flange")
        if wrist_cams:
            _add_wrist_camera(h2, side)

    ET.indent(h2)
    ET.ElementTree(h2).write(out_path, xml_declaration=True, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "h2_sharpa.urdf"))
    ap.add_argument("--no_wrist_cams", action="store_true")
    a = ap.parse_args()
    print(build(a.out, wrist_cams=not a.no_wrist_cams))
