"""Relative, individually clutched PICO wrist targets for H2 correction."""
import numpy as np


# OpenXR axes expressed in the robot's world-axis convention. The controller
# room axes are mapped to robot axes. Only controller displacement since the
# grip press is used, so a head turn cannot move the robot arm.
ROBOT_FROM_OPENXR = np.array([[0., 0., -1., 0.],
                              [-1., 0., 0., 0.],
                              [0., 1., 0., 0.],
                              [0., 0., 0., 1.]])
OPENXR_FROM_ROBOT = ROBOT_FROM_OPENXR.T


def rotation_angle(a, b):
    cosine = (np.trace(a.T @ b) - 1.) / 2.
    return float(np.arccos(np.clip(cosine, -1., 1.)))


def controller_world_pose(raw):
    pose = np.asarray(raw, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-3) or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.03) or
            np.linalg.det(pose[:3, :3]) < 0.95):
        raise ValueError("PICO controller pose invalid")
    return ROBOT_FROM_OPENXR @ pose @ OPENXR_FROM_ROBOT


class RelativeClutch:
    """Press captures both poses; release freezes and permits a new anchor.

    The first grip press is ignored until the grip has been observed released
    after entering human control. This prevents a held grip crossing the
    explicit ready boundary from moving an arm.
    """
    PRESS = 0.65
    RELEASE = 0.35
    MAX_TRANSLATION = 0.25
    MAX_SAMPLE_TRANSLATION = 0.08
    MAX_SAMPLE_ROTATION = np.deg2rad(35.)
    MAX_RELATIVE_ROTATION = np.deg2rad(90.)

    def __init__(self):
        self.armed = False
        self.engaged = False
        self.controller_anchor = None
        self.last_controller = None
        self.robot_anchor = None
        self.grasp_anchor = 0.0
        self.trigger_anchor = 0.0

    def reset(self):
        self.__init__()

    def update(self, grip, controller, robot, grasp, trigger):
        """Return (target pose, target grasp, engaged, new_press).

        `robot` is measured FK when released, and measured FK at a new press.
        When engaged, the caller supplies measured FK but the anchor remains
        fixed. The target is bounded relative to that anchor.
        """
        level = float(grip)
        if (not np.isfinite(level) or not np.isfinite(trigger) or
                not np.isfinite(grasp) or not np.isfinite(robot).all()):
            raise ValueError("PICO grip or arm feedback invalid")
        if level <= self.RELEASE:
            self.armed = True
            self.engaged = False
            return np.asarray(robot, float).copy(), float(grasp), False, False
        if not self.engaged:
            if not self.armed or level < self.PRESS:
                return np.asarray(robot, float).copy(), float(grasp), False, False
            self.controller_anchor = controller_world_pose(controller)
            self.last_controller = self.controller_anchor.copy()
            self.robot_anchor = np.asarray(robot, float).copy()
            self.grasp_anchor = float(grasp)
            self.trigger_anchor = float(trigger)
            self.engaged = True
            self.armed = False
            return self.robot_anchor.copy(), float(grasp), True, True
        current = controller_world_pose(controller)
        if (np.linalg.norm(current[:3, 3] - self.last_controller[:3, 3]) > self.MAX_SAMPLE_TRANSLATION or
                rotation_angle(self.last_controller[:3, :3], current[:3, :3]) > self.MAX_SAMPLE_ROTATION or
                rotation_angle(self.controller_anchor[:3, :3], current[:3, :3]) > self.MAX_RELATIVE_ROTATION):
            raise ValueError("PICO controller tracking jump or rotation limit")
        self.last_controller = current.copy()
        origin = self.controller_anchor
        target = self.robot_anchor.copy()
        # Both positions are already expressed in the robot world-axis
        # convention. Rotating this displacement through the controller and
        # wrist frames can turn an upward hand motion into a sideways target.
        world_delta = current[:3, 3] - origin[:3, 3]
        delta_size = np.linalg.norm(world_delta)
        if delta_size > self.MAX_TRANSLATION:
            world_delta *= self.MAX_TRANSLATION / delta_size
        target[:3, 3] += world_delta
        target[:3, :3] = self.robot_anchor[:3, :3] @ origin[:3, :3].T @ current[:3, :3]
        grasp_target = np.clip(self.grasp_anchor + float(trigger) - self.trigger_anchor, 0, 1)
        return target, float(grasp_target), True, False


def calibrated_pose(pose):
    """Validate a TeleVuer wrist pose in the same waist frame as H2 IK."""
    pose = np.asarray(pose, dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
            not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-3) or
            not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.03) or
            np.linalg.det(pose[:3, :3]) < 0.95):
        raise ValueError("PICO calibrated wrist pose invalid")
    return pose.copy()


def wrist_alignment_error(controller, robot):
    """Position error in cm and orientation error in degrees for a wrist pair."""
    controller = calibrated_pose(controller)
    robot = calibrated_pose(robot)
    return (float(np.linalg.norm(controller[:3, 3] - robot[:3, 3]) * 100),
            float(np.rad2deg(rotation_angle(controller[:3, :3], robot[:3, :3]))))


class CalibratedClutch(RelativeClutch):
    """Follow processed TeleVuer wrist motion after explicit wrist alignment.

    Both controller and measured robot wrist are in the H2 IK waist frame.
    Every grip press anchors the measured pose, so activation and regripping
    cannot move an arm in the press frame.
    """

    def update(self, grip, controller, robot, grasp, trigger):
        level = float(grip)
        robot = calibrated_pose(robot)
        if not all(np.isfinite(v) for v in (level, float(trigger), float(grasp))):
            raise ValueError("PICO grip or hand feedback invalid")
        if level <= self.RELEASE:
            self.armed = True
            self.engaged = False
            return robot, float(grasp), False, False
        if not self.engaged:
            if not self.armed or level < self.PRESS:
                return robot, float(grasp), False, False
            self.controller_anchor = calibrated_pose(controller)
            self.last_controller = self.controller_anchor.copy()
            self.robot_anchor = robot.copy()
            self.grasp_anchor = float(grasp)
            self.trigger_anchor = float(trigger)
            self.engaged = True
            self.armed = False
            return robot, float(grasp), True, True
        current = calibrated_pose(controller)
        if (np.linalg.norm(current[:3, 3] - self.last_controller[:3, 3]) > self.MAX_SAMPLE_TRANSLATION or
                rotation_angle(self.last_controller[:3, :3], current[:3, :3]) > self.MAX_SAMPLE_ROTATION or
                rotation_angle(self.controller_anchor[:3, :3], current[:3, :3]) > self.MAX_RELATIVE_ROTATION):
            raise ValueError("PICO wrist tracking jump or rotation limit")
        self.last_controller = current.copy()
        origin = self.controller_anchor
        target = self.robot_anchor.copy()
        delta = current[:3, 3] - origin[:3, 3]
        size = np.linalg.norm(delta)
        if size > self.MAX_TRANSLATION:
            delta *= self.MAX_TRANSLATION / size
        target[:3, 3] += delta
        # The orientation delta is also in the shared IK waist frame.
        target[:3, :3] = current[:3, :3] @ origin[:3, :3].T @ self.robot_anchor[:3, :3]
        grasp_target = np.clip(self.grasp_anchor + float(trigger) - self.trigger_anchor, 0, 1)
        return target, float(grasp_target), True, False
