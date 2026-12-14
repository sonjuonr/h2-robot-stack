"""Offline checks for no-jump grip anchoring and per-arm regripping."""
import unittest

import numpy as np

from relative_clutch import RelativeClutch, CalibratedClutch, wrist_alignment_error


def pose(x=0., y=0., z=0.):
    result = np.eye(4)
    result[:3, 3] = [x, y, z]
    return result


class RelativeClutchTests(unittest.TestCase):
    def test_standby_grip_requires_release_and_first_press_is_stationary(self):
        clutch = RelativeClutch()
        robot = pose(.4, -.2, 1.)
        controller = pose(1., 2., 3.)
        target, grasp, active, pressed = clutch.update(1., controller, robot, .3, .8)
        self.assertFalse(active)
        np.testing.assert_allclose(target, robot)
        clutch.update(0., controller, robot, .3, .8)
        target, grasp, active, pressed = clutch.update(1., controller, robot, .3, .8)
        self.assertTrue(active)
        self.assertTrue(pressed)
        np.testing.assert_allclose(target, robot)
        self.assertEqual(grasp, .3)

    def test_release_freezes_and_regrip_has_new_zero(self):
        clutch = RelativeClutch()
        robot = pose(.4, -.2, 1.)
        controller = pose(1., 2., 3.)
        clutch.update(0., controller, robot, .3, .5)
        clutch.update(1., controller, robot, .3, .5)
        moved, grasp, active, _ = clutch.update(1., pose(1.04, 2., 3.), robot, .3, .7)
        self.assertTrue(active)
        self.assertAlmostEqual(np.linalg.norm(moved[:3, 3] - robot[:3, 3]), .04)
        self.assertAlmostEqual(grasp, .5)
        released_pose = pose(.41, -.21, 1.)
        target, _, active, _ = clutch.update(0., pose(2., 3., 4.), released_pose, .5, .7)
        self.assertFalse(active)
        np.testing.assert_allclose(target, released_pose)
        target, grasp, active, pressed = clutch.update(1., pose(2., 3., 4.), released_pose, .5, .7)
        self.assertTrue(pressed)
        np.testing.assert_allclose(target, released_pose)
        self.assertEqual(grasp, .5)

    def test_openxr_up_moves_robot_world_up_despite_wrist_orientation(self):
        clutch = RelativeClutch()
        robot = pose(.4, -.2, .3)
        # A wrist rotated 90 degrees used to convert controller up into a
        # sideways target through the wrist's local frame.
        robot[:3, :3] = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        controller = pose(1., 2., 3.)
        clutch.update(0., controller, robot, .3, .5)
        first, _, _, pressed = clutch.update(1., controller, robot, .3, .5)
        self.assertTrue(pressed)
        np.testing.assert_allclose(first, robot)
        # OpenXR +Y is up; the mapped robot axis is +Z.
        moved, _, _, _ = clutch.update(1., pose(1., 2.05, 3.), robot, .3, .5)
        np.testing.assert_allclose(moved[:3, 3] - robot[:3, 3], [0., 0., .05], atol=1e-9)

    def test_large_controller_travel_is_bounded(self):
        clutch = RelativeClutch()
        clutch.update(0., pose(), pose(), 0., 0.)
        clutch.update(1., pose(), pose(), 0., 0.)
        for step in range(1, 11):
            target, _, _, _ = clutch.update(1., pose(step * .05, 0., 0.), pose(), 0., 0.)
        self.assertLessEqual(np.linalg.norm(target[:3, 3]), clutch.MAX_TRANSLATION + 1e-9)

    def test_tracking_jump_is_rejected(self):
        clutch = RelativeClutch()
        clutch.update(0., pose(), pose(), 0., 0.)
        clutch.update(1., pose(), pose(), 0., 0.)
        with self.assertRaisesRegex(ValueError, "tracking jump"):
            clutch.update(1., pose(.2, 0., 0.), pose(), 0., 0.)

    def test_invalid_controller_pose_is_rejected(self):
        clutch = RelativeClutch()
        clutch.update(0., pose(), pose(), 0., 0.)
        with self.assertRaises(ValueError):
            clutch.update(1., np.zeros((4, 4)), pose(), 0., 0.)


class CalibratedClutchTests(unittest.TestCase):
    def test_alignment_error_uses_ik_waist_frame(self):
        robot = pose(.40, .15, .30)
        controller = pose(.43, .15, .34)
        cm, deg = wrist_alignment_error(controller, robot)
        self.assertAlmostEqual(cm, 5.)
        self.assertAlmostEqual(deg, 0.)

    def test_grip_press_is_stationary_and_processed_up_maps_to_up(self):
        clutch = CalibratedClutch()
        robot = pose(.40, .15, .30)
        controller = pose(.42, .14, .31)
        clutch.update(0., controller, robot, .2, .5)
        first, _, active, pressed = clutch.update(1., controller, robot, .2, .5)
        self.assertTrue(active)
        self.assertTrue(pressed)
        np.testing.assert_allclose(first, robot)
        moved, _, _, _ = clutch.update(1., pose(.42, .14, .34), robot, .2, .5)
        np.testing.assert_allclose(moved[:3, 3] - robot[:3, 3], [0., 0., .03], atol=1e-9)

    def test_regrip_reanchors_at_measured_robot_pose(self):
        clutch = CalibratedClutch()
        robot = pose(.40, .15, .30)
        controller = pose(.42, .14, .31)
        clutch.update(0., controller, robot, .2, .5)
        clutch.update(1., controller, robot, .2, .5)
        clutch.update(1., pose(.42, .14, .34), robot, .2, .5)
        measured = pose(.40, .15, .32)
        released, _, active, _ = clutch.update(0., pose(.55, .24, .34), measured, .2, .5)
        self.assertFalse(active)
        np.testing.assert_allclose(released, measured)
        regripped, _, active, pressed = clutch.update(1., pose(.55, .24, .34), measured, .2, .5)
        self.assertTrue(active)
        self.assertTrue(pressed)
        np.testing.assert_allclose(regripped, measured)


if __name__ == "__main__":
    unittest.main()
