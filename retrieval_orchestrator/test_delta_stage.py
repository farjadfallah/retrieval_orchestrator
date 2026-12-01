import unittest

import numpy as np
from delta_gripper.contracts import Calibration, LocalAngles, Settings
from delta_gripper.core.geometry import rotation
from delta_gripper.server.coordinator import Coordinator
from delta_stage import inverse_wrist, prepare_direction, tool_rotation


class WristTests(unittest.TestCase):
    def test_top_points_down(self):
        desired = tool_rotation([0, 0, 1], [1, 0, 0])
        np.testing.assert_allclose(desired[:, 2], [0, 0, -1])
        self.assertAlmostEqual(np.linalg.det(desired), 1.0)
        for spin_sign in (1, -1):
            calibration = Calibration(
                tilt_zero_deg=20,
                mounting_azimuth_deg=180,
                upper_sign=-1,
                spin_sign=spin_sign,
            )
            angles = inverse_wrist(desired, calibration, LocalAngles(), False)
            self.assertTrue(angles)
            np.testing.assert_allclose(rotation(angles[0], calibration), desired, atol=1e-7)

    def test_side_round_trips_a_calibrated_pose(self):
        for sign in (-1, 1):
            for shaft_reference in (40, 90, 400):
                with self.subTest(sign=sign, shaft_reference=shaft_reference):
                    calibration = Calibration(
                        tilt_zero_deg=20,
                        upper_reference_deg=160,
                        mounting_azimuth_deg=180,
                        upper_sign=sign,
                        spin_sign=-sign,
                        spin_reference_deg=shaft_reference,
                    )
                    commanded = LocalAngles(tilt_deg=82, spin_deg=25, base_rotation_deg=220)
                    desired = rotation(commanded, calibration)
                    angles = inverse_wrist(desired, calibration, LocalAngles(), False)
                    self.assertTrue(angles)
                    np.testing.assert_allclose(angles[0].vector(), commanded.vector(), atol=1e-7)
                    np.testing.assert_allclose(rotation(angles[0], calibration), desired, atol=1e-7)

    def test_horizontal_pose_is_rejected_with_limited_calibration(self):
        desired = tool_rotation([1, 0, 0], [0, 1, 0])
        self.assertFalse(inverse_wrist(desired, Calibration(tilt_zero_deg=20), LocalAngles(), True))

    def test_shaft_over_180_degrees_swaps_fingers(self):
        flip = np.diag([-1, -1, 1])
        for spin_sign in (-1, 1):
            calibration = Calibration(tilt_zero_deg=17, spin_sign=spin_sign)
            for computed in (180.1, 190.0, 264.9, 265.0, 265.1, 359.9):
                with self.subTest(spin_sign=spin_sign, computed=computed):
                    command = LocalAngles(
                        tilt_deg=59, spin_deg=computed - 180, base_rotation_deg=224
                    )
                    swapped = rotation(command, calibration)
                    solutions = inverse_wrist(swapped @ flip, calibration, LocalAngles(), False)
                    self.assertEqual(len(solutions), 1)
                    self.assertAlmostEqual(solutions[0].spin_deg, computed - 180)
                    np.testing.assert_allclose(rotation(solutions[0], calibration), swapped, atol=1e-7)

    def test_shaft_swap_keeps_tilt_and_upper_mount(self):
        calibration = Calibration(tilt_zero_deg=20, spin_reference_deg=40)
        upright = LocalAngles(tilt_deg=20, base_rotation_deg=224)
        flip = np.diag([-1, -1, 1])
        for tilt in (20, 30):
            for symmetric in (False, True):
                with self.subTest(tilt=tilt, symmetric=symmetric):
                    expected = upright.model_copy(update={"tilt_deg": tilt, "spin_deg": 38})
                    swapped = rotation(expected, calibration)
                    solutions = inverse_wrist(swapped @ flip, calibration, upright, symmetric)
                    self.assertEqual(len(solutions), 1)
                    np.testing.assert_allclose(solutions[0].vector(), expected.vector())
                    np.testing.assert_allclose(rotation(solutions[0], calibration), swapped, atol=1e-7)

    def test_preview_converts_units_without_running_a_motion(self):
        controller = Coordinator(Settings())
        try:
            delta, hand = controller.devices["delta"], controller.devices["hand"]
            delta.connect()
            delta.enable()
            hand.connect()
            hand.reference()
            initial = (delta.snapshot()["value"], hand.snapshot()["value"])
            candidate = {
                "id": "top:1",
                "normal_outward": [0, 0, 1],
                "closing_axis": [1, 0, 0],
                "center_m": [0.04, 0.03, -0.5],
                "view_rank": 1,
                "open_model_fits": True,
                "clearance": {
                    "is_free": True,
                    "colliding_part": None,
                    "min_clear_mm": 40,
                },
            }
            result = prepare_direction(
                controller,
                [candidate],
                [0, 0, 1],
                {
                    "max_direction_error_deg": 30,
                    "symmetric_jaws": False,
                    "tool_offset_m": [0, 0, 0],
                    "duration_s": 3,
                },
            )
            self.assertEqual(result["status"], "prepared")
            self.assertEqual(result["preview_disposition"], "cancelled")
            np.testing.assert_allclose(
                result["controller_preview"]["target_tcp_mm"], [40, 30, -500]
            )
            self.assertEqual(initial, (delta.snapshot()["value"], hand.snapshot()["value"]))
            self.assertEqual(controller.operations, {})
        finally:
            controller.shutdown()


if __name__ == "__main__":
    unittest.main()
