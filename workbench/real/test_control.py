"""Offline motion-boundary regression tests; no ROS connection or camera opens."""
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock,patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'vendor/harness/src'))
from control import Controller,Guard,MotionRejected,FLANGE_FROM_TOOL,PICK_TIP
from rua_harness.benches.pose import rotation_of
from backend import Backend
from return_home import check_gripper,home_plans


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.c=Controller(lambda event:None)
        self.q=np.zeros(7)
        self.c.read=lambda:(self.q.copy(),time.monotonic())
        self.c.transport=Mock()

    def test_native_down_orientation_maps_to_flange_approach(self):
        for yaw in (0,45,90,180):
            native=rotation_of(90,yaw,0)
            flange=native@FLANGE_FROM_TOOL.T
            np.testing.assert_allclose(flange[:,2],[0,0,-1],atol=1e-12)
            np.testing.assert_allclose(flange[:,1],native[:,1],atol=1e-12)

    def test_planning_never_publishes_and_preview_execution_is_refused(self):
        p,r=self.c.pose(self.q)
        plan=self.c.plan(p,r,.02)
        self.assertGreater(len(plan['trajectory']),0)
        self.c.transport.publish.assert_not_called()
        with self.assertRaises(MotionRejected):
            self.c.execute(plan)
        self.c.transport.publish.assert_not_called()
        self.c.transport.set_gate.assert_not_called()

    def test_box_transfer_from_measured_lift_and_subsequent_descent(self):
        # 12:21 run, observation 025. Feedback just after lifting the blue block.
        self.q[:6] = np.deg2rad([3.881,106.107,-98.570,87.429,0.,3.773])
        self.q[6] = .0143
        self.c.home_joints = np.zeros(6)
        self.c.holding = True
        b = Backend.__new__(Backend)
        b.control, b.mode, b.sequence = self.c, 'execute', 25
        b.pending_block = None
        b.max_actions = 20
        b.last_angles, b.last_ik_failure = (90,0,-90), None
        b.log, b.to_pixel = Mock(), Mock(return_value=None)
        hover = (.436,-.207,.170)
        with self.assertRaisesRegex(MotionRejected, 'full preflight passed.*pitch=80'):
            b.goto(hover, pitch=90, yaw=0, roll=-90)
        move = b.plan_transfer(hover)
        self.assertTrue(move.dry_run and move.ok)
        self.assertFalse(move.moved)
        self.assertEqual(move.target, hover)
        self.assertEqual(b.last_angles, (90,0,-90))
        pitch, yaw, roll = move.target_angles
        self.assertEqual(pitch, 80)
        self.assertTrue(b.goto(move.target, pitch=pitch, yaw=yaw, roll=roll, dry_run=True).ok)
        self.q[:6] = b.log.call_args.args[0]['trajectory'][-1]['q']
        descent = self.c.plan([*hover[:2],.100], rotation_of(90,0,-90), .02)
        self.q[:6] = descent['trajectory'][-1][0]
        self.assertTrue(b.goto(hover, pitch=pitch, yaw=yaw, roll=roll, dry_run=True).ok)
        self.c.transport.publish.assert_not_called()
        self.c.transport.set_gate.assert_not_called()

    def test_transfer_keeps_reachable_orientation_and_rejects_unsafe_target(self):
        b = Backend.__new__(Backend)
        b.control, b.last_angles, b.mode, b.sequence = self.c, None, 'preview', 1
        b.log, b.to_pixel = Mock(), Mock(return_value=None)
        position, rotation = self.c.pose(self.q)
        transfer = b.plan_transfer(position)
        self.assertTrue(transfer.ok)
        np.testing.assert_allclose(rotation_of(*transfer.target_angles), rotation, atol=1e-4)
        with self.assertRaises(MotionRejected):
            b.plan_transfer([1., 0., .2])
        self.c.transport.publish.assert_not_called()

    def test_table_guard_checks_lower_corner_and_links(self):
        chains=[np.eye(4) for _ in range(6)]
        for frame in chains:
            frame[:3,3]=[.3,0,.2]
        chains[-1][:3,:3]=rotation_of(90,0,0)@FLANGE_FROM_TOOL.T
        Guard(.021).check(chains)
        chains[-1][2,3]=.021+PICK_TIP+.009
        with self.assertRaises(MotionRejected):
            Guard(.021).check(chains)
        chains[-1][2,3]=.3
        chains[2][2,3]=.03
        with self.assertRaises(MotionRejected):
            Guard(.021).check(chains)

    def test_invalid_targets_and_opening_cannot_send_commands(self):
        p,r=self.c.pose(self.q)
        for target in ([float('nan'),0,.2],[.3,0,-.1],[1,0,.2]):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.c.plan(target,r,.02)
        with self.assertRaises(MotionRejected):
            self.c.gripper(1)
        self.c.transport.publish.assert_not_called()

    def test_missing_depth_returns_no_world_point(self):
        b=Backend.__new__(Backend)
        b.T=np.eye(4)
        b.cameras=Mock(intrinsics={'fx':600.,'fy':600.,'cx':320.,'cy':240.})
        b.snap={'depth':np.zeros((480,640),np.float32)}
        b.sequence=1; b.measured_surfaces={}; b.log=lambda event:None
        self.assertIsNone(b.to_world('over_shoulder',(320,240)).xyz)
        b.snap['depth'][:]=.8
        np.testing.assert_allclose(b.to_world('over_shoulder',(320,240)).xyz,[0,0,.8],atol=1e-6)
        with self.assertRaises(ValueError):
            b.to_world('wrist',(320,240))

    def test_gripper_diagnostic_loss_stops_and_latches(self):
        self.c.ready_for_motion=Mock()
        self.c._service=Mock()
        with patch('control.readiness_error',return_value='Gripper diagnostics stale'):
            with self.assertRaisesRegex(RuntimeError,'Gripper diagnostics stale'):
                self.c.gripper(1.)
        self.assertEqual(self.c.latch,'Gripper diagnostics stale')
        self.assertEqual(self.c.motion_count,0)
        self.c._service.assert_any_call(self.c.transport.stop)
        self.c._service.assert_any_call(self.c.transport.set_gate,False)

    def test_home_requires_empty_confirmation_for_measured_gap(self):
        with self.assertRaisesRegex(MotionRejected,'3.4 mm'):
            check_gripper(.0034,False)
        check_gripper(.0034,True)
        for bad in (float('nan'),-.001,.081):
            with self.subTest(width=bad),self.assertRaises(MotionRejected):
                check_gripper(bad,True)
        self.c.transport.publish.assert_not_called()

    def test_low_pose_returns_via_preflighted_vertical_lift(self):
        start=np.deg2rad([-22.244,109.642,-74.463,59.832,0.,-22.268])
        lift,home=home_plans(self.c,start)
        at,_=self.c.pose(start)
        np.testing.assert_allclose(lift['target'],at+[0,0,.040])
        np.testing.assert_allclose(home['start'],lift['trajectory'][-1][0])
        np.testing.assert_allclose(home['trajectory'][-1][0],0,atol=np.deg2rad(.5))
        self.c.transport.publish.assert_not_called()

if __name__=='__main__':
    unittest.main()
