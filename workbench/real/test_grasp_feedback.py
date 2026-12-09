"""Regressions for a missed blue-block grasp followed by repeated transfer IK errors."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor/harness/src'))
from backend import Backend
from control import MotionRejected, UnreachablePose
from rua_harness.benches.pose import rotation_of
from rua_harness.kernel.host import Stop


class GraspFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.b = Backend.__new__(Backend)
        self.b.mode = 'execute'
        self.b.log = Mock()
        self.b.control = Mock()
        self.b.sequence = 1
        self.b.measured_surfaces = {}
        self.b.pending_block = None
        self.b.rejected_block_closes = 0
        self.b.pictures = []
        self.b.table = .021
        self.b.T = np.eye(4)
        self.b.T[2,3] = -.6
        self.b.cameras = Mock(intrinsics=dict(cx=320.,cy=240.,fx=600.,fy=600.))
        self.b.snap = dict(depth=np.full((480,640),.6347),frames={'wrist':np.zeros((2,2,3))})
        self.b._scene_check = Mock()
        self.b.observe = Mock()
        self.surface = self.b.to_world('over_shoulder',(396,251))
        self.q = np.r_[np.zeros(6),.0796]
        self.b.control.read.return_value = (self.q,0)
        self.b.last_angles = (90,0,-90)
        self.b.last_ik_failure = None

    def tip(self, z):
        self.b.control.pose.return_value = (np.array([.387,.028,z]),rotation_of(90,0,-90))

    def test_close_above_measured_top_rejected_before_command(self):
        for height in (.055,.043):
            with self.subTest(height=height):
                self.tip(height)
                with self.assertRaisesRegex(MotionRejected,'尚未闭合'):
                    self.b.gripper('close',grasp_surface=self.surface)
        self.b.control.gripper.assert_not_called()

    def test_measured_overlap_still_requires_actual_contact(self):
        self.tip(.033)
        self.b.control.gripper.return_value = (.0003,False)
        with self.assertRaisesRegex(Stop,'0.3 mm'):
            self.b.gripper('close',grasp_surface=self.surface)
        self.b.control.gripper.assert_called_once_with(0.)
        self.b.observe.assert_called_once()
        self.b.control.execute.assert_not_called()

    def test_positive_contact_and_ordinary_close_are_distinct(self):
        self.tip(.033)
        self.b.control.gripper.return_value = (.015,True)
        self.assertTrue(self.b.gripper('close',grasp_surface=self.surface).holding)
        self.b.control.gripper.return_value = (.0003,False)
        self.assertFalse(self.b.gripper('close').holding)
        self.assertEqual(self.b.pictures[0][:2],(1,'wrist'))

    def test_assumed_height_cannot_replace_measured_surface(self):
        plane=self.b.to_world('over_shoulder',(396,251),z=.035)
        with self.assertRaisesRegex(ValueError,'measured target surface'):
            self.b.gripper('close',grasp_surface=plane)
        self.b.control.gripper.assert_not_called()

    def blue_cube(self, angle):
        # Metric depth for a 25 mm cube, viewed by a down-facing camera.
        self.b.T = np.diag([1.,-1.,-1.,1.])
        self.b.T[:3,3] = [.38,0,.75]
        frame = np.full((480,640,3), 180, np.uint8)
        corners = np.rint(cv2.boxPoints(((360.,245.),(20.,20.),angle))).astype(np.int32)
        cv2.fillConvexPoly(frame, corners, (180,65,20))
        depth = np.full((480,640), .730, np.float32)
        cv2.fillConvexPoly(depth, corners, .705)
        self.b.snap.update(depth=depth)
        self.b.snap['frames']['over_shoulder'] = frame
        return self.b.to_world('over_shoulder',(362,245))

    def test_blue_grasp_tracks_rotation_and_selects_deeper_center(self):
        first = self.blue_cube(0)
        second = self.blue_cube(28)
        self.assertAlmostEqual(first.grasp['yaw'] - second.grasp['yaw'], 28, delta=3)
        self.assertAlmostEqual(second.xyz[2] - second.grasp['xyz'][2], .012, delta=.001)
        self.assertEqual(second.grasp['pitch'], 90)
        center = self.b.to_world('over_shoulder',(360,245))
        np.testing.assert_allclose(center.grasp['xyz'], second.grasp['xyz'])
        self.assertIsNone(self.b.to_world('over_shoulder',(380,245)).grasp)

    def test_rejects_shallow_off_center_and_diagonal_closures(self):
        spot = self.blue_cube(28)
        target = np.array(spot.grasp['xyz'])
        yaw = spot.grasp['yaw']
        for offset, twist in [([0,0,.010],0),([.007,0,0],0),([0,0,0],30)]:
            self.b.control.pose.return_value = (target+offset, rotation_of(90,yaw+twist,0))
            with self.assertRaisesRegex(Stop if twist else MotionRejected, '夹持位置未对准'):
                self.b.gripper('close')
        self.b.control.gripper.assert_not_called()

    def test_face_aligned_grasp_can_use_quarter_turn(self):
        spot = self.blue_cube(28)
        target = np.array(spot.grasp['xyz'])
        yaw = spot.grasp['yaw']
        self.b.control.pose.return_value = (target, rotation_of(90,yaw+90,0))
        self.b.control.gripper.return_value = (.014,True)
        with patch('backend.check_wrist_approach') as check:
            self.assertTrue(self.b.gripper('close',grasp_surface=spot).holding)
            check.assert_called_once()
        self.assertIsNone(self.b.pending_block)
        with self.assertRaisesRegex(ValueError, 'from this session'):
            self.b.check_grasp_surface(spot)

    def prepare_uncertain_block(self):
        self.blue_cube(0)
        depth = self.b.snap['depth']
        self.cube_mask = depth < .72
        depth[self.cube_mask] = .716
        self.b.snap['meta'] = {'frame':1}
        self.b.state = Mock(return_value=Mock(at=(.21,0.,.23)))
        return self.b.to_world('over_shoulder',(362,245))

    def next_exposure(self):
        self.b.sequence += 1
        self.b.snap['meta']['frame'] += 1

    def test_invalid_depth_stops_approach_before_actuation(self):
        spot=self.prepare_uncertain_block()
        self.assertIsNone(spot.grasp)
        self.b.observe.side_effect=self.next_exposure
        with self.assertRaisesRegex(Stop,'深度复测未通过'):
            self.b.goto((*spot.xyz[:2], .145))
        self.assertEqual(self.b.observe.call_count,2)
        self.b.control.plan.assert_not_called()
        self.b.control.execute.assert_not_called()
        self.b.control.gripper.assert_not_called()

    def test_new_agreeing_depth_returns_a_measured_target_for_replanning(self):
        spot=self.prepare_uncertain_block()
        self.b.observe.side_effect=self.next_exposure
        self.b.snap['depth'][self.cube_mask] = .705
        self.assertIsNone(self.b.to_world('over_shoulder',spot.px).grasp)
        with self.assertRaisesRegex(MotionRejected,'复测已获得抓取位姿'):
            self.b.goto((*spot.xyz[:2],.145),dry_run=True)
        self.assertIsNotNone(self.b.pending_block.grasp)
        self.assertEqual(self.b.pictures[-1][0],3)
        self.b.control.execute.assert_not_called()

    def test_duplicate_frame_cannot_confirm_recovery(self):
        spot=self.prepare_uncertain_block()
        self.b.snap['depth'][self.cube_mask] = .705
        with self.assertRaisesRegex(Stop,'新的深度帧'):
            self.b.recheck_grasp(spot)
        self.assertIsNone(self.b.pending_block.grasp)

    def test_wrist_can_reject_offset_even_if_the_planned_pose_is_exact(self):
        spot = self.blue_cube(0)
        self.b.control.pose.return_value = (np.array(spot.grasp['xyz']), rotation_of(90,spot.grasp['yaw'],0))
        frame = np.full((480,640,3), 180, np.uint8)
        frame[400:,:110] = frame[400:,560:] = 25
        frame[335:435,339:439] = (180,65,20)
        self.b.snap['frames']['wrist'] = frame
        with self.assertRaisesRegex(MotionRejected, '偏离两指中线'):
            self.b.gripper('close',grasp_surface=spot)
        self.b.control.gripper.assert_not_called()

    def test_dry_probe_after_rejected_move_keeps_session_available_for_replanning(self):
        self.b.state=Mock(return_value=Mock(at=np.array([.435,-.203,.20])))
        self.b.control.holding=True
        self.b.control.plan.side_effect=UnreachablePose('目标位姿未达精度',self.q[:6])
        target=(.435,-.203,.16)
        with self.assertRaisesRegex(MotionRejected,'Speed'):
            self.b.goto(target,pitch=90,yaw=0,roll=-90)
        with self.assertRaisesRegex(MotionRejected,'plan_transfer'):
            self.b.goto(target,pitch=90,yaw=0,roll=-90,speed=.001,dry_run=True)
        with self.assertRaisesRegex(Stop,'重复规划'):
            self.b.goto(target,pitch=90,yaw=0,roll=-90,speed=.001)
        with self.assertRaises(MotionRejected):
            self.b.goto(target,pitch=85,yaw=0,roll=-90,dry_run=True)
        self.b.control.execute.assert_not_called()
