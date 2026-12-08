"""Single-arm contract and session regressions. No ROS, inference service or camera required."""
from contextlib import redirect_stdout
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import run
from backend import Backend
from control import HardwareNotReady
from rua_harness.kernel.host import CellResult, Stop
from rua_harness.real.piperx.proxy import Robot


class PiperXToolTests(unittest.TestCase):
    def test_worker_advertises_only_implemented_single_arm_methods(self):
        public = {key for key in vars(Robot) if not key.startswith('_')}
        self.assertEqual(public, Backend.allowed)
        for name in public:
            self.assertTrue(callable(getattr(Backend, name)))
        self.assertNotIn('arm', inspect.signature(Robot.goto).parameters)
        self.assertNotIn('grip', inspect.signature(Robot.goto).parameters)

    def test_old_combined_request_is_rejected_before_dispatch(self):
        dispatch = Mock()
        robot = Robot(dispatch)
        with self.assertRaises(TypeError) as err:
            robot.goto((.389,.029,.165), pitch=90, yaw=0, roll=0, grip=.5, speed=.01)
        dispatch.assert_not_called()
        self.assertTrue(run.combined_grip_error('TypeError: '+str(err.exception)))
        robot.goto((.389,.029,.165), pitch=90, speed=.01)
        name, args, kwargs = dispatch.call_args.args
        self.assertEqual(name, 'goto')
        self.assertNotIn('grip', kwargs)
        inspect.signature(Backend.goto).bind(None, *args, **kwargs)
        robot.gripper(.5)
        dispatch.assert_called_with('gripper', (.5,), {})

    def test_execute_requires_ready_hardware_before_opening_cameras(self):
        backend = Backend.__new__(Backend)
        backend.mode = 'execute'
        backend.control = Mock()
        backend.cameras = Mock()
        backend.control.ready_for_motion.side_effect = HardwareNotReady('请先激活夹爪')
        with self.assertRaisesRegex(HardwareNotReady,'请先激活夹爪'):
            backend.open()
        backend.cameras.open.assert_not_called()
        backend.control.execute.assert_not_called()
        backend.control.gripper.assert_not_called()

    def test_losing_enable_during_session_stops_instead_of_retrying(self):
        backend = Backend.__new__(Backend)
        backend.control = Mock(latch=None, motion_count=0)
        backend.max_actions = 20
        backend.log = Mock()
        backend.gripper = Mock(side_effect=HardwareNotReady('请先激活夹爪'))
        with self.assertRaisesRegex(Stop,'请先激活夹爪'):
            backend.dispatch('gripper', ('open',), {})

    def test_uncorrected_combined_call_ends_run_with_explicit_feedback(self):
        reply = {'choices':[{'message':{'tool_calls':[{'id':'test','function':{
            'name':'python','arguments':json.dumps({'code':'robot.goto(grip=0.5)'})}}]}}]}
        backend = Mock(snap={'frames':{}}, pictures=[], preview_passed=False)
        backend.control.motion_count = 0
        backend.control.latch = None
        kernel = Mock(sandbox_note='offline test')
        error = "TypeError: Robot.goto() got an unexpected keyword argument 'grip'"
        kernel.run.return_value = CellResult('', error)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'prompt.md').write_text('test')
            dest = root/'run'
            with (patch.object(run,'HERE',root), patch.object(run,'Backend',return_value=backend),
                  patch.object(run,'Kernel',return_value=kernel), patch.object(run,'infer',return_value=reply),
                  patch.object(run.signal,'signal'), patch.dict('os.environ',clear=True),
                  patch.object(sys,'argv',['run.py','execute','--output',str(dest)]),
                  redirect_stdout(io.StringIO())):
                self.assertEqual(run.main(),2)
            result = json.loads((dest/'result.json').read_text())
            self.assertEqual((result['status'],result['turns'],result['completed_motion_calls']),('stopped',2,0))
            request = json.loads((dest/'turn-02-request.json').read_text())
            self.assertIn('robot.gripper(opening)',request['messages'][-1]['content'])
            self.assertFalse((dest/'turn-03-request.json').exists())
