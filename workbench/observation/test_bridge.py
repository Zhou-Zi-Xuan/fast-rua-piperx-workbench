import json
from pathlib import Path
import tempfile
import unittest

from observation import bridge


def response(code, finish_reason='tool_calls'):
    return {'choices': [{'finish_reason': finish_reason, 'message': {'tool_calls': [
        {'function': {'name': 'python', 'arguments': json.dumps({'code': code})}}
    ]}}]}


class BridgeTests(unittest.TestCase):
    def test_station_timing_accepts_fresh_synchronized_frames(self):
        result = bridge.station_timing({'ready': True, 'age': .06}, 10., 10.003, 9.999)
        self.assertAlmostEqual(result['image_state_skew_upper_bound_s'], .059)
        self.assertAlmostEqual(result['image_age_upper_bound_s'], .063)

    def test_station_timing_rejects_stale_or_unsynchronized_frames(self):
        for data, stamp in [({'ready': True, 'age': .3}, 9.999),
                            ({'ready': True, 'age': .06}, 9.8),
                            ({'ready': False, 'age': .06}, 9.999),
                            ({'ready': True, 'age': float('nan')}, 9.999)]:
            with self.subTest(data=data, stamp=stamp), self.assertRaises(RuntimeError):
                bridge.station_timing(data, 10., 10.003, stamp)

    def test_native_python_is_parsed_but_never_executed(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder) / 'should_not_exist'
            code = f"__import__('pathlib').Path({str(marker)!r}).write_text('unsafe')"
            result = bridge.validate_response(response(code))
            self.assertTrue(result[0]['python_syntax_valid'])
            self.assertFalse(result[0]['executed'])
            self.assertFalse(marker.exists())

    def test_motion_proposal_is_flagged_not_dispatched(self):
        result = bridge.validate_response(response('robot.goto(by=(0,0,0.01))'))
        self.assertEqual(result[0]['unsupported_in_observation_stage'], ['goto'])
        self.assertFalse(result[0]['executed'])

    def test_observation_proposal_is_valid(self):
        result = bridge.validate_response(response('print(robot.state())'))
        self.assertEqual(result[0]['unsupported_in_observation_stage'], [])

    def test_truncated_reply_rejected(self):
        with self.assertRaises(ValueError):
            bridge.validate_response(response('print(1)', 'length'))

    def test_non_native_text_rejected(self):
        with self.assertRaises(ValueError):
            bridge.validate_response({'choices': [{'message': {'content': 'python code'}}]})


if __name__ == '__main__':
    unittest.main()
