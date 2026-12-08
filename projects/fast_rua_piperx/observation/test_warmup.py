"""Pure camera-statistics gate tests; no cameras, ROS, or robot imports."""
import json
import math
import unittest

from observation.warmup import StabilityTracker, evaluate_stability


def stable_history():
    return [(i / 20, (100 + .2 * math.sin(i), 120 + .2 * math.cos(i), 140.))
            for i in range(125)]


class WarmupTests(unittest.TestCase):
    def test_early_stable_dark_frames_do_not_bypass_time_or_frame_minimum(self):
        for history, now, expected in (
            ([(i / 25, (12., 12., 12.)) for i in range(100)], 4., 'less than 6 seconds'),
            ([(i / 10, (12., 12., 12.)) for i in range(61)], 6., 'fewer than 90'),
            ([(0., (12., 12., 12.))] * 100, .01, 'fewer than 90'),
        ):
            with self.subTest(expected=expected, now=now):
                report = evaluate_stability({'global': history}, started=0., now=now)
                self.assertFalse(report['ready'])
                self.assertTrue(any(expected in p for p in report['cameras']['global']['pending']))

    def test_color_drift_is_rejected_even_with_constant_luma(self):
        history = [(i / 20, (100 + .2 * i, 100., 100 - (.114 / .299) * .2 * i))
                   for i in range(141)]
        report = evaluate_stability({'wrist': history}, started=0., now=7.01)
        camera = report['cameras']['wrist']
        self.assertAlmostEqual(camera['first_luma_mean_dn'], camera['latest_luma_mean_dn'])
        self.assertFalse(report['ready'])
        self.assertIn('BGR channel drift exceeds limit', camera['pending'])

    def test_sufficient_fresh_stable_frames_accept_and_serialize(self):
        tracker = StabilityTracker(['global', 'wrist'], started=0.)
        for role in tracker.histories:
            for stamp, means in stable_history():
                self.assertTrue(tracker.add_statistics(role, stamp, means))
                self.assertFalse(tracker.add_statistics(role, stamp, means))
        report = tracker.report(now=6.25)
        self.assertTrue(report['ready'])
        for camera in report['cameras'].values():
            self.assertEqual(camera['count'], 125)
            self.assertGreaterEqual(camera['window_span_s'], 2.)
            self.assertGreaterEqual(camera['window_count'], 20)
            self.assertLessEqual(camera['latest_age_s'], .16)
        json.dumps(report, allow_nan=False)

    def test_stale_frames_timeout_and_capture_failure_cannot_pass(self):
        history = {'global': stable_history()}
        self.assertFalse(evaluate_stability(history, started=0., now=6.5)['ready'])
        with self.assertRaisesRegex(TimeoutError, '30 seconds'):
            evaluate_stability(history, started=0., now=30.)
        with self.assertRaisesRegex(RuntimeError, 'capture failed'):
            evaluate_stability(history, started=0., now=6.25, failure=OSError('camera stopped'))


if __name__ == '__main__':
    unittest.main()
