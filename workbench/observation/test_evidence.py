"""Tests for safe literal extraction and state-unit validation, without hardware."""
import copy
from pathlib import Path
import tempfile
import unittest

from observation.evidence import validate_evidence


SNAPSHOT = {'tcp_position_m': [0.234567, -0.031245, 0.192381], 'gripper_width_m': 0.067432}


def example():
    return {
        'global_observation': 'A red block is to the left of a white cup on the tabletop.',
        'wrist_observation': 'The gripper fingers and part of the tabletop are visible.',
        'tcp_position_m': [0.234567, -0.031245, 0.192381],
        'gripper_width_mm': 67.432,
        'missing_information': ['Object depth is unavailable.'],
    }


def proposals(report=None, code=None):
    return [{'tool': 'python', 'code': code if code is not None else f'print({report!r})'}]


class EvidenceTests(unittest.TestCase):
    def test_extracts_report_and_accepts_rounding(self):
        report = example()
        report['tcp_position_m'] = [0.2346, -0.0312, 0.1924]
        report['gripper_width_mm'] = 67.4
        result = validate_evidence(proposals(report), SNAPSHOT)
        self.assertEqual(result['global_observation'], report['global_observation'])
        self.assertAlmostEqual(result['gripper_width_mm'], 67.4)

    def test_rejects_unit_and_coordinate_errors(self):
        for field, value in [('gripper_width_mm', 0.067432),
                             ('tcp_position_m', [234.567, -31.245, 192.381]),
                             ('tcp_position_m', [0.234567, -0.031245, 0.193])]:
            with self.subTest(field=field, value=value):
                report = example()
                report[field] = value
                with self.assertRaises(ValueError):
                    validate_evidence(proposals(report), SNAPSHOT)

    def test_rejects_executable_values_without_running_them(self):
        with tempfile.TemporaryDirectory() as folder:
            sentinel = Path(folder) / 'must_not_exist'
            code = f"print({example()!r}); open({str(sentinel)!r}, 'w').write('executed')"
            with self.assertRaises(ValueError):
                validate_evidence(proposals(code=code), SNAPSHOT)
            code = f"print({example()!r})".replace("67.432", "__import__('os').getpid()")
            with self.assertRaises(ValueError):
                validate_evidence(proposals(code=code), SNAPSHOT)
            self.assertFalse(sentinel.exists())

    def test_rejects_observation_requests_and_extra_statements(self):
        codes = ["print(robot.state())", "print(robot.look('global'))",
                 f"report = {example()!r}\nprint(report)",
                 f"print({example()!r}, flush=True)",
                 f"print({example()!r})\nprint('extra')"]
        for code in codes:
            with self.subTest(code=code), self.assertRaises(ValueError):
                validate_evidence(proposals(code=code), SNAPSHOT)

    def test_rejects_wrong_field_types_and_nonfinite_values(self):
        changes = [
            ('global_observation', ''), ('wrist_observation', ['a cup']),
            ('global_observation', "Please call robot.look('global')"),
            ('tcp_position_m', [0.234567, -0.031245]),
            ('tcp_position_m', [True, -0.031245, 0.192381]),
            ('gripper_width_mm', True), ('gripper_width_mm', '67.432'),
            ('gripper_width_mm', float('inf')), ('gripper_width_mm', float('nan')),
            ('missing_information', 'No depth'), ('missing_information', ['']),
        ]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                report = example()
                report[key] = value
                with self.assertRaises(ValueError):
                    validate_evidence(proposals(report), SNAPSHOT)
        report = example()
        code = f'print({report!r})'.replace('67.432', '1e309')
        with self.assertRaises(ValueError):
            validate_evidence(proposals(code=code), SNAPSHOT)

    def test_rejects_missing_extra_duplicate_keys_and_tool_count(self):
        report = example()
        del report['missing_information']
        with self.assertRaises(ValueError):
            validate_evidence(proposals(report), SNAPSHOT)
        report = example()
        report['target_xyz'] = [0, 0, 0]
        with self.assertRaises(ValueError):
            validate_evidence(proposals(report), SNAPSHOT)
        code = f'print({example()!r})'.replace("'gripper_width_mm': 67.432", "'gripper_width_mm': 0, 'gripper_width_mm': 67.432")
        with self.assertRaises(ValueError):
            validate_evidence(proposals(code=code), SNAPSHOT)
        for calls in [[], proposals(example()) * 2, [{'tool': 'finish', 'arguments': {}}]]:
            with self.subTest(calls=calls), self.assertRaises(ValueError):
                validate_evidence(calls, SNAPSHOT)

    def test_invalid_snapshot_cannot_validate_a_report(self):
        for snapshot in [None, {}, dict(SNAPSHOT, gripper_width_m=float('nan')),
                         dict(SNAPSHOT, tcp_position_m=[float('inf'), 0, 0])]:
            with self.subTest(snapshot=snapshot), self.assertRaises(ValueError):
                validate_evidence(proposals(example()), snapshot)

    def test_input_objects_are_not_mutated(self):
        report = example()
        snapshot = copy.deepcopy(SNAPSHOT)
        before = copy.deepcopy((report, snapshot))
        validate_evidence(proposals(report), snapshot)
        self.assertEqual((report, snapshot), before)


if __name__ == '__main__':
    unittest.main()
