"""Validate an image/state evidence report by parsing literals, never running code."""
from __future__ import annotations

import ast
import math
import re

FIELDS = {
    'global_observation', 'wrist_observation', 'tcp_position_m',
    'gripper_width_mm', 'missing_information',
}
TCP_TOLERANCE_M = 1e-4
GRIPPER_TOLERANCE_MM = 0.1
MAX_SOURCE_CHARS = 32768
OBSERVATION_REQUEST = re.compile(r'\brobot\.(?:state|look|image|camera|depth)\s*\(', re.IGNORECASE)


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite number')
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must be a finite number') from exc
    if not math.isfinite(number):
        raise ValueError(f'{label} must be a finite number')
    return number


def _position(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f'{label} must contain exactly three numeric coordinates')
    return [_finite_number(v, f'{label}[{i}]') for i, v in enumerate(value)]


def _description(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{label} must be a nonempty observation string')
    text = value.strip()
    if OBSERVATION_REQUEST.search(text):
        raise ValueError(f'{label} must describe the supplied image, not request a robot observation')
    return text


def validate_evidence(proposals, snapshot_metadata):
    """Return the literal report after structural and measured-state verification.

    Visual truth is not inferred from a valid string: the caller should retain
    the actual images alongside this report for visual review. This function
    does not execute the proposed print or any generated Python expression.
    """
    if not isinstance(proposals, list) or len(proposals) != 1:
        raise ValueError('Evidence requires exactly one native python proposal')
    proposal = proposals[0]
    if not isinstance(proposal, dict) or proposal.get('tool') != 'python':
        raise ValueError('Evidence requires the native python tool')
    code = proposal.get('code')
    if not isinstance(code, str) or not code.strip() or len(code) > MAX_SOURCE_CHARS:
        raise ValueError('Evidence source must be a nonempty bounded code string')
    try:
        tree = ast.parse(code, mode='exec')
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError('Evidence source must be valid Python syntax') from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        raise ValueError('Evidence source must contain only one print statement')
    call = tree.body[0].value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == 'print' and len(call.args) == 1 and not call.keywords
            and isinstance(call.args[0], ast.Dict)):
        raise ValueError('Evidence must be exactly print(literal_dictionary)')
    literal = call.args[0]
    keys = [key.value for key in literal.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)]
    if len(keys) != len(literal.keys) or len(keys) != len(set(keys)) or set(keys) != FIELDS:
        raise ValueError('Evidence dictionary must contain exactly the five required unique string keys')
    try:
        evidence = ast.literal_eval(literal)
    except (ValueError, TypeError, SyntaxError, RecursionError) as exc:
        raise ValueError('Evidence values must be literals, without variables or function calls') from exc
    if not isinstance(snapshot_metadata, dict):
        raise ValueError('Measured snapshot metadata is missing')
    reported_tcp = _position(evidence['tcp_position_m'], 'tcp_position_m')
    measured_tcp = _position(snapshot_metadata.get('tcp_position_m'), 'snapshot tcp_position_m')
    for i, (reported, measured) in enumerate(zip(reported_tcp, measured_tcp)):
        if not math.isclose(reported, measured, rel_tol=0.0, abs_tol=TCP_TOLERANCE_M):
            raise ValueError(f'tcp_position_m[{i}] differs from the measured snapshot')
    width_mm = _finite_number(evidence['gripper_width_mm'], 'gripper_width_mm')
    expected_width_mm = _finite_number(snapshot_metadata.get('gripper_width_m'),
                                       'snapshot gripper_width_m') * 1000.0
    if not math.isfinite(expected_width_mm):
        raise ValueError('Snapshot gripper width conversion is not finite')
    if not math.isclose(width_mm, expected_width_mm, rel_tol=0.0, abs_tol=GRIPPER_TOLERANCE_MM):
        raise ValueError('gripper_width_mm does not match measured gripper_width_m multiplied by 1000')
    missing = evidence['missing_information']
    if not isinstance(missing, list) or any(not isinstance(v, str) or not v.strip() for v in missing):
        raise ValueError('missing_information must be a list of nonempty strings')
    return {
        'global_observation': _description(evidence['global_observation'], 'global_observation'),
        'wrist_observation': _description(evidence['wrist_observation'], 'wrist_observation'),
        'tcp_position_m': reported_tcp,
        'gripper_width_mm': width_mm,
        'missing_information': [v.strip() for v in missing],
    }
