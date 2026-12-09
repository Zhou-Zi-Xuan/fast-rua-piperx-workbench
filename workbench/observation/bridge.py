#!/usr/bin/env python3
"""PiperX RGB/state -> Fast-RUA native tool-call preview. No robot action execution."""
from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error

from model_service.client import API_BASE, MODEL, SSH_HOST, infer, tool_schema
from observation.evidence import validate_evidence
from observation.warmup import StabilityTracker, wait_for_camera_stability

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DEFAULT_ROOT = PROJECT.parent
READ_ONLY_METHODS = {'state', 'look', 'image', 'camera', 'task'}
STATION_CAMERAS = 'http://127.0.0.1:8765/api/cameras'


class StationUnavailable(RuntimeError):
    """No camera station is listening; direct capture may be used instead."""


def station_timing(data, sent, received, state_stamp):
    """Conservative clock bound: the existing API reports its oldest image age."""
    age = data.get('age')
    if (data.get('error') or data.get('pose_error') or not data.get('ready')
            or not isinstance(age, (int, float)) or not math.isfinite(age) or age < 0):
        raise RuntimeError('Station cameras/state are not ready: ' + str(data.get('error') or data.get('pose_error')))
    # The API computes age between send and receive. Its two images differ by <=100 ms.
    oldest_lower = sent - age
    newest_upper = min(received, received - age + .10)
    skew_bound = max(abs(state_stamp - oldest_lower), abs(state_stamp - newest_upper))
    age_bound = received - oldest_lower
    if age_bound > .16 or not 0 <= received - state_stamp <= .16 or skew_bound > .10:
        raise RuntimeError(f'Waiting for fresh synchronized Station RGB/state (skew bound {skew_bound:.4f}s)')
    return {'camera_api_age_s': age, 'http_round_trip_s': received - sent,
            'image_age_upper_bound_s': age_bound, 'image_state_skew_upper_bound_s': skew_bound,
            'joint_state_age_s': received - state_stamp}


def station_observations():
    """Read the existing camera owner's GET endpoint plus an independent ROS subscriber."""
    import cv2
    import numpy as np
    from hardware import read_only_joints

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    until = time.monotonic() + 30.
    stability = StabilityTracker(('agentview', 'wrist'))
    previous_jpeg = {}
    with read_only_joints() as read:
        while True:
            try:
                reading, state_stamp = read()
                sent = time.monotonic()
                try:
                    with opener.open(STATION_CAMERAS, timeout=2.) as response:
                        data = json.load(response)
                except urllib.error.URLError as exc:
                    if isinstance(exc.reason, ConnectionRefusedError):
                        raise StationUnavailable('No local PEAR Station is listening') from exc
                    raise RuntimeError('Cannot read existing Station cameras: ' + str(exc)) from exc
                received = time.monotonic()
                timing = station_timing(data, sent, received, state_stamp)
                frames = {}
                for role in ('agentview', 'wrist'):
                    image_url = data.get('images', {}).get(role, '')
                    if not image_url.startswith('data:image/jpeg;base64,'):
                        raise ValueError(f'Station returned no actual JPEG for {role}')
                    encoded = base64.b64decode(image_url.split(',', 1)[1], validate=True)
                    frame = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is None or frame.shape != (480, 640, 3):
                        raise ValueError(f'Station {role} image is not 640x480 BGR')
                    frames[role] = frame
                    if encoded != previous_jpeg.get(role):
                        stability.add(role, sent - data['age'], frame)
                        previous_jpeg[role] = encoded
                warmup = stability.report()
                if not warmup['ready']:
                    time.sleep(.03)
                    continue
                return reading, frames, {
                    'mode': 'live_read_only', 'captured_unix_s': time.time(),
                    'camera_provider': 'existing PEAR Station read-only GET endpoint',
                    'camera_endpoint': STATION_CAMERAS, 'camera_encoding_received': 'JPEG quality 82',
                    'state_provider': 'independent /feedback/joint_states subscriber',
                    'camera_stability': warmup,
                    'synchronization': 'conservative image/state skew <=100 ms and age <=160 ms',
                    **timing}
            except StationUnavailable:
                raise
            except RuntimeError:
                if time.monotonic() >= until:
                    raise
                time.sleep(.015)


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def observations(root, mode, episode, frame, camera_source='auto'):
    """Reuse the locally audited observation/FK code; never instantiate RosTransport."""
    feedback_dir = root / 'piperx/feedback'
    sys.path.insert(0, str(feedback_dir))
    from replay import recorded
    from adapter import Arm, pose

    arm = Arm()  # Reads the installed URDF and constructs numerical FK only.
    if mode == 'replay':
        reading, frames = recorded(episode, frame)
        source = {'mode': 'recorded', 'episode': str(episode.resolve()), 'frame_index': frame,
                  'synchronization': 'existing recorder pairs images/state within 100 ms'}
    else:
        if camera_source != 'direct':
            try:
                reading, frames, source = station_observations()
            except StationUnavailable:
                if camera_source == 'station':
                    raise
            else:
                camera_source = 'captured'
        # Direct capture opens the cameras and subscribes to JointState.
        if camera_source != 'captured':
            from hardware import connected
            with connected() as robot:
                print('Waiting for both RGB cameras to stabilize after startup...', flush=True)
                warmup = wait_for_camera_stability(robot.cams)
                reading, frames = robot.observe()
            source = {'mode': 'live_read_only', 'captured_unix_s': time.time(),
                      'camera_provider': 'direct Video4Linux camera capture',
                      'camera_stability': warmup,
                      'synchronization': 'existing CameraPair requires <=100 ms skew and <=160 ms age'}
    position, angles = pose(arm, reading[:6])
    return {
        'schema': 1, 'robot': 'AgileX PiperX, 6 joints, installed AGX parallel gripper',
        'frame': 'base_link', 'position_units': 'metres',
        'orientation_convention': 'fixed-axis xyz roll/pitch/yaw in radians; not FR3 RoboLab angle convention',
        'joint_positions_rad': reading[:6].tolist(), 'gripper_width_m': float(reading[6]),
        'tcp_position_m': position.tolist(), 'tcp_rpy_rad': angles.tolist(),
        'T_base_flange': arm.chain(reading[:6])[-1].tolist(), 'flange_to_tip_z_m': 0.1425,
        'source': source, 'depth_available': False, 'sam3_available': False,
        'motion_commands_sent': 0, 'generated_code_executed': False,
    }, {'global': frames['agentview'], 'wrist': frames['wrist']}


def save_observation(output, metadata, frames):
    import cv2
    metadata['images'] = {}
    for role in ('global', 'wrist'):
        image = frames[role]
        if image is None or image.shape != (480, 640, 3):
            raise ValueError(f'{role}: expected an actual 640x480 BGR image')
        target = output / f'{role}.png'
        if not cv2.imwrite(str(target), image):
            raise OSError(f'Cannot save {target}')
        metadata['images'][role] = {'file': target.name, 'width': 640, 'height': 480,
                                    'format': 'RGB PNG', 'rotation_applied_degrees': 0}
    json_write(output / 'snapshot.json', metadata)
    return output / 'snapshot.json'


def request_body(snapshot_path, task, model, max_tokens):
    snapshot_path = snapshot_path.resolve()
    metadata = json.loads(snapshot_path.read_text(encoding='utf-8'))
    content = [{'type': 'text', 'text': (
        'Operator task: ' + task + '\n\n'
        'Current stage: observation-only first-turn inference. Read both actual images and the measured state. '
        'Return exactly one native python tool call containing print({...}) with the five literal fields '
        'global_observation, wrist_observation, tcp_position_m, gripper_width_mm, and missing_information. '
        'Describe the supplied images directly; copy the measured TCP and convert the measured gripper width to millimetres. '
        'Do not request observations or call any robot method. Do not invent depth or object coordinates. '
        'The returned source is saved for inspection and is never executed.\n\n'
        'Measured snapshot:\n' + json.dumps(metadata, ensure_ascii=False, allow_nan=False))}]
    for role in ('global', 'wrist'):
        path = (snapshot_path.parent / metadata['images'][role]['file']).resolve()
        if not path.is_relative_to(snapshot_path.parent):
            raise ValueError('Image path escapes its snapshot directory')
        mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
        content.extend([
            {'type': 'text', 'text': f'Actual PiperX {role} camera, 640x480, native orientation:'},
            {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')}}
        ])
    tools = tool_schema()
    return {'model': model, 'messages': [
        {'role': 'system', 'content': (HERE / 'prompt.md').read_text(encoding='utf-8')},
        {'role': 'user', 'content': content}],
        'tools': tools, 'tool_choice': 'auto', 'stream': False, 'temperature': 0.0,
        'top_p': 1.0, 'max_tokens': max_tokens,
        'chat_template_kwargs': {'enable_thinking': False}}


def validate_response(reply):
    choices = reply.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError('Expected exactly one completion choice')
    choice = choices[0]
    if choice.get('finish_reason') == 'length':
        raise ValueError('Completion was truncated; this is not a complete tool call')
    message = choice.get('message', {})
    calls = message.get('tool_calls') or []
    if not calls:
        raise ValueError('Model returned no native python/finish tool call')
    proposals = []
    for call in calls:
        func = call.get('function', {})
        name = func.get('name')
        args = json.loads(func.get('arguments', '{}'))
        if name == 'python':
            code = args.get('code')
            if not isinstance(code, str) or not code.strip():
                raise ValueError('python tool requires nonempty source in arguments.code')
            tree = ast.parse(code, mode='exec')  # Parse only. There is no eval/exec/compile call.
            robot_calls = sorted({n.func.attr for n in ast.walk(tree)
                                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                                  and isinstance(n.func.value, ast.Name) and n.func.value.id == 'robot'})
            unsupported = sorted(set(robot_calls) - READ_ONLY_METHODS)
            proposals.append({'tool': name, 'code': code, 'python_syntax_valid': True,
                              'robot_methods_requested': robot_calls,
                              'unsupported_in_observation_stage': unsupported, 'executed': False})
        elif name == 'finish':
            if args.get('status') not in {'no_budget', 'stuck', 'keep_partial'} or not isinstance(args.get('summary'), str):
                raise ValueError('Invalid native finish tool arguments')
            proposals.append({'tool': name, 'arguments': args, 'executed': False})
        else:
            raise ValueError(f'Unknown tool: {name!r}')
    return proposals


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['observe', 'live', 'replay', 'infer'])
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--episode', type=Path)
    parser.add_argument('--frame', type=int, default=50)
    parser.add_argument('--snapshot', type=Path, help='Existing bridge snapshot.json for infer mode')
    parser.add_argument('--camera-source', choices=['auto', 'station', 'direct'], default='auto',
                        help='auto reuses the existing camera Station; direct opens camera devices')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--task', default='Inspect the scene and describe the visible objects and measured arm state.')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--api-base', default=API_BASE)
    parser.add_argument('--ssh-host', default=SSH_HOST)
    parser.add_argument('--direct', action='store_true', help='Call api-base locally instead of over SSH')
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--max-tokens', type=int, default=1536)
    args = parser.parse_args(argv)
    if args.frame < 0 or not args.task.strip() or args.timeout <= 0 or args.max_tokens < 1:
        parser.error('Invalid frame/task/timeout/token budget')
    if (args.mode == 'infer') != bool(args.snapshot):
        parser.error('--snapshot is required only for infer mode')
    output = args.output or PROJECT / 'runs' / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '-' + args.mode)
    output.mkdir(parents=True, exist_ok=False)
    print('OUTPUT=' + str(output.resolve()), flush=True)
    try:
        snapshot = args.snapshot
        if args.mode != 'infer':
            episode = args.episode or args.root / 'data/demonstrations/episode_20261204_112306_044813'
            metadata, frames = observations(args.root, args.mode, episode, args.frame, args.camera_source)
            snapshot = save_observation(output, metadata, frames)
            print(json.dumps(metadata, ensure_ascii=False), flush=True)
        if args.mode == 'observe':
            return 0
        body = request_body(snapshot, args.task, args.model, args.max_tokens)
        json_write(output / 'request.json', body)
        started = time.monotonic()
        reply = infer(body, args.api_base, args.ssh_host, args.timeout, args.direct)
        elapsed = time.monotonic() - started
        json_write(output / 'response.json', reply)
        proposals = validate_response(reply)
        metadata = json.loads(snapshot.read_text(encoding='utf-8'))
        evidence = validate_evidence(proposals, metadata)
        report = {'model': reply.get('model'), 'source_snapshot': str(snapshot.resolve()),
                  'wall_seconds': elapsed, 'usage': reply.get('usage'), 'proposals': proposals,
                  'native_tool_protocol_valid': True, 'observation_contract_followed': True,
                  'evidence': evidence, 'measured_state_verified': True,
                  'state_tolerance': {'tcp_m': 1e-4, 'gripper_mm': 0.1},
                  'visual_correctness_automatically_verified': False,
                  'motion_commands_sent': 0, 'generated_code_executed': False,
                  'scope': 'single-turn actual Fast-RUA RGB plus measured state inference; no task execution'}
        json_write(output / 'result.json', report)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        json_write(output / 'error.json', {'type': type(exc).__name__, 'message': str(exc),
                                          'motion_commands_sent': 0, 'generated_code_executed': False})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
