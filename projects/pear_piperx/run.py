"""读取已录制的双目图像和同步关节状态。"""
import json

import cv2
import numpy as np
from adapter import AXES, Arm


def recorded(folder, index):
    events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
    def stream(name):
        return [e for e in events if e['stream'] == name]
    fixed = stream('global')[index]
    stamp = fixed['host_ns']
    wrist = min(stream('wrist'), key=lambda e: abs(stamp - e['host_ns']))
    joints = min(stream('state'), key=lambda e: abs(stamp - e['host_ns']))
    stamps = [e['host_ns'] for e in (fixed, wrist, joints)]
    if max(stamps) - min(stamps) > 100_000_000:
        raise ValueError('录像的两个视角与关节状态相差超过 100 ms')
    positions = dict(zip(joints['names'], joints['positions'], strict=True))
    frames = {name: cv2.imread(str(folder / e['file'])) for name, e in [('agentview', fixed), ('wrist', wrist)]}
    return np.array([positions[k] for k in [*AXES, 'gripper']]), frames
