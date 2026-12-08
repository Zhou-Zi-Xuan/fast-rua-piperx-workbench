"""Capture the first 90 RGB frames without exposure changes or robot access."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT.parents[1]/'common/collection'))
from record_k1 import camera_devices, open_camera, read_color

out = PROJECT/'runs'/(datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-camera-startup')
out.mkdir(parents=True, exist_ok=False)
devices = camera_devices()
samples = {1, 2, 3, 5, 10, 15, 30, 45, 60, 90}

def controls(path):
    p = subprocess.run(['v4l2-ctl', '-d', path, '--all'], capture_output=True, text=True)
    return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}

def capture(role, path):
    result = {'device': path, 'before': controls(path), 'frames': []}
    started = time.monotonic()
    with open_camera(path) as cap:
        result['format'] = {'fourcc': int(cap.get(cv2.CAP_PROP_FOURCC)),
                            'fps': cap.get(cv2.CAP_PROP_FPS),
                            'width': cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                            'height': cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}
        for n in range(1, 91):
            frame = read_color(cap, path)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            row = {'frame': n, 'seconds_from_open': time.monotonic() - started,
                   'luma_mean': float(gray.mean()),
                   'bgr_mean': frame.mean(axis=(0, 1)).tolist(),
                   'dark_fraction': float((gray < 20).mean()),
                   'saturated_fraction': float((gray > 250).mean())}
            if n in samples:
                row['file'] = f'{role}-{n:03d}.png'
                if not cv2.imwrite(str(out / row['file']), frame):
                    raise RuntimeError('Could not save diagnostic image')
                print(role, json.dumps(row), flush=True)
            result['frames'].append(row)
        result['during_final'] = controls(path)
    result['after'] = controls(path)
    return role, result

with ThreadPoolExecutor(max_workers=2) as pool:
    report = dict(pool.map(lambda item: capture(*item), devices.items()))
(out / 'diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
print('OUTPUT=' + str(out))
