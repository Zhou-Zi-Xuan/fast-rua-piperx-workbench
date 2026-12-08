"""One camera reader for CLI and dashboard. Publish timestamped frames on Linux tmpfs."""
import fcntl
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
import threading
import time
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
from rig import CALIBRATION, ROOT
sys.path[:0] = [str(HERE.parent), str(ROOT/'common/collection')]
from record_k1 import camera_devices, open_camera, read_color
from observation.warmup import StabilityTracker

ROLES = ('over_shoulder', 'wrist')


def atomic_write(path, *parts):
    temp = path.with_suffix('.part')
    with temp.open('wb') as stream:
        for part in parts:
            stream.write(part)
    temp.replace(path)


class GlobalStream:
    def __init__(self, root):
        self.root = root
        self.proc = None

    def frames(self):
        device = camera_devices(roles=('global',))['global']
        if not Path(device).exists():
            raise OSError(f'未找到 {device}')
        with (self.root/'rgbd.err').open('wb') as errors:
            self.proc = subprocess.Popen([str(HERE/'rgbd_stream')], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        try:
            if self._line() != b'READY':
                raise RuntimeError('固定相机 RGB-D 启动失败')
            while True:
                yield self.global_frame()
        finally:
            self.close()

    def _read(self,n):
        out=bytearray()
        deadline=time.monotonic()+5.
        while len(out)<n:
            left=deadline-time.monotonic()
            if left<=0 or not select.select([self.proc.stdout],[],[],left)[0]:
                raise TimeoutError('RGB-D subprocess did not answer')
            part=self.proc.stdout.read(min(n-len(out),1048576))
            if not part:
                raise RuntimeError('RGB-D subprocess exited; see rgbd.err')
            out.extend(part)
        return bytes(out)

    def _line(self):
        out=bytearray()
        while len(out)<4096:
            char=self._read(1)
            if char==b'\n':
                return bytes(out)
            out.extend(char)
        raise RuntimeError('Invalid RGB-D header')

    def global_frame(self):
        self.proc.stdin.write(b'frame\n')
        meta=json.loads(self._line())
        rgb=np.frombuffer(self._read(640*480*3),np.uint8).reshape(480,640,3).copy()
        depth=np.frombuffer(self._read(640*480*2),'<u2').reshape(480,640).copy()
        return meta,rgb,depth

    def close(self):
        if self.proc:
            try:
                self.proc.stdin.write(b'quit\n')
                self.proc.wait(timeout=4)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc.stdin.close(); self.proc.stdout.close()


def wrist_frames():
    device = camera_devices(roles=('wrist',))['wrist']
    with open_camera(device) as capture:
        while True:
            frame = read_color(capture, device)
            yield {'stamp': time.monotonic()}, frame, None


class FrameFeed:
    def __init__(self, root=None):
        self.root = root or Path('/dev/shm') / f'fast-rua-piperx-{os.getuid()}'
        self.root.mkdir(mode=0o700, exist_ok=True)
        if self.root.is_symlink() or self.root.stat().st_uid != os.getuid() or self.root.stat().st_mode & 0o077:
            raise RuntimeError('相机共享目录权限异常')
        self.stop = threading.Event()
        self.owner = None
        self.threads = []

    def attach(self):
        if self.owner:
            return
        lock = (self.root/'capture.lock').open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return
        self.owner = lock
        for role in ROLES:
            self.set_status(role, 'starting')
        for role in ROLES:
            thread = threading.Thread(target=self.produce, args=(role,), name='capture-'+role, daemon=True)
            self.threads.append(thread)
            thread.start()

    def set_status(self, role, phase, **fields):
        atomic_write(self.root/(role+'-status.json'), json.dumps(dict(phase=phase, **fields)).encode())

    def produce(self, role):
        name = 'global' if role == 'over_shoulder' else role
        while not self.stop.is_set():
            generation = uuid4().hex
            previous_stamp = None
            ready = False
            frames = GlobalStream(self.root).frames() if name == 'global' else wrist_frames()
            self.set_status(role, 'warming', generation=generation)
            tracker = StabilityTracker([name])
            try:
                for meta, rgb, depth in frames:
                    if self.stop.is_set():
                        break
                    if meta['stamp'] != previous_stamp:
                        self.publish(role, generation, meta, rgb, depth)
                        previous_stamp = meta['stamp']
                    if not ready:
                        tracker.add(name, meta['stamp'], rgb)
                        report = tracker.report()
                        if report['ready']:
                            fields = {'warmup':report}
                            if name == 'global':
                                saved = json.loads((CALIBRATION/'color_intrinsics.json').read_text())
                                if any(abs(meta[k]-saved[k])>.1 for k in ('fx','fy','cx','cy')) or any(abs(v)>1e-7 for v in meta['distortion']):
                                    raise RuntimeError('固定相机内参与标定不匹配')
                                fields['intrinsics'] = {k:meta[k] for k in ('width','height','fx','fy','cx','cy','distortion')}
                            self.set_status(role,'ready',generation=generation,**fields)
                            ready = True
                    if name == 'global':
                        self.stop.wait(.035)
            except Exception as exc:
                self.set_status(role, 'offline', reason=str(exc))
            finally:
                frames.close()
            self.stop.wait(3)

    def publish(self, role, generation, meta, rgb, depth):
        header = json.dumps(dict(meta=meta, generation=generation)).encode()
        parts = [struct.pack('!I',len(header)), header, rgb]
        if depth is not None:
            parts.append(depth)
        atomic_write(self.root/(role+'.bin'), *parts)

    def status(self, role):
        try:
            return json.loads((self.root/(role+'-status.json')).read_bytes())
        except FileNotFoundError:
            return {'phase':'starting'}

    def read(self, role, generation):
        data = (self.root/(role+'.bin')).read_bytes()
        size, = struct.unpack_from('!I',data)
        offset = 4 + size
        header = json.loads(data[4:offset])
        if header['generation'] != generation:
            raise RuntimeError('等待本次相机连接的新帧')
        rgb = np.frombuffer(data, np.uint8, 640*480*3, offset).reshape(480,640,3)
        depth = None
        if role == 'over_shoulder':
            depth = np.frombuffer(data,'<u2',640*480,offset+rgb.nbytes).reshape(480,640)
        return header['meta'], rgb, depth

    def close(self):
        if self.owner:
            self.stop.set()
            for thread in self.threads:
                thread.join()
            for role in ROLES:
                self.set_status(role,'offline',reason='采集进程已退出')
            self.owner.close()
            self.owner = None
