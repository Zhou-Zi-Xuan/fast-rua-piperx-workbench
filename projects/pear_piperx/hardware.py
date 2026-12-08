"""只读相机和关节反馈。"""
from contextlib import contextmanager, ExitStack
import sys
import threading
import time

import numpy as np
from adapter import AXES, ROOT

sys.path[:0] = [str(ROOT / 'common/collection'), str(ROOT / 'common/tools')]
from record_k1 import camera_devices, open_camera, read_color
from piperx_transport import source_time


@contextmanager
def read_only_joints():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    latest = None
    def update(msg):
        nonlocal latest
        values = dict(zip(msg.name, msg.position))
        if not all(name in values for name in [*AXES, 'gripper']):
            return
        stamp = source_time(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9)
        data = np.array([values[name] for name in [*AXES, 'gripper']])
        if np.isfinite(data).all() and stamp:
            latest = data, stamp

    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node('pear_piperx_observer')
        try:
            node.create_subscription(JointState, '/feedback/joint_states', update, qos_profile_sensor_data)
            def read():
                rclpy.spin_once(node, timeout_sec=.04)
                if latest is None or time.monotonic() - latest[1] > .16:
                    raise RuntimeError('等待新鲜的 /feedback/joint_states 和夹爪开度')
                return latest
            yield read
        finally:
            node.destroy_node()


class CameraPair:
    def __init__(self, keys):
        self.keys = keys
        self.latest = {}
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.failure = None

    def read(self, role, device):
        try:
            with open_camera(device) as cap:
                while not self.closed.is_set():
                    frame = read_color(cap, device)
                    with self.lock:
                        self.latest[role] = (time.monotonic(), frame)
        except Exception as exc:
            self.failure = exc

    def snapshot(self, state_stamp):
        if self.failure:
            raise RuntimeError("相机采集失败") from self.failure
        with self.lock:
            frames = dict(self.latest)
        if frames.keys() != self.keys.keys():
            raise RuntimeError("等待双相机画面")
        stamps = [t for t, _ in frames.values()] + [state_stamp]
        if max(stamps)-min(stamps) > .10 or time.monotonic()-min(stamps) > .16:
            raise RuntimeError("双相机和关节反馈未同步或已过期")
        return {self.keys[role]: frame for role, (_, frame) in frames.items()}, min(stamps)


@contextmanager
def connected():
    with ExitStack() as stack:
        devices = camera_devices()
        cams = CameraPair({'global': 'agentview', 'wrist': 'wrist'})
        threads = [threading.Thread(target=cams.read, args=item, daemon=True) for item in devices.items()]
        for thread in threads:
            thread.start()
            stack.callback(thread.join, 1.)
        stack.callback(cams.closed.set)
        read = stack.enter_context(read_only_joints())
        yield Robot(read, cams)


class Robot:
    def __init__(self, read, cams):
        self.read = read
        self.cams = cams

    def observe(self):
        until = time.monotonic() + 8.
        while True:
            try:
                reading, stamp = self.read()
                frames, _ = self.cams.snapshot(stamp)
                return reading, frames
            except RuntimeError:
                if self.cams.failure:
                    raise RuntimeError('双相机采集失败') from self.cams.failure
                if time.monotonic() >= until:
                    raise
                time.sleep(.015)
