"""本机的双 RealSense 枚举和 RGB 采集。"""
from contextlib import contextmanager
from pathlib import Path
import subprocess

import cv2

CAMERAS = {'global': '143523061715', 'wrist': '214523026574'}


def sdk_camera_serials():
    """Some D435i USB 2 configurations omit the USB serial. Match the SDK ASIC ID by USB path."""
    try:
        result = subprocess.run(['rs-enumerate-devices'], capture_output=True, text=True,
                                check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('USB 未提供相机序列号，RealSense SDK 也未能枚举设备') from exc
    serials = {}
    for block in result.stdout.split('Device info:')[1:]:
        fields = dict(tuple(part.strip() for part in line.split(':', 1))
                      for line in block.splitlines() if ':' in line)
        path, serial = fields.get('Physical Port'), fields.get('Asic Serial Number')
        if path and serial in CAMERAS.values():
            for parent in Path(path).resolve().parents:
                if (parent/'idVendor').is_file():
                    serials[parent] = serial
                    break
    return serials


def camera_devices(video_class=Path('/sys/class/video4linux'), *, roles=None):
    cameras = {}
    sdk_serials = None
    for dev in video_class.glob('video*'):
        interface = (dev/'device').resolve()
        usb = interface.parent
        try:
            if (dev/'index').read_text().strip() != '0':
                continue
            product = (usb/'product').read_text().strip()
            if 'realsense' not in product.lower():
                continue
            stream = (interface/'interface').read_text().strip().lower()
            if not stream.endswith((' rgb', ' color')):
                continue
        except FileNotFoundError:
            continue
        serial = (usb/'serial').read_text().strip() if (usb/'serial').is_file() else ''
        if not serial:
            if sdk_serials is None:
                sdk_serials = sdk_camera_serials()
            serial = sdk_serials.get(usb)
        if serial not in CAMERAS.values():
            continue
        if serial in cameras:
            raise RuntimeError(f'{product} 的 RGB 接口缺少唯一序列号，请核对连接')
        cameras[serial] = (product, '/dev/' + dev.name)

    devices = {}
    for role in CAMERAS if roles is None else roles:
        serial = CAMERAS[role]
        if serial not in cameras:
            raise RuntimeError(f'未找到 {role} 对应的 RealSense RGB 相机（SN {serial}）')
        product, device = cameras[serial]
        devices[role] = device
        print(f'{role}  {product}  SN {serial}  {device}', flush=True)
    return devices


@contextmanager
def open_camera(device):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise OSError(f'无法打开 {device}，请检查权限或关闭占用相机的程序')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        yield cap
    finally:
        cap.release()


def read_color(cap, device):
    ok, frame = cap.read()
    if not ok or frame.shape != (480, 640, 3):
        raise OSError(f'{device} 未能读取 640×480 彩色帧')
    return frame
