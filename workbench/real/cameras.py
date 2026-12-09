"""Persistent RealSense RGB-D plus wrist RGB; no robot writes."""
import json
from pathlib import Path
import time

import cv2
import numpy as np
from shared_frames import FrameFeed, HERE, ROOT, ROLES


class Cameras:
    def __init__(self, output):
        self.output = Path(output)
        self.feed = None

    def open(self):
        self.feed = FrameFeed()
        deadline = time.monotonic() + 38
        while time.monotonic() < deadline:
            self.feed.attach()
            statuses = {role: self.feed.status(role) for role in ROLES}
            for status in statuses.values():
                if status['phase'] == 'offline':
                    raise RuntimeError(status['reason'])
            if all(s['phase'] == 'ready' for s in statuses.values()):
                self.generations = {role: s['generation'] for role, s in statuses.items()}
                fixed = statuses['over_shoulder']
                self.intrinsics = fixed['intrinsics']
                self.warmup = dict(fixed['warmup'])
                self.warmup['cameras'] = {**fixed['warmup']['cameras'], **statuses['wrist']['warmup']['cameras']}
                self.warmup['elapsed_s'] = max(s['warmup']['elapsed_s'] for s in statuses.values())
                return
            time.sleep(.05)
        raise TimeoutError('等待双相机预热超时')

    def read_pair(self):
        parts = []
        for role in ROLES:
            status = self.feed.status(role)
            if status.get('generation') != self.generations[role] or status['phase'] != 'ready':
                raise RuntimeError(status.get('reason', '相机已重新连接，请重新开始本次运行'))
            parts.append(self.feed.read(role, self.generations[role]))
        (meta, rgb, depth), (wrist_meta, wrist, _) = parts
        return meta, rgb, depth, (wrist_meta['stamp'], wrist)

    def capture(self,read_state):
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            meta,global_rgb,depth_raw,pair=self.read_pair()
            try:
                reading,state_stamp=read_state()
            except RuntimeError:
                time.sleep(.02)
                continue
            if pair is None:
                continue
            wrist_stamp,wrist=pair
            stamps=[meta['stamp'],wrist_stamp,state_stamp]
            age=time.monotonic()-min(stamps)
            if max(stamps)-min(stamps)<=.1 and 0<=age<=.16:
                self.last={'frames':{'over_shoulder':global_rgb,'wrist':wrist.copy()},
                           'depth':depth_raw.astype(np.float32)*meta['depth_scale'],
                           'depth_raw':depth_raw,'reading':reading.copy(),'meta':meta,
                           'image_state_skew_s':max(stamps)-min(stamps),'age_s':age,
                           'state_stamp':state_stamp,'captured_unix':time.time()}
                return self.last
            time.sleep(.005)
        raise RuntimeError('Cannot pair fresh RGB-D, wrist RGB and robot feedback within 100 ms')

    def save(self,folder,snapshot):
        folder=Path(folder); folder.mkdir(parents=True,exist_ok=False)
        for name,frame in snapshot['frames'].items():
            if not cv2.imwrite(str(folder/(name+'.png')),frame):
                raise OSError('Image save failed')
        cv2.imwrite(str(folder/'depth.png'),snapshot['depth_raw'])
        meta={k:v for k,v in snapshot.items() if k not in ('frames','depth','depth_raw','reading')}
        meta['joints_and_gripper']=snapshot['reading'].tolist()
        meta['warmup']=self.warmup
        (folder/'snapshot.json').write_text(json.dumps(meta,indent=2)+'\n')

    def close(self):
        if self.feed:
            self.feed.close()
