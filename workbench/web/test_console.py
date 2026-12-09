"""Hardware-free regressions for web session ownership, evidence and frame transport."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from records import PROJECT, detail, load, save
import sessions

sys.path.insert(0, str(PROJECT/'real'))
from cameras import Cameras
from shared_frames import FrameFeed


class FrameTests(unittest.TestCase):
    def test_shared_source_preserves_depth_and_rejects_old_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed = FrameFeed(Path(tmp))
            reader = FrameFeed(Path(tmp))
            with patch.object(FrameFeed,'produce',lambda self,role:self.stop.wait()):
                feed.attach()
                try:
                    reader.attach()
                    self.assertIsNone(reader.owner)
                    rgb = np.full((480,640,3),87,np.uint8)
                    depth = np.full((480,640),622,np.uint16)
                    stamp = time.monotonic()
                    for role in ('wrist','over_shoulder'):
                        feed.publish(role,'one',dict(stamp=stamp,depth_scale=.001),rgb,depth if role=='over_shoulder' else None)
                        feed.set_status(role,'ready',generation='one')
                    cams = Cameras(tmp)
                    cams.feed = reader
                    cams.generations = dict(wrist='one',over_shoulder='one')
                    snap = cams.capture(lambda:(np.zeros(7),stamp))
                    np.testing.assert_array_equal(snap['frames']['wrist'],rgb)
                    np.testing.assert_array_equal(snap['depth_raw'],depth)
                    self.assertAlmostEqual(float(snap['depth'][0,0]),.622)
                    feed.set_status('wrist','warming',generation='two')
                    with self.assertRaises(RuntimeError):
                        cams.read_pair()
                finally:
                    feed.close()

    def test_archived_requests_with_multiple_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            contents = [{'type':'text','text':k} if i%2==0 else {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,AA=='}}
                        for i,k in enumerate(('over_shoulder','','wrist','','wrist',''))]
            save(d/'turn-02-request.json',dict(messages=[dict(content=contents)]))
            save(d/'turn-02-inputs.json',[1,1,5])
            self.assertEqual([i['observation'] for i in detail(d,2)['images']],[1,1,5])


class SessionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        (self.project/'real').mkdir()
        self.runs = self.project/'runs'
        self.runs.mkdir()
        self.enterContext(patch.object(sessions,'PROJECT',self.project))
        self.enterContext(patch.object(sessions,'RUNS',self.runs))
        # The surrogate receives the real parent pipe and records an orderly interrupt.
        (self.project/'real/run.py').write_text(
            "import signal, sys, time\nfrom pathlib import Path\n"
            f"sys.path.insert(0,{str(PROJECT/'real')!r})\nfrom session_watch import watch_parent\n"
            "folder=Path(sys.argv[sys.argv.index('--output')+1])\n"
            "watch_parent()\n(folder/'started').touch()\n"
            "try: time.sleep(30)\nexcept KeyboardInterrupt: (folder/'stopped').touch()\n")
        self.s = sessions.Sessions()
        self.addCleanup(self.s.close)
        self.owner = 'page-'+'a'*16

    def wait(self, predicate):
        deadline = time.monotonic()+4
        while not predicate() and time.monotonic()<deadline:
            time.sleep(.015)
        self.assertTrue(predicate())

    def start(self):
        name = self.s.start('preview','新任务',False,self.owner)
        self.wait(lambda:(self.runs/name/'started').exists())
        return name

    def test_single_owner_and_operator_stop(self):
        name = self.start()
        with self.assertRaises(RuntimeError):
            self.start()
        self.s.stop(name,'操作员请求停止')
        self.wait(lambda:self.s.active() is None)
        self.assertTrue((self.runs/name/'stopped').exists())
        session = load(self.runs/name/'session.json')
        self.assertEqual((session['status'],session['task']),('stopped','新任务'))

    def test_lost_heartbeat_stops_child_even_if_observer_remains(self):
        name = self.start()
        with self.s.lock:
            self.s.heartbeat -= sessions.LEASE_SECONDS+1
            self.s.beat(name,'unrelated-observer')
        self.wait(lambda:self.s.active() is None)
        self.assertTrue((self.runs/name/'stopped').exists())
        self.assertIn('失联',load(self.runs/name/'session.json')['stop_reason'])

    def test_home_and_execute_require_onsite_confirmation(self):
        for mode in ('home','execute'):
            with self.assertRaises(ValueError):
                self.s.start(mode,'task',False,self.owner)
        self.assertFalse(list(self.runs.iterdir()))


if __name__ == '__main__':
    unittest.main()
