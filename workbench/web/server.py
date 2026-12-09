#!/usr/bin/env python3
"""Local Fast-RUA observation and control console."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit, parse_qs

import cv2
from records import CAMERAS, PROJECT, detail, input_image, list_runs, run_path, save
from sessions import Sessions

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT/'real'))
from shared_frames import FrameFeed
from model_service.client import SSH_HOST

STATUS_SCRIPT = os.environ.get('FAST_RUA_STATUS_SCRIPT', '/data/nvme/LLM1/Fast-RUA/bin/services.py')


class Monitor:
    def __init__(self):
        self.closed = threading.Event()
        self.frames = {'phase': 'starting', 'views': {}}
        self.h200 = {'ready': None}
        self.robot = {'stamp': 0}
        self.threads = []
        for fn in (self.cameras, self.model, self.feedback):
            thread = threading.Thread(target=fn, daemon=True)
            self.threads.append(thread)
            thread.start()

    def cameras(self):
        feed = FrameFeed()
        try:
            while not self.closed.is_set():
                start = time.monotonic()
                feed.attach()
                channels, views = {}, {}
                for role in CAMERAS:
                    source = feed.status(role)
                    channels[role] = dict(phase=source['phase'], reason=source.get('reason'))
                    if not source.get('generation'):
                        continue
                    try:
                        meta, frame, _ = feed.read(role, source['generation'])
                    except (OSError, ValueError, RuntimeError):
                        continue
                    stamp = meta['stamp']
                    previous = self.frames['views'].get(role)
                    if previous and previous['stamp'] == stamp:
                        views[role] = previous
                    else:
                        ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
                        if ok:
                            views[role] = dict(stamp=stamp, unix=time.time()-(time.monotonic()-stamp),
                                              jpg=base64.b64encode(jpeg).decode())
                self.frames = dict(channels=channels, views=views)
                self.closed.wait(max(.005, .125 - (time.monotonic()-start)))
        finally:
            feed.close()

    def model(self):
        while not self.closed.is_set():
            try:
                result = subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=4',
                    '-o','StrictHostKeyChecking=yes',SSH_HOST,
                    shlex.join(['python3', STATUS_SCRIPT, 'status'])],
                    capture_output=True, text=True, check=True, timeout=9)
                info = json.loads(result.stdout)
                self.h200 = dict(ready=all(info[k]['ready'] is True for k in ('gateway','vllm')), services=info)
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
                self.h200 = dict(ready=False, reason=str(exc))
            self.closed.wait(15)

    def feedback(self):
        sys.path.insert(0, str(PROJECT.parent/'piperx/feedback'))
        while not self.closed.is_set():
            try:
                from hardware import read_only_joints
                with read_only_joints() as read:
                    while not self.closed.is_set():
                        try:
                            positions, stamp = read()
                            self.robot = dict(stamp=stamp, width_mm=round(float(positions[6])*1000, 1))
                        except RuntimeError as exc:
                            self.robot = dict(stamp=0, reason=str(exc))
                        self.closed.wait(.04)
            except Exception as exc:
                self.robot = dict(stamp=0, reason=str(exc))
                self.closed.wait(4)

    def close(self):
        self.closed.set()
        for thread in self.threads:
            thread.join()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, value, mime='application/json', code=200):
        if mime == 'application/json':
            value = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(value)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(value)

    def handle_request(self, write):
        try:
            host = self.headers.get('Host','')
            if not re.fullmatch(r'(127\.0\.0\.1|localhost)(:\d+)?', host):
                raise PermissionError('请通过本机地址访问')
            url = urlsplit(self.path)
            params = {k:v[-1] for k,v in parse_qs(url.query).items()}
            if write:
                if (self.headers.get('Origin') != 'http://' + host or
                    self.headers.get('X-PiperX-Control') != '1' or self.headers.get_content_type() != 'application/json'):
                    raise PermissionError('请求来源无效')
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 32768:
                    raise ValueError('请求长度无效')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('请求格式无效')
                self.post(url.path, body)
            else:
                self.get(url.path, params)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (PermissionError, FileNotFoundError, ValueError, KeyError, RuntimeError, OSError) as exc:
            code = 403 if isinstance(exc, PermissionError) else 404 if isinstance(exc, FileNotFoundError) else 409 if isinstance(exc, RuntimeError) else 400
            self.send_data({'error':str(exc)}, code=code)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def get(self, path, q):
        monitor = self.server.monitor
        if path in ('/', '/console.css', '/console.js'):
            name, mime = {'/':('index.html','text/html; charset=utf-8'), '/console.css':('console.css','text/css'),
                          '/console.js':('console.js','text/javascript')}[path]
            return self.send_data((HERE/name).read_bytes(), mime)
        if path == '/api/state':
            robot = monitor.robot
            return self.send_data(dict(active=self.server.sessions.active(), h200=monitor.h200,
                 robot=dict(robot, fresh=0 < time.monotonic()-robot['stamp'] < .5)))
        if path == '/api/live':
            frame = monitor.frames
            return self.send_data(dict(frame, views={k:dict(v, age=time.monotonic()-v['stamp'])
                                                     for k,v in frame['views'].items()}))
        if path == '/api/runs':
            return self.send_data(list_runs())
        folder = run_path(q.get('run'))
        turn = int(q.get('turn',0))
        if path == '/api/record':
            return self.send_data(detail(folder, turn))
        if path == '/api/input':
            return self.send_data(input_image(folder, turn, int(q['index'])), 'image/jpeg')
        if path == '/api/original':
            role = q['camera']
            if role not in CAMERAS:
                raise ValueError('未知相机')
            return self.send_data((folder/f"observation-{int(q['obs']):03d}"/(role+'.png')).read_bytes(),'image/png')
        if path == '/api/raw':
            if q['kind'] not in ('request','response','events','result'):
                raise ValueError('未知记录')
            source = {'events':'events.jsonl','result':'result.json'}.get(q['kind'], f"turn-{turn:02d}-{q['kind']}.json")
            return self.send_data((folder/source).read_bytes(), 'text/plain; charset=utf-8')
        raise FileNotFoundError(path)

    def post(self, path, body):
        sessions = self.server.sessions
        if path == '/api/start':
            return self.send_data({'id':sessions.start(body['mode'],body['task'],body.get('confirmed'),body['owner'])})
        if path == '/api/stop':
            sessions.stop(body['id'], '操作员请求停止')
        elif path == '/api/heartbeat':
            sessions.beat(body['id'],body['owner'])
        elif path == '/api/review':
            folder = run_path(body['id'])
            verdict, notes = body['verdict'], body['notes']
            if verdict not in ('success','failure','unrated') or not isinstance(notes,str) or len(notes)>4000:
                raise ValueError('评价或备注无效')
            active = sessions.active()
            if active and active['id'] == folder.name:
                raise RuntimeError('请在本次运行结束后评价')
            save(folder/'review.json', dict(verdict=verdict, notes=notes, updated=time.time()))
        else:
            raise FileNotFoundError(path)
        self.send_data({'ok':True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8780)
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1',args.port), Handler) as server:
        server.sessions = Sessions()
        server.monitor = Monitor()
        signal.signal(signal.SIGTERM, lambda *_: signal.raise_signal(signal.SIGINT))
        print(f'Fast-RUA / PiperX  http://127.0.0.1:{server.server_port}', flush=True)
        try:
            server.serve_forever(.25)
        except KeyboardInterrupt:
            pass
        finally:
            server.sessions.close()
            server.monitor.close()


if __name__ == '__main__':
    main()
