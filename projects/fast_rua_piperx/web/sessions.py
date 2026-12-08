"""Supervise the single web control session and stop it on operator heartbeat loss."""
from datetime import datetime
import fcntl
import os
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4

from records import PROJECT, RUNS, load, save, process_identity


LEASE_SECONDS = 12


class Sessions:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.folder = None
        self.writer = None
        self.owner = None
        self.reason = None
        self.closed = threading.Event()
        self.worker = threading.Thread(target=self.monitor, daemon=True)
        self.worker.start()

    def start(self, mode, task, confirmed, owner):
        if mode not in ('preview', 'execute', 'home'):
            raise ValueError('模式无效')
        if not isinstance(task, str) or not task.strip() or len(task) > 4000:
            raise ValueError('请填写任务（最多 4000 字）')
        if mode in ('home','execute') and confirmed is not True:
            raise ValueError('需要现场操作确认')
        if not isinstance(owner, str) or not 16 <= len(owner) <= 100:
            raise ValueError('页面连接无效')
        with self.lock:
            if self.closed.is_set() or self.process:
                raise RuntimeError('已有控制会话，请等待结束')
            with (PROJECT/'real/session.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError('已有命令行或其他控制会话') from None
            name = datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '-web-' + mode + '-' + uuid4().hex[:6]
            folder = RUNS/name
            folder.mkdir()
            session = dict(mode=mode, task=task, status='running', started=time.time(),
                           supervisor_pid=os.getpid(), supervisor_identity=process_identity(os.getpid()))
            save(folder/'session.json', session)
            if mode == 'home':
                args = [str(PROJECT/'real/return_home.py'), '--execute', '--confirm-empty-gripper']
            else:
                args = [str(PROJECT/'real/run.py'), mode, '--task', task, '--output', str(folder),
                        '--max-turns', '8' if mode == 'preview' else '25']
            reader, writer = os.pipe()
            try:
                with (folder/'console.log').open('wb') as log:
                    proc = subprocess.Popen([sys.executable, '-u', '-B', *args], cwd=PROJECT,
                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                        env=dict(os.environ, FAST_RUA_SUPERVISOR_FD=str(reader)), pass_fds=(reader,))
            except BaseException as exc:
                os.close(writer)
                save(folder/'session.json', dict(session, status='error', error=str(exc)))
                raise
            finally:
                os.close(reader)
            self.folder, self.process, self.writer = folder, proc, writer
            self.mode = mode
            self.owner, self.heartbeat, self.reason = owner, time.monotonic(), None
            return name

    def active(self):
        with self.lock:
            if self.process:
                return dict(id=self.folder.name, mode=self.mode, stopping=self.reason)
            with (PROJECT/'real/session.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return dict(external=True, mode='external', id=None)

    def beat(self, name, owner):
        with self.lock:
            if self.process and self.folder.name == name and self.owner == owner:
                self.heartbeat = time.monotonic()

    def stop(self, name, reason):
        with self.lock:
            if not self.process or self.folder.name != name:
                raise RuntimeError('当前会话已变更')
            if self.reason is None and self.process.poll() is None:
                self.reason = reason
                self.process.send_signal(signal.SIGINT)

    def reconcile(self):
        with self.lock:
            if not self.process:
                return
            rc = self.process.poll()
            if rc is None:
                if time.monotonic() - self.heartbeat > LEASE_SECONDS:
                    self.stop(self.folder.name, '控制页面失联超过 12 秒')
                return
            os.close(self.writer)
            session = load(self.folder/'session.json')
            result = load(self.folder/'result.json', {})
            status = result.get('status', 'error')
            if self.reason and status in ('error','stopped'):
                status = 'stopped'
            elif session['mode'] == 'home' and rc == 0:
                status = 'home_reached'
            session.update(status=status, returncode=rc, ended=time.time(), stop_reason=self.reason)
            if not result:
                result = dict(mode=session['mode'], task=session['task'], status=status,
                              reason=self.reason or (None if rc == 0 else '请查看运行终端输出'), physical_success=None)
                if status == 'home_reached':
                    result['completed_motion_calls'] = 1
                save(self.folder/'result.json', result)
            save(self.folder/'session.json', session)
            self.process = None

    def monitor(self):
        while not self.closed.wait(.25):
            self.reconcile()

    def close(self):
        self.closed.set()
        with self.lock:
            if self.process:
                self.stop(self.folder.name, '控制台服务关闭')
        if self.process:
            self.process.wait()
        self.reconcile()
        self.worker.join()
