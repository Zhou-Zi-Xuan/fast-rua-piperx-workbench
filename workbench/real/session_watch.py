"""Interrupt a web-launched runner if its supervising service disappears."""
import os
import signal
import threading


def watch_parent():
    value = os.environ.pop('FAST_RUA_SUPERVISOR_FD', None)
    if value is None:
        return
    fd = int(value)
    os.set_inheritable(fd, False)

    def on_disconnect():
        with os.fdopen(fd, 'rb') as pipe:
            pipe.read(1)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=on_disconnect, daemon=True).start()
