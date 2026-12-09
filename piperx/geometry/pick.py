"""等待驱动应答。"""
import queue
import time


def wait_for_service(transport, token):
    until=time.monotonic()+2
    while time.monotonic()<until:
        try: event=transport.events.get(timeout=.1)
        except queue.Empty: continue
        if event[:2]==('result',token):
            if not event[2]: raise RuntimeError(event[3])
            return
    raise RuntimeError('Control service timeout')
