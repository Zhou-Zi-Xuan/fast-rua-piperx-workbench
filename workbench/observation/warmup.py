"""Observe camera startup statistics without opening or changing any device.

Passing this gate establishes temporal BGR stability, not correct exposure or
white balance for a scene. Frames are never enhanced or returned by this module.
All timestamps use the same monotonic clock as CameraPair.
"""
from __future__ import annotations

import math
import time

MIN_FRAMES = 90
MIN_ELAPSED_S = 6.0
WINDOW_S = 2.0
MIN_WINDOW_FRAMES = 20
MAX_FRAME_AGE_S = 0.16
MAX_WAIT_S = 30.0
ABS_DRIFT_DN = 3.0
REL_DRIFT = 0.03


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def _means(value):
    if len(value) != 3:
        raise ValueError('BGR means must contain three channels')
    result = tuple(_number(v, 'BGR channel mean') for v in value)
    if any(v < 0 or v > 255 for v in result):
        raise ValueError('BGR channel means must be in [0, 255] DN')
    return result


def _luma(bgr):
    # Mean Rec.601 luma estimate on unmodified 8-bit BGR values, in DN.
    return .114 * bgr[0] + .587 * bgr[1] + .299 * bgr[2]


def evaluate_stability(histories, *, started, now, failure=None):
    """Pure judgment of {role: [(monotonic_timestamp, BGR_means), ...]}.

    Samples must be chronological. Repeated timestamps do not increase counts.
    The rolling window retains its one boundary sample at/before latest-2 s,
    so it actually covers at least two seconds despite discrete frame times.
    """
    started, now = _number(started, 'started'), _number(now, 'now')
    if now < started:
        raise ValueError('Monotonic time moved backwards')
    if failure is not None and failure is not False:
        raise RuntimeError('Camera capture failed: ' + str(failure))
    elapsed = now - started
    if elapsed >= MAX_WAIT_S:
        raise TimeoutError('Cameras did not become stable within 30 seconds')
    if not histories:
        raise ValueError('At least one camera is required')
    cameras = {}
    for role, history in histories.items():
        samples = []
        for stamp, bgr in history:
            stamp, bgr = _number(stamp, 'frame timestamp'), _means(bgr)
            if samples and stamp < samples[-1][0]:
                raise ValueError('Camera timestamps must be chronological')
            if not samples or stamp != samples[-1][0]:
                samples.append((stamp, bgr))
        if not samples:
            cameras[role] = {'ready': False, 'count': 0, 'pending': ['no fresh frames']}
            continue
        first_stamp, first_bgr = samples[0]
        latest_stamp, latest_bgr = samples[-1]
        boundary = latest_stamp - WINDOW_S
        start_index = 0
        for i, (stamp, _) in enumerate(samples):
            if stamp <= boundary:
                start_index = i
            else:
                break
        window = samples[start_index:]
        window_span = latest_stamp - window[0][0]
        window_means = [sum(v[c] for _, v in window) / len(window) for c in range(3)]
        drift = [max(v[c] for _, v in window) - min(v[c] for _, v in window) for c in range(3)]
        limits = [max(ABS_DRIFT_DN, REL_DRIFT * mean) for mean in window_means]
        age = now - latest_stamp
        frame_elapsed = latest_stamp - first_stamp
        pending = []
        if len(samples) < MIN_FRAMES:
            pending.append('fewer than 90 distinct frames')
        if frame_elapsed < MIN_ELAPSED_S:
            pending.append('less than 6 seconds since first frame')
        if window_span < WINDOW_S or len(window) < MIN_WINDOW_FRAMES:
            pending.append('insufficient 2-second stability window')
        if not 0 <= age <= MAX_FRAME_AGE_S:
            pending.append('latest frame is stale or in the future')
        if any(actual > allowed for actual, allowed in zip(drift, limits)):
            pending.append('BGR channel drift exceeds limit')
        cameras[role] = {
            'ready': not pending, 'count': len(samples), 'elapsed_s': frame_elapsed,
            'first_timestamp_monotonic_s': first_stamp, 'latest_timestamp_monotonic_s': latest_stamp,
            'first_bgr_mean_dn': list(first_bgr), 'latest_bgr_mean_dn': list(latest_bgr),
            'first_luma_mean_dn': _luma(first_bgr), 'latest_luma_mean_dn': _luma(latest_bgr),
            'latest_age_s': age, 'window_count': len(window), 'window_span_s': window_span,
            'window_bgr_mean_dn': window_means, 'window_bgr_drift_dn': drift,
            'window_bgr_drift_limit_dn': limits, 'pending': pending,
        }
    return {
        'ready': all(camera['ready'] for camera in cameras.values()), 'elapsed_s': elapsed,
        'criteria': {'minimum_distinct_frames': MIN_FRAMES, 'minimum_elapsed_s': MIN_ELAPSED_S,
                     'minimum_window_s': WINDOW_S, 'minimum_window_frames': MIN_WINDOW_FRAMES,
                     'maximum_latest_age_s': MAX_FRAME_AGE_S, 'maximum_wait_s': MAX_WAIT_S,
                     'absolute_bgr_drift_dn': ABS_DRIFT_DN, 'relative_bgr_drift': REL_DRIFT},
        'statistics': '80x60 INTER_AREA BGR means; Rec.601 mean luma estimate; unmodified source frames',
        'cameras': cameras,
    }


class StabilityTracker:
    """Reusable statistics tracker for CameraPair or an existing camera service."""

    def __init__(self, keys, started=None):
        self.started = time.monotonic() if started is None else _number(started, 'started')
        self.histories = {key: [] for key in keys}
        if not self.histories:
            raise ValueError('At least one camera is required')

    def add_statistics(self, role, stamp, bgr_means):
        """Add already computed means. Duplicate/out-of-order stamps are ignored."""
        history = self.histories[role]
        stamp = _number(stamp, 'frame timestamp')
        if history and stamp <= history[-1][0]:
            return False
        history.append((stamp, _means(bgr_means)))
        return True

    def add(self, role, stamp, bgr):
        """Read statistics from an existing BGR ndarray without changing it."""
        history = self.histories[role]
        stamp = _number(stamp, 'frame timestamp')
        if history and stamp <= history[-1][0]:
            return False
        if getattr(bgr, 'ndim', None) != 3 or bgr.shape[2] != 3 or str(bgr.dtype) != 'uint8':
            raise ValueError('Camera frame must be a nonempty uint8 BGR image')
        if bgr.shape[0] == 0 or bgr.shape[1] == 0:
            raise ValueError('Camera frame must be nonempty')
        import cv2
        small = cv2.resize(bgr, (80, 60), interpolation=cv2.INTER_AREA)
        return self.add_statistics(role, stamp, cv2.mean(small)[:3])

    def report(self, now=None, failure=None):
        return evaluate_stability(self.histories, started=self.started,
                                  now=time.monotonic() if now is None else now, failure=failure)


def wait_for_camera_stability(cams):
    """Wait at most 30 s on an already-running CameraPair; never open devices."""
    tracker = StabilityTracker(cams.keys)
    while True:
        with cams.lock:
            failure = cams.failure
            latest = dict(cams.latest)
        # Check failure/deadline even if no new frames arrive.
        tracker.report(failure=failure)
        for role in tracker.histories:
            if role not in latest:
                continue
            stamp, bgr = latest[role]
            age = time.monotonic() - _number(stamp, 'frame timestamp')
            if 0 <= age <= MAX_FRAME_AGE_S:
                tracker.add(role, stamp, bgr)
        with cams.lock:
            failure = cams.failure
        report = tracker.report(failure=failure)
        if report['ready']:
            return report
        time.sleep(min(.01, max(0., MAX_WAIT_S - report['elapsed_s'])))
