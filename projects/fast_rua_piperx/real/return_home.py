#!/usr/bin/env python3
"""Preflight return to the original six-zero home; move only with --execute."""
import argparse
import fcntl
from pathlib import Path
import signal
import numpy as np
from rig import GRIPPER_STROKE_M
from session_watch import watch_parent
from control import Controller,MotionRejected,TableClearanceError

def check_gripper(width,confirmed_empty):
    if not np.isfinite(width) or not 0<=width<=GRIPPER_STROKE_M:
        raise MotionRejected('Invalid gripper width feedback; inspect diagnostics before home return')
    if width>.003 and not confirmed_empty:
        raise MotionRejected(
            f'Gripper gap is {width*1000:.1f} mm; width alone cannot establish whether it is empty. '
            'Inspect the gripper and return path onsite. If empty and clear, rerun with '
            '--confirm-empty-gripper. The gripper will not be opened or closed by this script.')

def plan_zero(c, start):
    p,r=c.pose(np.zeros(6))
    plan=c.plan_from(start,p,r,.010)
    if np.max(np.abs(plan['trajectory'][-1][0])) > np.deg2rad(.5):
        raise MotionRejected('Cartesian home did not solve to the original six-zero joint branch')
    return plan

def home_plans(c, start):
    try:
        return [plan_zero(c, start)]
    except (MotionRejected,TableClearanceError):
        p,r=c.pose(start)
        if p[2] > c.table_z+.060 or r[2,0] > -np.cos(np.deg2rad(5)):
            raise
    lift=c.plan_from(start,p+[0.,0.,.040],r,.010)
    return [lift, plan_zero(c, lift['trajectory'][-1][0])]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--confirm-empty-gripper',action='store_true',
                        help='Operator has visually confirmed an empty gripper and clear home-return path')
    args=parser.parse_args()
    def cancel(*unused):
        raise KeyboardInterrupt('Operator interrupt')
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,cancel)
    watch_parent()
    with (Path(__file__).parent/'session.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def log(event):
            if event['kind']!='controller_ready':
                print(event,flush=True)
        c=Controller(log,allow_motion=args.execute)
        try:
            c.connect()
            q,_=c.read()
            print('Current joints (deg):',np.round(np.degrees(q[:6]),3),flush=True)
            print('Current gripper gap (mm):',round(q[6]*1000,2),flush=True)
            check_gripper(float(q[6]),args.confirm_empty_gripper)
            plans=home_plans(c,q[:6])
            if len(plans)>1:
                print('低位回零：已预检原姿态竖直抬升 40 mm 和后续回零路径。',flush=True)
            endpoint=plans[-1]['trajectory'][-1][0]
            print('Home preflight passed. Target joints (deg):',np.round(np.degrees(endpoint),3),flush=True)
            print('Estimated duration (s):',round(sum(p['duration_s'] for p in plans),1),flush=True)
            if not args.execute:
                print('PREVIEW ONLY: no robot commands sent.',flush=True)
                return
            c.execute(plans[0])
            if len(plans)>1:
                measured,_=c.read()
                c.execute(plan_zero(c,measured[:6]))
            q,_=c.read()
            if np.max(np.abs(q[:6]))>np.deg2rad(.5):
                raise RuntimeError('Home joint feedback exceeds 0.5 degrees; inspect the robot')
            print('HOME reached. Measured joints (deg):',np.round(np.degrees(q[:6]),3),flush=True)
        finally:
            c.close()

if __name__=='__main__':
    main()
