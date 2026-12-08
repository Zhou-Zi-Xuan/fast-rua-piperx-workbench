"""将实测关节角变换到末端位姿。"""
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'projects/blue_block_pick'))
from motion import Arm, AXES, TIP


def rpy(rot):
    # Same gimbal-lock representative as PEAR MotionController._matrix_to_rpy.
    sp = np.clip(-rot[2, 0], -1., 1.)
    if abs(sp) >= 1. - 1e-9:
        return np.array([0., math.asin(sp), math.atan2(-rot[0, 1], rot[1, 1])])
    return np.array([math.atan2(rot[2, 1], rot[2, 2]), math.asin(sp), math.atan2(rot[1, 0], rot[0, 0])])


def pose(arm, joints):
    flange = arm.chain(joints)[-1]
    return flange[:3, 3] + TIP * flange[:3, 2], rpy(flange[:3, :3])
