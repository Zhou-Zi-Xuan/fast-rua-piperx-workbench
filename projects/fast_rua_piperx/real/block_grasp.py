"""Fit the installed blue tabletop cube at a model-selected fixed-camera pixel."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from vision import blue_candidates, grasp_xy, points_on_plane, square_yaw


@dataclass(frozen=True)
class BlockGrasp:
    xyz: tuple
    yaw: float
    top_z: float
    table_z: float

    def goto_args(self):
        return dict(xyz=self.xyz, pitch=90., yaw=self.yaw, roll=0.)


def measure_block(frame, depth, pixel, intrinsics, transform, table_z):
    """Return None for other objects. A selected blue cube needs local depth support."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    for center, contour in blue_candidates(hsv, 94):
        if cv2.pointPolygonTest(contour, tuple(pixel), False) >= 0:
            break
    else:
        return None

    # Use the surrounding annulus and depths consistent with the calibrated
    # table plane. This also works with a colored tabletop.
    col, row = np.rint(center).astype(int)
    y0, x0 = max(0, row-65), max(0, col-65)
    d = depth[y0:row+66, x0:col+66]
    v, u = np.indices(d.shape)
    v += y0
    u += x0
    k = intrinsics
    z = transform[2,3] + d * (transform[2,0]*(u-k['cx'])/k['fx'] +
                               transform[2,1]*(v-k['cy'])/k['fy'] + transform[2,2])
    valid = np.isfinite(d) & (d > .45) & (d < 1.2)
    radius = np.hypot(u-center[0], v-center[1])
    table = z[valid & (radius > 34) & (radius < 65) & (abs(z-table_z) < .035)]
    if len(table) < 180 or np.ptp(np.percentile(table, [25,75])) > .012:
        raise ValueError('Local tabletop depth is uncertain. Reobserve the unobstructed cube.')
    local_z = float(np.median(table))

    mask = np.zeros(d.shape, np.uint8)
    cv2.drawContours(mask, [contour - [x0,y0]], -1, 255, -1)
    interior = cv2.erode(mask, np.ones((5,5), np.uint8)) > 0
    central = interior & (abs(u-col) <= 3) & (abs(v-row) <= 3)
    top = z[central & valid & (abs(z-local_z-.025) <= .012)]
    if len(top) < max(25, .55*central.sum()) or np.ptp(np.percentile(top,[25,75])) > .008:
        raise ValueError('The blue top has insufficient reliable depth. Reselect it from a clear fixed view.')
    top_z = float(np.median(top))
    # Aim halfway down the measured sides. Leave 2 mm for tracking above
    # the controller's 10 mm minimum. Its full trajectory checks still apply.
    tip_z = max((top_z+local_z)/2, max(local_z,table_z)+.012)
    if top_z-tip_z < .004:
        raise ValueError(f'蓝块顶面 {1000*top_z:.1f} mm，可用指尖高度 {1000*tip_z:.1f} mm，'
                         '无法同时满足 4 mm 夹持深度和桌面净空。')
    xy = grasp_xy(points_on_plane(center, top_z, k, transform)[0])
    yaw = 90 + math.degrees(square_yaw(contour, top_z, k, transform))
    return BlockGrasp((*map(float,xy), float(tip_z)), float(yaw), top_z, local_z)
