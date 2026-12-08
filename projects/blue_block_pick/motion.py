"""Joint-limit constrained top-down IK for the calibrated PiPER-X gripper."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from vision import CAL, ROOT, grasp_xy, read_json

URDF = ROOT/'common/ros2_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper_x/urdf/piper_x_description.urdf'
AXES = [f'joint{i}' for i in range(1,7)]
# Flange joint to the fingertip plane in the installed AGX gripper URDF.
TIP = .1425
# Effective vertical reach in the global camera's table-height reference.
# Run 20261204_202201: measured flange Z 169.16 mm, estimated table Z
# 17.19 mm, physical tip clearance 38 mm with the tool pointing down.
PICK_TIP = .16916 - .01719 - .038
GRASP_CLEARANCE = .017  # planned fingertip height above the local table at closure
MAX_VERTICAL_TILT_DEG = 5.0
PLANNED_VERTICAL_TILT_DEG = 4.5  # reserve tracking margin for the measured MOVE J


class TableClearanceError(ValueError):
    """A measured pose or a proposed move breached the configured table clearance."""


class TableGuard:
    """Estimate the lower gripper edge relative to the surveyed board plane."""
    def __init__(self, minimum_mm):
        self.arm = Arm()
        extr = read_json(CAL / 'base_from_global.json')
        pose = np.asarray(extr['T_base_from_board'], dtype=float)
        if (extr['units'] != 'm' or extr['parent'] != 'base_link' or pose.shape != (4, 4)
                or not np.isfinite(pose).all()
                or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5)
                or abs(pose[2,2]) < .95):
            raise ValueError('桌面标定平面无效')
        self.normal = pose[:3,2] * np.sign(pose[2,2])
        self.origin = pose[:3,3]
        if not np.isfinite(minimum_mm) or minimum_mm <= 0:
            raise ValueError('指尖最小净空必须是正数（mm）')
        self.minimum_mm = minimum_mm

    def gap_mm(self, joints):
        flange = self.arm.chain(joints)[-1]
        axial = np.clip(self.normal @ flange[:3,2], -1., 1.)
        # Bound the lower edge at any opening, including tilt of the open jaws.
        radial_drop = .060 * np.sqrt(1. - axial * axial)
        gap = (flange[:3,3] - self.origin) @ self.normal + PICK_TIP * min(0., axial) - radial_drop
        if not np.isfinite(gap):
            raise ValueError('无法计算指尖净空')
        return float(gap * 1000)

    def require(self, gap, source):
        if gap < self.minimum_mm:
            raise TableClearanceError(f'桌面保护：{source}估算净空 {gap:.1f} mm，最低 {self.minimum_mm:g} mm')

    def check_move(self, measured, target):
        # Check short joint-space moves under both proportional and equal-speed interpolation.
        delta = target - measured
        travel = np.abs(delta)
        lowest = float('inf')
        for f in (.25, .5, .75):
            proportional = measured + f * delta
            independent = measured + np.sign(delta) * np.minimum(f * travel.max(), travel)
            lowest = min(lowest, self.gap_mm(proportional), self.gap_mm(independent))
            self.require(lowest, '下发路径')
        end_gap = self.gap_mm(target)
        self.require(end_gap, '指令目标')
        return min(lowest, end_gap)


class PlanningError(ValueError):
    """All candidate trajectories failed before any command was sent."""


@dataclass(frozen=True)
class Clearance:
    phase: str
    link_floor: float
    tip_floor: float
    vertical_tool: bool
    tool_radius: float = 0.0

    @classmethod
    def for_phase(cls, scene, phase, previous=None):
        table = max(scene['block_table_z_m'], scene['box_table_z_m'])
        obstacle = max(scene['block_top_m'][2], scene['box_rim_m'][2])
        at_block = phase in ('grasp', 'lift')
        floor = (scene['block_table_z_m'] if at_block else table) + .003
        if phase in ('release', 'retreat'):
            # Use the measured vertical reach on both sides of the release point.
            return cls(phase, table + .055, scene['box_rim_m'][2] + .006, True, .060)
        if phase == 'above_block_low':
            return cls(phase, table + .055, obstacle + .008, False, .060)
        if phase == 'above_box':
            floor = obstacle + .015
        if phase == 'home':
            # The gripper is open on the entire return, including after a retreat.
            return cls(phase, table + .055, obstacle + .010, False, .060)
        return cls(phase, table + .055, floor, at_block)

    def check(self, chain, *, tilt_limit=MAX_VERTICAL_TILT_DEG):
        flange = chain[-1]
        if self.vertical_tool and flange[2,2] > -np.cos(np.deg2rad(tilt_limit)):
            tilt = np.rad2deg(np.arccos(np.clip(-flange[2,2], -1, 1)))
            raise ValueError(f'{self.phase}：夹爪偏离竖直 {tilt:.3f}°，上限 {tilt_limit:g}°')
        reach = PICK_TIP if self.vertical_tool else TIP
        tip_z = flange[2,3] + reach * flange[2,2]
        tip_z -= self.tool_radius * np.linalg.norm(flange[2,:2])
        link_z = min(link[2,3] for link in chain[2:])
        for name, height, floor in (('指尖', tip_z, self.tip_floor), ('关节', link_z, self.link_floor)):
            if height < floor:
                raise ValueError(f'{self.phase}：{name}基座系高度 {height*1000:.1f} mm，最低 {floor*1000:.1f} mm')


class Arm:
    def __init__(self):
        joints = ET.parse(URDF).getroot()
        self.fixed, low, high = [], [], []
        for name in AXES:
            joint = joints.find(f"joint[@name='{name}']")
            origin = joint.find('origin')
            transform = np.eye(4)
            transform[:3,3] = np.fromstring(origin.get('xyz'),sep=' ')
            transform[:3,:3] = R.from_euler('xyz',np.fromstring(origin.get('rpy'),sep=' ')).as_matrix()
            self.fixed.append(transform)
            low.append(float(joint.find('limit').get('lower')))
            high.append(float(joint.find('limit').get('upper')))
        self.limits = (np.array(low),np.array(high))

    def chain(self,q):
        tr = np.eye(4)
        out = []
        for fixed, angle in zip(self.fixed,q):
            joint = np.eye(4)
            joint[:3,:3] = R.from_euler('z',angle).as_matrix()
            tr = tr @ fixed @ joint
            out.append(tr)
        return out

    def solve(self, tip, rotation, initial, tool_reach=TIP):
        def error(q):
            flange = self.chain(q)[-1]
            actual = flange[:3,3] + tool_reach*flange[:3,2]
            return np.r_[actual-tip, .15*R.from_matrix(rotation.T@flange[:3,:3]).as_rotvec()]
        solution = least_squares(error,np.clip(initial,*self.limits),bounds=self.limits,
                                 ftol=1e-10,xtol=1e-10,gtol=1e-10)
        residual = error(solution.x)
        if np.linalg.norm(residual[:3])>.002 or np.linalg.norm(residual[3:])>.003:
            raise ValueError(f'目标位姿未达精度，位置误差 {np.linalg.norm(residual[:3])*1000:.1f} mm，'
                             f'朝向误差 {np.rad2deg(np.linalg.norm(residual[3:])/.15):.1f}°')
        return solution.x

    def waypoints(self, start, target, clearance):
        # Screen both proportional progress and independent equal-speed axes.
        # Neither is a firmware guarantee; execution also checks measured FK.
        delta = target - start
        for fraction in np.linspace(0, 1, 41):
            clearance.check(self.chain(start + fraction * delta), tilt_limit=PLANNED_VERTICAL_TILT_DEG)

        def check_independent(a, b):
            travel = np.abs(b - a)
            # Include the exact instants when individual axes reach their targets.
            for step in np.unique(np.r_[np.linspace(0, max(travel), 41), travel]):
                q = a + np.sign(b - a) * np.minimum(travel, step)
                clearance.check(self.chain(q), tilt_limit=PLANNED_VERTICAL_TILT_DEG)

        try:
            check_independent(start, target)
        except ValueError:
            if clearance.phase == 'above_box':
                # Keep the same endpoints when a long independent-axis sweep dips
                # below the rim. Each shorter MOVE J must pass the same checks.
                for count in (2, 4):
                    stops = [start + delta * i / count for i in range(1, count)] + [target]
                    try:
                        for a, b in zip([start, *stops[:-1]], stops):
                            check_independent(a, b)
                    except ValueError:
                        continue
                    return tuple(stops)
            if not clearance.vertical_tool:
                raise
            # Shorter simultaneous moves keep the tool upright near the cube.
            mid = start + .5 * delta
            check_independent(start, mid)
            check_independent(mid, target)
            return (mid, target)
        return (target,)

    def plan(self, scene, start, *, include_home=True):
        # A shorter vertical stroke often fits one MOVE J in each direction.
        failures = []
        approaches = [(.075, 0), (.090, 0)] if include_home else [(.090, 0)]
        # At long reach the wrist may run out of bend above a reachable grasp.
        # Keep the grasp itself vertical, and stay within the 5-degree descent limit.
        approaches.append((.050, 4))
        for stand_off, tilt_deg in approaches:
            route = self._plan_at_height(scene, start, include_home, stand_off, failures, tilt_deg)
            if route:
                return route
        # A distant box can admit a vertical release but not the usual high
        # hover. Try a lower box approach. If the transfer then dips too low,
        # also try lifting higher over the cube before the lateral move.
        if any(stage >= 3 for stage, _, _ in failures):
            for extra_lift in (False, True):
                for stand_off, tilt_deg in approaches:
                    route = self._plan_at_height(
                        scene, start, include_home, stand_off, failures, tilt_deg,
                        box_stand_off=.065, lift_height=.110 if extra_lift else stand_off)
                    if route:
                        return route
            # At long reach a slight radial tilt at hover can leave room for
            # the wrist. Release itself is always solved with the tool vertical.
            for stand_off, tilt_deg in approaches:
                route = self._plan_at_height(scene, start, include_home, stand_off, failures, tilt_deg,
                                             box_stand_off=.065, box_tilt_deg=2.)
                if route:
                    return route
        # Near full extension the wrist can reach a vertical grasp but lack
        # room to bend at the hover directly above it. Approach slightly
        # from the base side and use the same inset on the way back up.
        if any(phase in ('above_block_low', 'grasp', 'lift') for _, phase, _ in failures):
            # A single inset can put the descent at the tilt limit after
            # a sub-millimetre change in the measured table height. Start
            # at 10 mm for tilt margin and screen nearby hover positions.
            for inset in (.010, .012, .008, .006):
                route = self._plan_at_height(scene, start, include_home, .048, failures, 3.,
                                             hover_inset=inset)
                if route:
                    return route
        # Report the furthest stage any branch reached.
        _, phase, reason = max(failures, key=lambda item: item[0])
        descriptions = {'above_block':'蓝块上方悬停', 'above_block_low':'蓝块上方低位悬停', 'grasp':'下探抓取', 'lift':'提起蓝块',
                        'above_box':'盒口上方悬停', 'release':'放置', 'retreat':'从盒口抬起', 'home':'回零'}
        block_r = np.linalg.norm(scene['block_top_m'][:2]) * 100
        box_r = np.linalg.norm(scene['box_rim_m'][:2]) * 100
        raise PlanningError(f'规划未通过。候选路线最远尝试到「{descriptions[phase]}」：{reason}。'
                            f'蓝块、盒口距底座中心的水平距离分别为 {block_r:.1f}、{box_r:.1f} cm。')

    def _plan_at_height(self, scene, start, include_home, stand_off, failures, tilt_deg,
                        *, box_stand_off=.090, lift_height=None, box_tilt_deg=0., hover_inset=0.):
        cube=np.array(scene['block_top_m'])
        pick_xy = np.asarray(scene['grasp_xy_m']) if 'grasp_xy_m' in scene else grasp_xy(cube)
        box=np.array(scene['box_rim_m'])
        ztable=max(scene['block_table_z_m'],scene['box_table_z_m'])
        hover=max(ztable + box_stand_off, box[2] + .025)
        pick_hover = ztable + stand_off
        lift_z = pick_hover if lift_height is None else ztable + lift_height
        hover_phase = 'above_block_low' if tilt_deg else 'above_block'
        radial_angle = np.arctan2(pick_xy[1], pick_xy[0])
        hover_xy = pick_xy - hover_inset * np.array([np.cos(radial_angle), np.sin(radial_angle)])
        points=[(hover_phase,hover_xy,pick_hover),('grasp',pick_xy,scene['block_table_z_m']+GRASP_CLEARANCE),
                ('lift',hover_xy,lift_z),('above_box',box[:2],hover),
                ('release',box[:2],box[2]+GRASP_CLEARANCE+.003),('retreat',box[:2],hover)]
        # Square cube supports 90-degree equivalent grasps. Pick the continuous
        # branch with smallest initial joint travel that reaches every waypoint.
        solutions=[]
        block_yaw = scene.get('block_yaw_rad', scene.get('yaw_rad', 0.0))
        box_yaw = scene.get('box_yaw_rad', block_yaw)
        # All four faces are interchangeable; rotate on the high transfer only.
        quarter_turn = np.pi / 2
        transfer_turn = (box_yaw - block_yaw + quarter_turn/2) % quarter_turn - quarter_turn/2
        down = R.from_euler('x', np.pi).as_matrix()
        tilt_axis = np.array([np.sin(radial_angle), -np.cos(radial_angle), 0.])
        tilt = R.from_rotvec(tilt_axis * np.deg2rad(tilt_deg)).as_matrix()
        box_angle = np.arctan2(box[1], box[0])
        box_axis = np.array([np.sin(box_angle), -np.cos(box_angle), 0.])
        box_tilt = R.from_rotvec(box_axis * np.deg2rad(box_tilt_deg)).as_matrix()
        for yaw in np.radians([0,90,180,-90]) + block_yaw:
            pick_rotation = R.from_euler('z', yaw).as_matrix() @ down
            place_rotation = R.from_euler('z', yaw + transfer_turn).as_matrix() @ down
            trial=[]
            q=start
            try:
                for name,xy,z in points:
                    rotation = place_rotation if name in ('above_box', 'release', 'retreat') else pick_rotation
                    if tilt_deg and name in (hover_phase, 'lift'):
                        rotation = tilt @ pick_rotation
                    if box_tilt_deg and name in ('above_box', 'retreat'):
                        rotation = box_tilt @ place_rotation
                    target=self.solve(np.r_[xy,z], rotation, q, PICK_TIP if name in ('grasp', 'release') else TIP)
                    if tilt_deg and name in (hover_phase, 'lift'):
                        flange = self.chain(target)[-1]
                        if flange[2,2] > -np.cos(np.deg2rad(5)):
                            raise ValueError('悬停姿态偏离竖直超过 5°')
                    if trial and np.max(abs(q-target))>1.6:
                        raise ValueError('IK branch jump')
                    self.waypoints(q, target, Clearance.for_phase(scene, name))
                    trial.append((name,target))
                    q=target
                if include_home:
                    name = 'home'
                    home = np.zeros(len(AXES))
                    self.waypoints(q, home, Clearance.for_phase(scene, 'home'))
                    trial.append(('home', home))
            except ValueError as exc:
                failures.append((len(trial), name, str(exc)))
                continue
            if include_home:
                # Release vertically over the opening. Leave directly only if clear.
                origin = dict(trial)['release']
                try:
                    self.waypoints(origin, home, Clearance.for_phase(scene, 'home', 'release'))
                except ValueError:
                    pass
                else:
                    trial = [(name, q) for name, q in trial if name != 'retreat']
            distance = sum(np.linalg.norm(b-a) for a,b in zip(
                [start] + [q for _,q in trial[:-1]], [q for _,q in trial]))
            solutions.append((len(trial), distance, trial))
        if solutions:
            return min(solutions, key=lambda item: item[:2])[2]
