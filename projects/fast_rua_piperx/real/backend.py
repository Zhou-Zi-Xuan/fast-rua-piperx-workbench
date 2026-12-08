"""Native Fast-RUA robot calls backed by PiperX and calibrated RGB-D."""
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from cameras import Cameras
from rig import CALIBRATION, GRIPPER_STROKE_M, MAX_TCP_SPEED_M_S
from control import Controller,HardwareNotReady,MotionRejected,UnreachablePose,TableClearanceError,PICK_TIP
from block_grasp import measure_block
from vision import check_wrist_approach, WristAlignmentError
from rua_harness.benches import results as R
from rua_harness.benches.pose import angles_of,rotation_of
from rua_harness.robot.results import Spot
from rua_harness.kernel.host import CallFailed,Stop


class Backend:
    allowed={'state','task','look','image','depth','camera','to_world','to_pixel',
             'goto','plan_transfer','recheck_grasp','gripper','home','wait'}
    def __init__(self,output,task,mode,log,max_actions=30):
        self.output=Path(output); self.instruction=task; self.mode=mode; self.log=log
        self.control=Controller(log,allow_motion=mode=='execute')
        self.cameras=Cameras(output)
        self.max_actions=max_actions
        self.pictures=[]; self.sequence=0; self.snap=None; self.preview_passed=False
        cal=json.loads((CALIBRATION/'base_from_global.json').read_text())
        self.T=np.array(cal['T_base_from_global_color'])
        self.table=float(cal['T_base_from_board'][2][3])
        self.last_angles=None
        self.last_ik_failure=None
        self.measured_surfaces={}
        self.pending_block=None
        self.rejected_block_closes=0

    def open(self):
        self.control.connect()
        if self.mode == 'execute':
            self.control.ready_for_motion()
        self.cameras.open()
        self.observe()
        self.initial=self.state()
        self.last_angles=self.initial.angles
        self.log({'kind':'calibration','source':CALIBRATION.name,'T_base_from_global_color':self.T.tolist(),
                  'table_reference_z_m':self.table,'effective_tcp_offset_m':PICK_TIP,
                  'tcp_source':'existing measured PICK_TIP in blue_block_pick/motion.py',
                  'sam3_available':False,'policy':'Fast-RUA-27B-Real native python tool calls'})

    def observe(self):
        self.snap=self.cameras.capture(self.control.read)
        self.sequence+=1
        folder=self.output/f'observation-{self.sequence:03d}'
        self.cameras.save(folder,self.snap)
        return self.snap

    def dispatch(self,name,args,kwargs):
        if name not in self.allowed:
            raise CallFailed('RobotError','Unknown robot method')
        if self.control.latch:
            raise Stop('Physical operation failed; session halted: '+self.control.latch)
        if self.control.motion_count>=self.max_actions:
            raise Stop('Operator action limit reached')
        self.log({'kind':'robot_call','name':name,'args':repr(args),'kwargs':repr(kwargs)})
        try:
            result=getattr(self,name)(*args,**kwargs)
            self.log({'kind':'robot_result','name':name,'result':repr(result)})
            return result
        except HardwareNotReady as exc:
            raise Stop('PiperX hardware not ready: '+str(exc)) from exc
        except (ValueError,MotionRejected) as exc:
            raise CallFailed('NotExecuted' if isinstance(exc,MotionRejected) else 'ValueError',str(exc)) from exc
        except RuntimeError as exc:
            if self.control.latch:
                raise Stop('Physical operation stopped: '+str(exc)) from exc
            raise CallFailed('RobotError',str(exc)) from exc

    def state(self):
        reading,_=self.control.read()
        p,r=self.control.pose(reading)
        home_p,home_r=self.control.pose(self.control.home_joints)
        return R.Status(self.control.motion_count,self.max_actions,tuple(p),tuple(angles_of(r)),
                        float(reading[6]/GRIPPER_STROKE_M),float(reading[6]),self.control.goal_opening,self.control.holding,
                        float(np.linalg.norm(p-home_p)*1000),
                        float(np.degrees((Rotation.from_matrix(r).inv()*Rotation.from_matrix(home_r)).magnitude())))

    def task(self):
        s=self.initial
        return R.TaskInfo(self.instruction,self.control.motion_count,self.max_actions,s.at,s.angles)

    @staticmethod
    def cam_name(cam):
        if cam in ('global','over_shoulder','agentview'):
            return 'over_shoulder'
        if cam=='wrist':
            return cam
        raise ValueError('Cameras are over_shoulder and wrist')

    def image(self,cam):
        return cv2.cvtColor(self.observe()['frames'][self.cam_name(cam)],cv2.COLOR_BGR2RGB)

    def depth(self,cam):
        if self.cam_name(cam)!='over_shoulder':
            raise ValueError('Only calibrated over_shoulder depth is available')
        return self.snap['depth'].copy()

    def camera(self,cam):
        if self.cam_name(cam)!='over_shoulder':
            return {'name':'wrist','rgb_shape':[480,640,3],'depth_available':False}
        return dict(self.cameras.intrinsics,T_base_camera=self.T.tolist(),name='over_shoulder',depth_available=True)

    def to_world(self,cam,xy,*,z=None,pair=None):
        return self._spot_on_frame(cam,xy,z=z,pair=pair)

    def _spot_on_frame(self,cam,xy,*,z=None,pair=None,confirmed_block=False):
        cam=self.cam_name(cam)
        if cam!='over_shoulder' or pair is not None:
            raise ValueError('Use calibrated over_shoulder aligned depth; wrist triangulation is unavailable')
        pixel=np.asarray(xy,float)
        if pixel.shape!=(2,) or not np.isfinite(pixel).all() or not (2<=pixel[0]<638 and 2<=pixel[1]<478):
            raise ValueError('Pixel must be inside the 640x480 RGB frame')
        k=self.cameras.intrinsics
        ray=np.array([(pixel[0]-k['cx'])/k['fx'],(pixel[1]-k['cy'])/k['fy'],1.])
        if z is not None:
            height=float(z)
            if not math.isfinite(height) or not .0<=height<=.5:
                raise ValueError('Invalid base-frame plane height')
            direction=self.T[:3,:3]@ray
            distance=(height-self.T[2,3])/direction[2]
            if distance<=0:
                raise ValueError('Plane lies behind camera')
            position=self.T[:3,3]+distance*direction
            source=f'explicit plane z={height:.4f} m'
        else:
            u,v=np.rint(pixel).astype(int)
            patch=self.snap['depth'][v-2:v+3,u-2:u+3]
            valid=patch[(patch>.15)&(patch<1.5)]
            if len(valid)<16 or np.percentile(valid,75)-np.percentile(valid,25)>.015:
                return Spot(None,cam,tuple(pixel),'aligned depth',warning='Insufficient/discontinuous depth; pick an interior pixel')
            distance=float(np.median(valid))
            position=self.T[:3,:3]@(ray*distance)+self.T[:3,3]
            source='aligned RGB-D median 5x5, current shown frame'
        if not np.isfinite(position).all():
            raise ValueError('Nonfinite projected point')
        point=Spot(tuple(position),cam,tuple(pixel),source,
                   warning='Surface point only; choose grasp/release offsets above the table.',
                   mm_per_px=1000*distance/k['fx'])
        self.log({'kind':'depth_point','pixel':pixel.tolist(),'xyz_m':position.tolist(),'source':source,
                  'observation':self.sequence})
        if z is None:
            block = issue = None
            frame = self.snap.get('frames', {}).get('over_shoulder')
            if frame is not None:
                try:
                    block = measure_block(frame, self.snap['depth'], pixel, k, self.T, self.table)
                except ValueError as exc:
                    issue = str(exc)
            if block is not None and not confirmed_block and self.pending_block is not None:
                prior = self.pending_block
                _, _, pending_issue = self.measured_surfaces[(prior.px, prior.xyz)]
                if pending_issue and np.linalg.norm(np.subtract(prior.xyz[:2], point.xyz[:2])) <= .035:
                    block, issue = None, '同一蓝块之前测高失败，需用两张新帧确认当前结果。'
            self.measured_surfaces[(point.px, point.xyz)] = (self.sequence, block, issue)
            if block is not None or issue:
                if self.pending_block is not None and np.linalg.norm(
                        np.subtract(self.pending_block.xyz[:2],point.xyz[:2])) > .035:
                    self.rejected_block_closes = 0
                self.pending_block = point
            if issue:
                point.others.append(issue + ' Keep the arm clear. Use blue = robot.recheck_grasp(blue).')
            if block is not None:
                point.grasp = block.goto_args()
                point.others.append(f'Centered blue cube grasp: spot.grasp = {point.grasp}. '
                                    'Align above this XY with these angles, then descend with open jaws.')
                self.log(dict(kind='block_grasp_target', observation=self.sequence,
                              source_pixel=pixel.tolist(), pixel=self.to_pixel(block.xyz,'over_shoulder'),
                              target_xyz=block.xyz, yaw_deg=block.yaw,
                              top_z_m=block.top_z, local_table_z_m=block.table_z))
        return point

    def to_pixel(self,xyz,cam):
        if self.cam_name(cam)!='over_shoulder':
            raise ValueError('Use global calibrated projection')
        p=self.T[:3,:3].T@(np.asarray(xyz,float)-self.T[:3,3])
        if p[2]<=0:
            return None
        k=self.cameras.intrinsics
        uv=(k['fx']*p[0]/p[2]+k['cx'],k['fy']*p[1]/p[2]+k['cy'])
        return uv if 0<=uv[0]<640 and 0<=uv[1]<480 else None

    def recheck_grasp(self, spot):
        """Measure the same visible block in two distinct exposures before motion."""
        anchor = self.pending_block
        if not isinstance(spot, Spot) or anchor is None or (spot.px, spot.xyz) != (anchor.px, anchor.xyz):
            raise ValueError('Pass the current measured blue block Spot.')
        observations = []
        first = None
        issue = '需要两帧一致的蓝块抓取位姿。'
        frame_number = self.snap['meta']['frame']
        for _ in range(2):
            # The fixed RGB-D stream runs at 15 Hz. Repeated reads of the
            # same exposure cannot corroborate a depth estimate.
            time.sleep(.08)
            self.observe()
            number = self.snap['meta']['frame']
            if number <= frame_number:
                issue = '固定相机未提供新的深度帧。'
                break
            frame_number = number
            observations.append(self.sequence)
            try:
                block = measure_block(self.snap['frames']['over_shoulder'], self.snap['depth'],
                                      anchor.px, self.cameras.intrinsics, self.T, self.table)
                if block is None:
                    raise ValueError('固定相机未在选点处测得蓝块，可能被遮挡。')
            except ValueError as exc:
                issue = str(exc)
                first = None
                continue
            if first is not None:
                yaw_difference = abs((block.yaw-first.yaw+45) % 90-45)
                if (np.linalg.norm(np.subtract(block.xyz,first.xyz)) <= .003
                        and abs(block.top_z-first.top_z) <= .003 and yaw_difference <= 5):
                    fresh = self._spot_on_frame('over_shoulder', anchor.px, confirmed_block=True)
                    if fresh.grasp and np.linalg.norm(np.subtract(fresh.xyz[:2],anchor.xyz[:2])) <= .006:
                        self.pictures.append((self.sequence,'over_shoulder',self.snap['frames']['over_shoulder']))
                        self.log(dict(kind='block_depth_recovered', observations=observations,
                                      target_xyz=block.xyz))
                        return fresh
                    issue = '复测时选点移位或深度不连续。'
                    break
            first = block
            issue = '需要两帧一致的蓝块抓取位姿。'
        reason = f'蓝块深度复测未通过，停止抓取。{issue}'
        self.log(dict(kind='block_depth_stop', observations=observations, reason=reason))
        raise Stop(reason)

    def _recheck_block_before_approach(self, target, current, *, closing=False):
        spot = self.pending_block
        if spot is None or np.linalg.norm(target[:2]-np.asarray(spot.xyz[:2])) > .035:
            return
        _, _, issue = self.measured_surfaces[(spot.px, spot.xyz)]
        if not issue:
            return
        if (not closing and np.linalg.norm(target[:2]-np.asarray(current[:2])) < .003
                and target[2] > current[2]+.003):
            return  # Allow a vertical retreat from above the cube.
        fresh = self.recheck_grasp(spot)
        raise MotionRejected(f'两帧复测已获得抓取位姿。Read blue = robot.to_world("over_shoulder", {fresh.px}); '
                             'use blue.grasp to plan a centered hover and descent.')

    def look(self,cams='all',*,grid=False,marks=None,masks=None,crop=None,zoom=None,tile=False,note=None):
        if masks or tile:
            raise ValueError('PiperX look returns separate RGB views; masks and tiling are unavailable')
        self.observe()
        names=['over_shoulder','wrist'] if cams=='all' else ([cams] if isinstance(cams,str) else list(cams))
        for name in names:
            name=self.cam_name(name)
            image=self.snap['frames'][name].copy()
            if grid:
                for x in range(0,640,40):
                    cv2.line(image,(x,0),(x,479),(150,150,150),1)
                    cv2.putText(image,str(x),(x+2,15),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),2)
                    cv2.putText(image,str(x),(x+2,15),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
                for y in range(40,480,40):
                    cv2.line(image,(0,y),(639,y),(150,150,150),1)
                    cv2.putText(image,str(y),(2,y-2),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1)
            for mark in marks or []:
                if mark[0]=='world':
                    uv=self.to_pixel(mark[1],name); label=str(mark[2]) if len(mark)>2 else ''
                else:
                    uv=mark[:2]; label=str(mark[2]) if len(mark)>2 else ''
                if uv is not None:
                    pt=tuple(np.rint(uv).astype(int))
                    cv2.drawMarker(image,pt,(0,0,255),cv2.MARKER_CROSS,14,2)
                    cv2.putText(image,label,(pt[0]+8,pt[1]),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            if crop is not None:
                x0,y0,x1,y1=map(int,crop)
                if not 0<=x0<x1<=640 or not 0<=y0<y1<=480:
                    raise ValueError('Invalid crop')
                image=image[y0:y1,x0:x1]
            if zoom is not None:
                factor=float(zoom)
                if not 0<factor<=4:
                    raise ValueError('Zoom must be in (0,4]')
                image=cv2.resize(image,None,fx=factor,fy=factor,interpolation=cv2.INTER_NEAREST)
            label = name
            if crop is not None:
                label += f' crop=({x0},{y0},{x1},{y1})'
            if zoom is not None:
                label += f' zoom={factor:g}'
            if note:
                label += f' {note}'
            self.pictures.append((self.sequence,label,image))
        return {'pictures_attached':len(names),'observation':self.sequence,'grid_pixel_origin':'top-left'}

    def _scene_check(self):
        previous=self.snap['frames']['over_shoulder']
        current=self.observe()['frames']['over_shoulder']
        a=cv2.resize(previous,(80,60),interpolation=cv2.INTER_AREA)
        b=cv2.resize(current,(80,60),interpolation=cv2.INTER_AREA)
        fraction=float(np.mean(cv2.absdiff(a,b).max(axis=2)>28))
        if fraction>.055:
            raise MotionRejected(f'Scene changed while planning ({fraction:.1%}); look again before motion')

    def _record_plan(self, plan, angles, dry_run):
        target = plan['target']
        self.log({'kind':'trajectory_preflight','target_xyz':target.tolist(),'angles':list(angles),
                  'pixel':self.to_pixel(target,'over_shoulder'),'observation':self.sequence,
                  'start_joints_rad':plan['start'].tolist(),
                  'trajectory':[{'q':q.tolist(),'duration_s':t} for q,t in plan['trajectory']],
                  'duration_s':plan['duration_s'],'dry_run':bool(dry_run),'mode':self.mode})

    def _tilted_carry_plan(self, ik_error, target, rotation):
        if rotation[2, 0] > -math.cos(math.radians(10)):
            raise MotionRejected(f'{ik_error}. Choose a different waypoint or orientation.') from ik_error
        # Tilt toward the target's azimuth. Derive the jaw heading from the
        # rotation matrix so equivalent pitch-90 yaw/roll pairs give the same tilt.
        heading = math.degrees(math.atan2(target[1], target[0]))
        jaw_heading = math.degrees(math.atan2(-rotation[0, 1], rotation[1, 1]))
        last_error = ik_error
        for tilt in (5, 10):
            angles = (90 - tilt, round(heading, 2), round(heading - jaw_heading, 2))
            try:
                plan = self.control.plan_from(ik_error.start, target, rotation_of(*angles), MAX_TCP_SPEED_M_S)
                return plan, angles
            except (MotionRejected, TableClearanceError) as exc:
                last_error = exc
        raise MotionRejected(f'No tested carry orientation passed the full path. {last_error}. '
                             'Reinspect the route and choose a different waypoint.') from last_error

    def plan_transfer(self, xyz):
        """Find a carry pose at the specified XYZ. Every candidate is a full dry run."""
        target = np.asarray(xyz, float)
        reading, _ = self.control.read()
        start = reading[:6].copy()
        at, measured_rotation = self.control.pose(start)
        measured_angles = angles_of(measured_rotation)
        angles = self.last_angles or measured_angles
        rotation = rotation_of(*angles)
        try:
            plan = self.control.plan_from(start, target, rotation, MAX_TCP_SPEED_M_S)
        except UnreachablePose as exc:
            plan, angles = self._tilted_carry_plan(exc, target, rotation)
        self._record_plan(plan, angles, True)
        self.preview_passed = True
        return R.Move(True, False, tuple(target), tuple(angles), tuple(at), measured_angles, dry_run=True,
                      notes=[f'Preflight only. Checked pitch={angles[0]:g}, yaw={angles[1]:g}, roll={angles[2]:g}. '
                             'Use these target_angles in a separate goto after inspecting carry clearance.'])

    def goto(self,xyz=None,*,by=None,pitch=None,yaw=None,roll=None,grip=None,speed=None,dry_run=False):
        current=self.state()
        target=np.array(current.at if xyz is None else tuple(xyz),float)
        if by is not None:
            offset=np.asarray(by,float)
            if offset.shape!=(3,):
                raise ValueError('by needs 3 coordinates')
            target=target+offset
        base_angles=self.last_angles or current.angles
        angles=[base_angles[i] if value is None else float(value) for i,value in enumerate((pitch,yaw,roll))]
        if not np.isfinite(angles).all():
            raise ValueError('Angles must be finite degrees')
        if grip is not None:
            raise MotionRejected('PiperX requires a separate gripper call; simultaneous grip with goto is not supported')
        if target.shape == (3,):
            self._recheck_block_before_approach(target, current.at)
        rotation = rotation_of(*angles)
        try:
            plan = self.control.plan(target, rotation, MAX_TCP_SPEED_M_S if speed is None else speed)
        except UnreachablePose as exc:
            reason = f'{exc}. Change the route or orientation. Speed and dry_run do not change IK.'
            previous = self.last_ik_failure
            if not dry_run:
                self.last_ik_failure = (exc.start, target.copy(), rotation.copy())
            if previous is not None and not dry_run:
                same_start = np.allclose(exc.start, previous[0], atol=math.radians(.05), rtol=0)
                same_pose = np.allclose(target, previous[1], atol=1e-6, rtol=0) and np.allclose(
                    rotation, previous[2], atol=1e-6, rtol=0)
                if same_start and same_pose:
                    raise Stop('重复规划同一起点和不可达位姿：' + reason) from exc
            if self.control.holding:
                goal = tuple(target.tolist())
                reason += f' For a carry, use plan = robot.plan_transfer({goal}) and read plan.target_angles.'
                if not dry_run and np.linalg.norm(target[:2] - current.at[:2]) > .005:
                    try:
                        _, (p, y, r) = self._tilted_carry_plan(exc, target, rotation)
                    except MotionRejected as alternate_error:
                        reason += f' {alternate_error}'
                    else:
                        reason += (f' A full preflight passed at the same XYZ with pitch={p:g}, yaw={y:g}, '
                                   f'roll={r:g}. Check carry clearance before requesting that pose.')
            raise MotionRejected(reason) from exc
        self._record_plan(plan, angles, dry_run)
        if dry_run:
            self.preview_passed=True
            return R.Move(True,False,tuple(target),tuple(angles),current.at,current.angles,dry_run=True,
                          why='Cartesian IK, table clearance and complete path passed')
        if self.mode!='execute':
            raise MotionRejected('Preview mode: path validated; no commands sent. Use execute for physical motion.')
        self._scene_check()
        error,angular=self.control.execute(plan)
        self.last_ik_failure = None
        self.last_angles=tuple(angles)
        self.observe()
        after=self.state()
        return R.Move(True,True,tuple(target),tuple(angles),after.at,after.angles,
                      err_mm=error*1000,err_deg=math.degrees(angular),steps=1)

    def check_grasp_surface(self, surface):
        if not isinstance(surface, Spot) or surface.cam != 'over_shoulder' or surface.xyz is None:
            raise ValueError("grasp_surface requires a measured over_shoulder Spot from to_world")
        record = self.measured_surfaces.get((tuple(surface.px), tuple(surface.xyz)))
        if record is None or surface.source != 'aligned RGB-D median 5x5, current shown frame':
            raise ValueError('Use the measured target surface from this session, with no assumed plane height')
        observation, block, issue = record
        if issue:
            raise MotionRejected(issue)
        reading, _ = self.control.read()
        tip, rotation = self.control.pose(reading)
        if rotation[2, 0] > -math.cos(math.radians(5)):
            raise MotionRejected('Top-down grasp check requires the tool to point down within 5 degrees')
        if reading[6] <= .003:
            raise MotionRejected('Jaws are already closed. Inspect the scene and reopen before a new grasp.')
        if block is not None:
            xy_error = float(np.linalg.norm(tip[:2] - block.xyz[:2]))
            yaw = math.degrees(math.atan2(-rotation[0,1], rotation[1,1]))
            face_error = abs((yaw - block.yaw + 45) % 90 - 45)
            overlap = block.top_z - tip[2]
            if (xy_error > .004 or abs(tip[2]-block.xyz[2]) > .002 or overlap < .004
                    or face_error > 10):
                reason = (f'蓝块夹持位置未对准。中心偏差 {xy_error*1000:.1f} mm，'
                          f'指尖低于顶面 {overlap*1000:.1f} mm，与侧面方向偏差 {face_error:.1f}°. '
                          f'Target {block.goto_args()}. Align at hover before descending with open jaws.')
                self.log(dict(kind='block_grasp_rejected', observation=observation, reason=reason))
                raise MotionRejected(reason)
            try:
                check_wrist_approach(self.snap['frames']['wrist'], (tip[2]-block.table_z)*1000,
                                     reading[6]*1000, centered=True)
            except WristAlignmentError as exc:
                raise MotionRejected(str(exc)) from exc
            return
        offset_mm = (tip[2] - surface.xyz[2]) * 1000
        if offset_mm >= 0:
            reason = (f'指尖高于或齐平物体顶面，尚未闭合。TCP z={tip[2]*1000:.1f} mm, '
                      f'surface z={surface.xyz[2]*1000:.1f} mm (observation {observation}). '
                      f'Nominal table z={self.table*1000:.1f} mm. Plan fingertip overlap below the top '
                      'with open jaws; dry-run the full path with the existing 10 mm table clearance.')
            self.log(dict(kind='grasp_height_rejected', tip_z_m=float(tip[2]), surface_z_m=surface.xyz[2],
                          observation=observation, reason=reason))
            raise MotionRejected(reason)

    def gripper(self, opening, *, grasp_surface=None):
        value = {'open': 1., 'close': 0.}.get(opening, opening) if isinstance(opening, str) else opening
        if self.mode != 'execute':
            raise MotionRejected('Preview mode: gripper command disabled')
        value = float(value)
        if grasp_surface is not None and value != 0:
            raise ValueError('grasp_surface applies to a full closing command')
        self._scene_check()
        if self.pending_block is not None and value < 1.:
            reading, _ = self.control.read()
            if value*GRIPPER_STROKE_M < reading[6]:
                tip, _ = self.control.pose(reading)
                self._recheck_block_before_approach(tip, tip, closing=True)
                selected = self.pending_block.xyz
                if (value == 0 and grasp_surface is None and np.linalg.norm(tip[:2]-selected[:2]) < .025
                        and abs(tip[2]-selected[2]) < .030):
                    grasp_surface = self.pending_block
        if grasp_surface is not None:
            try:
                self.check_grasp_surface(grasp_surface)
            except ValueError as exc:
                if self.pending_block is not None:
                    self.rejected_block_closes += 1
                    if self.rejected_block_closes >= 3:
                        raise Stop(f'蓝块抓取连续三次未通过闭爪检查，停止重复尝试。{exc}') from exc
                raise
        width, holding = self.control.gripper(value)
        if holding and self.pending_block is not None:
            self.pending_block = None
            self.rejected_block_closes = 0
            self.measured_surfaces = {k:v for k,v in self.measured_surfaces.items() if v[1] is None and not v[2]}
        self.observe()
        result = R.Grip(width / GRIPPER_STROKE_M, width, holding, value, steps=1)
        if value == 0 and not holding:
            reason = f'闭合后未检测到夹持，实测开度 {width*1000:.1f} mm'
            self.log(dict(kind='close_without_contact', width_m=width, observation=self.sequence,
                          expected_grasp=grasp_surface is not None, reason=reason))
            if grasp_surface is not None:
                raise Stop(reason + '。抓取中止，请检查夹持位置和双视角记录。')
            result.notes.append('No grasp contact. For pickup, inspect the images and reopen before retrying.')
            for name, frame in self.snap['frames'].items():
                self.pictures.append((self.sequence, name, frame))
        return result

    def home(self):
        return self.goto(self.initial.at,pitch=self.initial.angles[0],yaw=self.initial.angles[1],roll=self.initial.angles[2])

    def wait(self,n):
        n=int(n)
        if not 0<=n<=150:
            raise ValueError('Wait must be between 0 and 150 steps')
        time.sleep(n/15)
        return R.Waited(n,1/15)

    def close(self):
        try:
            self.cameras.close()
        finally:
            self.control.close()
