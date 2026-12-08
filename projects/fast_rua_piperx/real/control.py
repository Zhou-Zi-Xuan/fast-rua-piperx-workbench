"""PiperX Cartesian plans with local feedback guards; no model code executes here."""
from collections import deque
import math
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rig import ROOT, GRIPPER_STROKE_M, MAX_TCP_SPEED_M_S

sys.path[:0]=[str(ROOT/'projects/blue_block_pick'),str(ROOT/'common/tools')]
from motion import Arm, AXES, PICK_TIP, TIP, TableGuard, TableClearanceError
from piperx_transport import RosTransport
from piperx_controller import readiness_error
from pick import wait_for_service

# Native RUA tool: x=approach, y=finger line. PiperX flange: z=approach, y=finger line.
FLANGE_FROM_TOOL=np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]])


class MotionRejected(ValueError):
    pass


class UnreachablePose(MotionRejected):
    def __init__(self, reason, start):
        super().__init__(reason)
        self.start = start.copy()


class HardwareNotReady(MotionRejected):
    """An operator must restore hardware readiness before requesting physical actions."""


class Guard:
    phase='Fast-RUA Cartesian'
    vertical_tool=False
    def __init__(self,table_z):
        self.table_z=table_z
    def check(self,chain,**unused):
        flange=chain[-1]
        position=flange[:3,3]+PICK_TIP*flange[:3,2]
        # Bound the lower corner for any finger opening and arbitrary tool tilt.
        near_vertical=flange[2,2]<=-math.cos(math.radians(5))
        bound_reach=PICK_TIP if near_vertical else TIP
        lower=flange[2,3]+bound_reach*min(0.,flange[2,2])-.060*np.linalg.norm(flange[2,:2])
        if lower<self.table_z+.010:
            raise MotionRejected(f'Gripper table clearance {1000*(lower-self.table_z):.1f} mm below 10 mm')
        if min(item[2,3] for item in chain[2:])<self.table_z+.050:
            raise MotionRejected('An arm link would enter the tabletop margin')
        if not (.10<=position[0]<=.65 and abs(position[1])<=.42 and position[2]<=.50):
            raise MotionRejected('Target/path outside reviewed PiperX tabletop workspace')


class Controller:
    def __init__(self,log,allow_motion=False):
        self.arm=Arm()
        self.log=log
        self.allow_motion=allow_motion
        self.transport=None
        self.latch=None
        self.motion_count=0
        self.holding=False
        self.goal_opening=0.
        self.table_z=.021
        self.guard=Guard(self.table_z)
        self.table_guard=TableGuard(10.)
        self.home_joints=None

    def connect(self):
        self.transport=RosTransport()
        deadline=time.monotonic()+8
        while time.monotonic()<deadline:
            s=self.transport.snapshot()
            issue=readiness_error(s,time.monotonic(),gripper=True,require_enabled=False,allow_disabled_gripper=True)
            if not issue:
                measured=self.read()[0]
                self.home_joints=measured[:6].copy()
                self.goal_opening=float(np.clip(measured[6]/GRIPPER_STROKE_M,0.,1.))
                self.log({'kind':'controller_ready','config':s['config'],
                          'motors':s['motors'],'arm':s['arm'],'gripper_enabled':s['gripper_enabled']})
                return
            time.sleep(.05)
        raise RuntimeError('PiperX controller is not ready: '+str(issue))

    def read(self):
        s=self.transport.snapshot()
        stamp=s['positions_time']
        if not 0<=time.monotonic()-stamp<=.16:
            raise RuntimeError('Joint feedback is stale')
        q=np.array([math.radians(s['positions'][a]) for a in AXES]+[s['positions']['gripper']/1000])
        if not np.isfinite(q).all():
            raise RuntimeError('Invalid joint feedback')
        return q,stamp

    def ready_for_motion(self):
        if not self.allow_motion:
            raise MotionRejected('Preview mode: physical commands are disabled')
        if self.latch:
            raise MotionRejected('Session stopped after an earlier motion error: '+self.latch)
        s=self.transport.snapshot()
        issue=readiness_error(s,time.monotonic(),gripper=True)
        if issue:
            if s.get('gripper_enabled') is False or any(enabled is False for enabled in s.get('motors', {}).values()):
                raise HardwareNotReady(issue)
            raise MotionRejected(issue)
        identities=self.transport._node.get_node_names_and_namespaces()
        if sum(n=='piperx_operator_panel' and ns=='/' for n,ns in identities)!=1:
            raise MotionRejected('Another operator panel/control connection is present')
        if float(s['config']['speed_percent'])>10:
            raise MotionRejected('Driver speed_percent must be at most 10 for this trial')
        if int(s['arm']['motion_status'])!=0:
            raise MotionRejected('Robot is already moving')
        return s

    def pose(self,q):
        F=self.arm.chain(q[:6])[-1]
        return F[:3,3]+PICK_TIP*F[:3,2], F[:3,:3]@FLANGE_FROM_TOOL

    def plan(self,xyz,tool_rotation,speed):
        q,_=self.read()
        return self.plan_from(q[:6].copy(), xyz, tool_rotation, speed)

    def plan_from(self,start,xyz,tool_rotation,speed):
        """Check the entire Cartesian path from the supplied joint measurement."""
        initial_pos,initial_rot=self.pose(start)
        xyz=np.asarray(xyz,float)
        rotation=np.asarray(tool_rotation,float)
        if xyz.shape!=(3,) or rotation.shape!=(3,3) or not np.isfinite(xyz).all() or not np.isfinite(rotation).all():
            raise MotionRejected('Finite xyz/rotation required')
        if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or np.linalg.det(rotation)<.999:
            raise MotionRejected('Invalid target rotation')
        distance=np.linalg.norm(xyz-initial_pos)
        angle=(Rotation.from_matrix(initial_rot).inv()*Rotation.from_matrix(rotation)).magnitude()
        if distance>.50:
            raise MotionRejected('Single move exceeds 0.50 m')
        speed=float(speed)
        if not math.isfinite(speed) or speed<=0:
            raise MotionRejected('Positive speed required')
        speed=min(speed,MAX_TCP_SPEED_M_S)
        n=max(1,math.ceil(distance/.005),math.ceil(angle/math.radians(3)))
        rotations=Slerp([0,1],Rotation.from_matrix([initial_rot,rotation]))
        trajectory=[]; previous=start
        self.guard.check(self.arm.chain(start))
        self.table_guard.require(self.table_guard.gap_mm(start),'initial measured pose')
        for i in range(1,n+1):
            fraction=i/n
            pos=initial_pos+fraction*(xyz-initial_pos)
            native_rotation=rotations(fraction).as_matrix()
            try:
                target=self.arm.solve(pos,native_rotation@FLANGE_FROM_TOOL.T,previous,tool_reach=PICK_TIP)
            except ValueError as exc:
                raise UnreachablePose(str(exc), start) from exc
            if np.max(np.abs(target-previous))>.25:
                raise MotionRejected('IK branch jump exceeds 0.25 rad per interpolation step')
            self.arm.waypoints(previous,target,self.guard)
            self.table_guard.check_move(previous,target)
            duration=max(distance/n/speed,angle/n/math.radians(10),
                         np.max(np.abs(target-previous))/math.radians(6),.10)
            trajectory.append((target,duration))
            previous=target
        return {'start':start,'target':xyz,'rotation':rotation,'trajectory':trajectory,
                'duration_s':sum(t for _,t in trajectory),'speed_cap_m_s':speed,
                'minimum_table_clearance_mm':10.,'tcp_offset_m':PICK_TIP}

    def _service(self,method,*args):
        token=('fast_rua',method.__name__,time.monotonic_ns())
        method(*args,token)
        wait_for_service(self.transport,token)

    def _failure_stop(self,exc):
        self.latch=str(exc)
        self.log({'kind':'motion_error','error':str(exc)})
        try:
            self._service(self.transport.stop)
        finally:
            self._service(self.transport.set_gate,False)

    def execute(self,plan):
        self.ready_for_motion()
        reading,_=self.read()
        if np.max(np.abs(reading[:6]-plan['start']))>math.radians(.3):
            raise MotionRejected('Robot changed since preflight')
        self.log({'kind':'motion_start','target':plan['target'].tolist(),'duration_s':plan['duration_s']})
        try:
            self._service(self.transport.set_gate,True)
            previous=reading[:6]
            for target,duration in plan['trajectory']:
                elapsed=0.; last=time.monotonic(); deadline=last+duration+3
                while elapsed<duration:
                    time.sleep(.025)
                    now=time.monotonic()
                    if now>deadline:
                        raise RuntimeError('Motion timing watchdog expired')
                    elapsed=min(duration,elapsed+min(now-last,.05)); last=now
                    command=previous+(target-previous)*(elapsed/duration)
                    s=self.transport.snapshot()
                    issue=readiness_error(s,now,gripper=True)
                    if issue:
                        raise RuntimeError(issue)
                    observed,_=self.read()
                    self.guard.check(self.arm.chain(observed[:6]))
                    self.table_guard.require(self.table_guard.gap_mm(observed[:6]),'measured path')
                    if self.holding and observed[6]<.005:
                        raise RuntimeError('Gripper closed unexpectedly while carrying')
                    if np.max(np.abs(command-observed[:6]))>math.radians(2):
                        raise RuntimeError('Joint tracking error exceeds 2 degrees')
                    self.transport.publish(dict(zip(AXES,np.degrees(command))))
                previous=target
            stable=None; deadline=time.monotonic()+4.
            while time.monotonic()<deadline:
                issue=readiness_error(self.transport.snapshot(),time.monotonic(),gripper=True)
                if issue:
                    raise RuntimeError(issue)
                observed,_=self.read()
                pos,rot=self.pose(observed)
                error=np.linalg.norm(pos-plan['target'])
                angular=(Rotation.from_matrix(rot).inv()*Rotation.from_matrix(plan['rotation'])).magnitude()
                self.guard.check(self.arm.chain(observed[:6]))
                self.table_guard.require(self.table_guard.gap_mm(observed[:6]),'settling pose')
                if self.holding and observed[6]<.005:
                    raise RuntimeError('Gripper closed unexpectedly while carrying')
                if error<=.0025 and angular<=math.radians(1.5):
                    stable=stable or time.monotonic()
                    if time.monotonic()-stable>=.3:
                        self.motion_count+=1
                        self.log({'kind':'motion_complete','position_error_m':error,'angle_error_rad':angular})
                        return error,angular
                else:
                    stable=None
                time.sleep(.025)
            raise RuntimeError('Target did not settle within Cartesian tolerance')
        except BaseException as exc:
            self._failure_stop(exc)
            raise
        finally:
            self._service(self.transport.set_gate,False)

    def gripper(self,opening):
        self.ready_for_motion()
        width=GRIPPER_STROKE_M*float(opening)
        if not math.isfinite(width) or not 0<=width<=GRIPPER_STROKE_M:
            raise MotionRejected('Gripper opening must be between 0 and 1')
        initial,_=self.read()
        try:
            self._service(self.transport.set_gate,True)
            self.transport.publish({'gripper':width*1000})
            samples=deque(); started=time.monotonic()
            while time.monotonic()-started<5:
                issue=readiness_error(self.transport.snapshot(),time.monotonic(),gripper=True)
                if issue:
                    raise RuntimeError(issue)
                reading,stamp=self.read()
                if np.max(np.abs(reading[:6]-initial[:6]))>math.radians(.5):
                    raise RuntimeError('Arm moved unexpectedly during gripper operation')
                if stamp>started and (not samples or stamp>samples[-1][0]):
                    samples.append((stamp,float(reading[6])))
                    while len(samples)>1 and stamp-samples[1][0]>=.35:
                        samples.popleft()
                    settled=stamp-samples[0][0]>=.35 and np.ptp([v for _,v in samples])<.0006
                    reached=abs(reading[6]-width)<.003
                    contact=width<initial[6] and time.monotonic()-started>.7 and reading[6]-width>.004
                    if settled and (reached or contact):
                        self.holding=bool(contact and width<=.002)
                        self.goal_opening=float(opening)
                        self.motion_count+=1
                        self.log({'kind':'gripper_complete','goal_width_m':width,'width_m':float(reading[6]),'holding':self.holding})
                        return float(reading[6]),self.holding
                time.sleep(.025)
            raise RuntimeError('Gripper feedback did not settle')
        except BaseException as exc:
            self._failure_stop(exc)
            raise
        finally:
            self._service(self.transport.set_gate,False)

    def close(self):
        if self.transport:
            self.transport.close()
