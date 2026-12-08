#!/usr/bin/env python3
"""Fast-RUA native multi-turn real-robot loop, preview or explicitly actuating."""
from collections import deque
import argparse
import base64
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from session_watch import watch_parent
import signal
import sys
import time

import cv2

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'vendor/harness/src'),str(HERE.parent)]
from rua_harness.kernel.host import Kernel
from model_service.client import MODEL, infer, tool_schema
from backend import Backend
from control import MotionRejected


def serialize(value):
    if hasattr(value,'tolist'):
        return value.tolist()
    raise TypeError(type(value).__name__)


def picture(name,bgr):
    ok,encoded=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,94])
    if not ok:
        raise RuntimeError('Image encoding failed')
    return [{'type':'text','text':name},
            {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode()}}]


def keep_image_window(messages,limit=16):
    locations=[]
    for message in messages:
        if isinstance(message.get('content'),list):
            for item in message['content']:
                if item.get('type')=='image_url':
                    locations.append(item)
    for item in locations[:-limit]:
        item.clear(); item.update(type='text',text='[Earlier image omitted; use latest observation.]')


def combined_grip_error(error):
    """Match the worker's argument-binding failure before a goto can reach the host."""
    return bool(error and error.splitlines()[-1] ==
                "TypeError: Robot.goto() got an unexpected keyword argument 'grip'")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['check','preview','execute'])
    parser.add_argument('--task',default='把蓝色物块放进绿色盒子里')
    parser.add_argument('--max-turns',type=int,default=25)
    parser.add_argument('--max-actions',type=int,default=20)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 1<=args.max_turns<=60 or not 1<=args.max_actions<=40:
        parser.error('Invalid turn/action bounds')
    output=args.output or HERE.parent/'runs'/(datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-real-'+args.mode)
    if 'FAST_RUA_SUPERVISOR_FD' not in os.environ:
        output.mkdir(parents=True,exist_ok=False)
    print('OUTPUT='+str(output),flush=True)
    lock=(HERE/'session.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    events=(output/'events.jsonl').open('a',buffering=1)
    def log(value):
        events.write(json.dumps(dict(unix_time=time.time(),**value),ensure_ascii=False,default=serialize)+'\n')
    def write(name,value):
        temp=output/(name+'.tmp')
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=serialize)+'\n')
        temp.replace(output/name)
    def cancel(*unused):
        raise KeyboardInterrupt('Operator/session interrupt')
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,cancel)
    watch_parent()
    backend=Backend(output,args.task,args.mode,log,args.max_actions)
    kernel=None
    report={'task':args.task,'mode':args.mode,'model':MODEL,'physical_success':None,
            'sam3_available':False,'perception':'model selected pixels + calibrated aligned RGB-D',
            'policy_actions':'Fast-RUA native Python robot calls; no scripted pick-and-place routine'}
    try:
        try:
            backend.open()
        except MotionRejected as exc:
            report.update(status='stopped', reason=str(exc))
            log({'kind':'hardware_not_ready','reason':str(exc)})
            return 2
        report['initial_state']=repr(backend.state())
        print('INITIAL_STATE='+report['initial_state'],flush=True)
        if args.mode=='check':
            kernel=Kernel(output/'sandbox',backend.dispatch,proxy='rua_harness.real.piperx.proxy',log=log)
            kernel.start()
            check=kernel.run('print(robot.state())\nprint(robot.camera("over_shoulder"))')
            if check.error:
                raise RuntimeError(check.error)
            report.update(status='check_passed',sandbox=kernel.sandbox_note)
            print(check.output,flush=True)
            return 0
        content=[{'type':'text','text':f'Instruction (authoritative): {args.task}\nRobot state: {backend.state()}\n'}]
        if args.mode=='preview':
            content[0]['text']+=('MODE: preflight only. Inspect images and measured depth. '
                                'Call robot.goto(...,dry_run=True) for your first arm movement. '
                                'Do not call gripper or any actual movement. Stop after the first successful dry-run.')
        else:
            content[0]['text']+=('MODE: live execution, operator present with emergency stop and cleared workspace. '
                                'Use real observations and measured depth to perform the task; motion is enabled. '
                                'First preflight your approach with dry_run=True. Use separate bounded calls and inspect feedback.')
        input_observations=deque(maxlen=16)
        for name,frame in backend.snap['frames'].items():
            input_observations.append(backend.sequence)
            content.extend(picture(name,frame))
        messages=[{'role':'system','content':(HERE/'prompt.md').read_text()},
                  {'role':'user','content':content}]
        kernel=Kernel(output/'sandbox',backend.dispatch,proxy='rua_harness.real.piperx.proxy',
                      cpu_s=30,idle_s=45,total_s=300,log=log)
        kernel.start()
        report['sandbox']=kernel.sandbox_note
        tools=tool_schema()
        previous_grip_error_at_action = None
        for turn in range(1,args.max_turns+1):
            keep_image_window(messages)
            body={'model':MODEL,'messages':messages,'tools':tools,'tool_choice':'auto','stream':False,
                  'temperature':0.0,'top_p':1.0,'max_tokens':2048,
                  'chat_template_kwargs':{'enable_thinking':False}}
            write(f'turn-{turn:02d}-inputs.json',list(input_observations))
            write(f'turn-{turn:02d}-request.json',body)
            t=time.monotonic()
            reply=infer(body)
            write(f'turn-{turn:02d}-response.json',reply)
            choice=reply['choices'][0]
            if choice.get('finish_reason')=='length':
                raise RuntimeError('Truncated model response; not executed')
            message=choice['message']
            calls=message.get('tool_calls') or []
            if not calls:
                raise RuntimeError('Model returned no native tool call')
            messages.append({k:message[k] for k in ('role','content','tool_calls') if k in message})
            log({'kind':'model_turn','turn':turn,'seconds':time.monotonic()-t,'usage':reply.get('usage')})
            print(f'TURN {turn} model_seconds={time.monotonic()-t:.2f}',flush=True)
            for call in calls:
                name=call['function']['name']; arguments=json.loads(call['function']['arguments'])
                if name=='finish':
                    report.update(status='model_finished',finish=arguments)
                    print('MODEL_FINISH='+json.dumps(arguments,ensure_ascii=False),flush=True)
                    backend.look('all')
                    return 0
                if name!='python' or not isinstance(arguments.get('code'),str):
                    raise ValueError('Invalid native tool call')
                code=arguments['code']
                (output/f'turn-{turn:02d}-cell-{call["id"][-8:]}.py').write_text(code)
                print(code,flush=True)
                backend.preview_passed=False
                result=kernel.run(code)
                text=result.output+('\n'+result.error if result.error else '')
                repeated_grip_error = False
                if combined_grip_error(result.error):
                    text += ("\nPiperX: call robot.goto(...) for the arm only. "
                             "Use robot.gripper(opening) in a separate call when appropriate.")
                    count = backend.control.motion_count
                    repeated_grip_error = previous_grip_error_at_action == count
                    previous_grip_error_at_action = count
                elif backend.preview_passed:
                    previous_grip_error_at_action = None
                print(text,flush=True)
                messages.append({'role':'tool','tool_call_id':call['id'],'content':text or '(no printed output)'})
                log({'kind':'cell_result','turn':turn,'output':text,'stopped':result.stopped})
                if result.stopped:
                    report.update(status='stopped',reason=text,turns=turn)
                    return 2
                if repeated_grip_error:
                    reason = '重复请求 goto 同时控制夹爪。PiperX 的移动和夹爪开合须分别调用。'
                    report.update(status='stopped',reason=reason,turns=turn)
                    log({'kind':'tool_contract_error','turn':turn,'reason':reason})
                    return 2
                if args.mode=='preview' and backend.preview_passed and not result.error:
                    report.update(status='preflight_passed',turns=turn)
                    return 0
            images=[]
            for observation,name,frame in backend.pictures:
                input_observations.append(observation)
                images.extend(picture(name,frame))
            backend.pictures.clear()
            if images:
                messages.append({'role':'user','content':images})
            if backend.control.motion_count>=args.max_actions:
                report.update(status='action_limit',turns=turn)
                return 0
            write('conversation.json',messages)
        report.update(status='turn_limit',turns=args.max_turns)
        return 2
    except KeyboardInterrupt as exc:
        report.update(status='stopped',reason=str(exc))
        log({'kind':'operator_stop','reason':str(exc)})
        return 130
    except BaseException as exc:
        report.update(status='error',error=type(exc).__name__+': '+str(exc))
        log({'kind':'session_error','error':report['error']})
        raise
    finally:
        report['completed_motion_calls']=backend.control.motion_count
        report['motion_failure']=backend.control.latch
        write('result.json',report)
        if kernel:
            kernel.close()
        backend.close()
        events.close(); lock.close()
        print('RESULT='+json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':
    raise SystemExit(main())
