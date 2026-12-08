from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np

from cameras import Cameras,ROOT,HERE
from rig import CALIBRATION
sys.path.insert(0,str(ROOT/'projects/pear_piperx'))
from hardware import read_only_joints

out=HERE.parent/'runs'/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-rgbd-check')
out.mkdir(parents=True)
cams=Cameras(out)
try:
    cams.open()
    with read_only_joints() as read:
        snap=cams.capture(read)
    cams.save(out/'capture',snap)
    k=cams.intrinsics
    cal=json.loads((CALIBRATION/'base_from_global.json').read_text())
    T=np.array(cal['T_base_from_global_color'])
    v,u=np.indices(snap['depth'].shape)
    rays=np.stack(((u-k['cx'])/k['fx'],(v-k['cy'])/k['fy'],np.ones_like(u)),axis=-1)
    xyz=(rays*snap['depth'][...,None])@T[:3,:3].T+T[:3,3]
    region=(u>100)&(u<550)&(v>140)&(v<400)&(snap['depth']>.3)&(snap['depth']<1.4)
    table=xyz[...,2][region]
    report={'output':str(out),'intrinsics':k,'warmup_s':cams.warmup['elapsed_s'],
            'skew_s':snap['image_state_skew_s'],'valid_depth_fraction':float((snap['depth']>0).mean()),
            'table_z_quantiles_m':np.percentile(table,[10,50,90]).tolist(),
            'table_reference_z_m':cal['T_base_from_board'][2][3],
            'motion_commands_sent':0}
    (out/'check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
finally:
    cams.close()
