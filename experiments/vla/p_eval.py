#!/usr/bin/env python3
"""P0: evaluate learned policies on the fixed protocol positions (V or T).

Thin wrapper around gen_eval.py; gen_eval.py itself is NOT modified (other experiments hash it).
  * --set V|T reads artifacts/protocol_20261125/{V,T}.json and checks its sha256.
  * Episodes are recorded without the raw rosbag (record_raw=False); rgb/, signals.npz,
    frames.csv, events and result.json are kept as before.
  * T is final-report only: it refuses unless --final-test is given.
Each condition is ('V03', 'S0', xy, None, 0.): S0 observation pose, cube moved to xy. Results go to
<root>/<variant>/<model>/<id>/result.json with the protocol id and source candidate added.

  * --delay-max S (opt-in, default off): if the unchanged safety gate rejects a chunk for
    velocity/acceleration, shift ALL its target times by the smallest delay (10 ms steps, <= S)
    that passes the same gate. Targets, limits and the gate itself are unchanged; with no
    rejection the command is identical. Used delays are saved to <episode>/delay_log.json.

  * --nudge-mm M (opt-in, P2-1): slide the cube M mm sideways during the approach (p_nudge.py),
    starting --nudge-start s after observation-ready, over --nudge-duration s.

    python3 experiments/vla/p_eval.py --set V --models E4_s42=experiments/vla/artifacts/e4_combined_20261124/models/E4_s42/step_24000.pt
"""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import gen_eval,m2_runtime
from m2_runtime import RemoteRecorder
from vla.contracts import ContractError,validate_motion
from p_nudge import NudgeMixin,spec as nudge_spec,target_xy
P=ROOT/'experiments/vla/artifacts/protocol_20261125'


def positions(name):
    d=json.loads((P/f'{name}.json').read_text())
    if hashlib.sha256(json.dumps(d['positions'],sort_keys=True).encode()).hexdigest()!=d['sha256']:raise RuntimeError(f'{name}.json sha256 mismatch')
    return d['positions']


class NoRawCollector(NudgeMixin,gen_eval.GenCollector):
    def make_recorder(self,path):
        recorder=RemoteRecorder(path,dict(self.cfg,record_raw=False));self.spin(.02);return recorder
    def learned(self,path,*args,**kw):
        DELAY['log'].clear()
        try:return super().learned(path,*args,**kw)
        finally:
            if DELAY['max']>0:gen_eval.save(Path(path)/'delay_log.json',dict(delay_max_s=DELAY['max'],delays=list(DELAY['log'])))


DELAY=dict(max=0.,log=[])


def delayed_validate(selected,times,current,start,cfg,current_velocity=None):
    """validate_motion with a minimal uniform delay; shifts `times` in place so the caller sends the delayed times."""
    try:return validate_motion(selected,times,current,start,cfg,current_velocity=current_velocity)
    except ContractError as exc:
        first=exc
        if str(exc) not in ('velocity_limit','acceleration_limit'):raise
    for k in range(1,int(round(DELAY['max']/.01))+1):
        try:out=validate_motion(selected,times+k*.01,current,start,cfg,current_velocity=current_velocity)
        except ContractError as exc:
            if str(exc) not in ('velocity_limit','acceleration_limit'):raise
            continue
        times+=k*.01;DELAY['log'].append(dict(header_start_sim=float(start),delay_s=k*.01,original_reason=str(first)));return out
    raise first


def main():
    p=argparse.ArgumentParser()
    # P = the 9 start-pose perturbations of gen_eval.SETS['perturb'] (cube at S0, one joint offset before the episode)
    # J = every joint offset +-0.05 rad (j5 +-0.02), ~1.7x the D-collection start offsets (+-0.03, j5 +-0.01)
    p.add_argument('--set',required=True,choices=['V','T','N','P','J']);p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--variant',default='k16');p.add_argument('--k',type=int,default=16);p.add_argument('--tolerance',type=float,default=0.005)
    p.add_argument('--root',type=Path,default=P/'eval');p.add_argument('--ids',nargs='+',help='subset of ids (smoke test)')
    p.add_argument('--delay-max',type=float,default=0.,help='opt-in: max uniform chunk delay (s) when the gate rejects for velocity/acceleration')
    p.add_argument('--nudge-mm',type=float,default=0.,help='opt-in: tangential cube slide (mm, signed) during the approach')
    p.add_argument('--nudge-start',type=float,default=1.5);p.add_argument('--nudge-duration',type=float,default=.5)
    p.add_argument('--final-test',action='store_true',help='required for T (final report only)')
    a=p.parse_args()
    if a.set=='T' and not a.final_test:raise SystemExit('T is the held-out test set: evaluate it only after freezing, with --final-test')
    if a.set=='P':pos=[];gen_eval.SETS['P']=list(gen_eval.SETS['perturb'])
    elif a.set=='J':pos=[];gen_eval.SETS['J']=[(f'j{j+1}_{n}{round(d*1000):03d}','S0',None,j,s*d) for j in range(6) for n,s in (('p',1),('m',-1)) for d in [.02 if j==4 else .05]]
    else:pos=positions(a.set);gen_eval.SETS[a.set]=[(r['id'],'S0',tuple(r['xy']),None,0.) for r in pos]
    gen_eval.GenCollector=NoRawCollector
    if a.nudge_mm:
        assert a.set not in ('T','P','J') and a.variant not in ('k16','k8','k16_delay'),'nudge runs need their own --variant and are not run on T'
        NoRawCollector.nudge=nudge_spec(a.nudge_mm,a.nudge_start,a.nudge_duration)
    if a.delay_max>0:
        assert a.delay_max<=0.2 and a.variant not in ('k16','k8'),'use a separate --variant name for delayed runs'
        DELAY['max']=a.delay_max;m2_runtime.validate_motion=delayed_validate
    ga=argparse.Namespace(variant=a.variant,k=a.k,te=False,te_m=0.01,set=[a.set],tolerance=a.tolerance,models=a.models,
                          root=a.root/a.set,connection=None,conditions=a.ids)
    import rclpy;rclpy.init(args=[])
    try:gen_eval.run(ga)
    finally:rclpy.shutdown()
    # annotate results with protocol provenance (idempotent)
    src={r['id']:r for r in pos}
    for m in a.models:
        name=m.split('=',1)[0]
        for rid,r in src.items():
            f=a.root/a.set/a.variant/name/rid/'result.json'
            if f.exists():
                row=json.loads(f.read_text());row.update(protocol_set=a.set,protocol_id=rid,protocol_source=r['source'])
                if a.nudge_mm:row.update(nudge=NoRawCollector.nudge,nudged_xy=target_xy(r['xy'],a.nudge_mm))
                gen_eval.save(f,row)


if __name__=='__main__':main()
