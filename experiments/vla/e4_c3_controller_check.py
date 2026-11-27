"""Compare installed JTC interpolation with C3's exact checked polynomial."""
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicHermiteSpline
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.chunk_connection_c3 import physical
A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_c3_20261125'


def main():
    inc=Path('/opt/ros/humble/include');binary=OUT/'controller_probe'
    args=['g++','-std=c++17','-O2','-I'+str(inc)]+['-I'+str(p) for p in inc.iterdir() if p.is_dir()]
    args += [str(ROOT/'experiments/vla/c3_controller_probe.cpp'),'-L/opt/ros/humble/lib','-Wl,-rpath,/opt/ros/humble/lib','-ljoint_trajectory_controller','-lrclcpp','-lrcutils','-o',str(binary)]
    subprocess.run(args,check=True)
    data=json.loads((OUT/'offline.json').read_text());inputs=[];expected=[];segments=0
    for row in data['rows']:
        r=row['connection']
        if not r['ok']:continue
        p=A/'e4_k8_20261125/evaluation/k8/E4_s43'/row['condition']
        cfg=json.loads((p/'metadata.json').read_text())['contract']
        c=json.loads((p/'policy_commands.json').read_text())[row['command_index']]
        q=np.vstack([physical(c['current_qg'],cfg),physical(r['actions'],cfg)])
        v=np.vstack([c['current_velocity'],r['velocities']]);times=np.r_[c['header_start_sim'],r['times']]
        for i,h in enumerate(np.diff(times)):
            # ROS stamps are integer nanoseconds; use exactly that contract here.
            h=round(float(h)*1e9)/1e9
            for j in range(7):
                s=CubicHermiteSpline([0,h],q[i:i+2,j],v[i:i+2,j])
                for frac in [0.,.25,.5,.75,1.]:
                    t=round(h*frac*1e9)/1e9
                    inputs.append(f'{h:.17g} {q[i,j]:.17g} {v[i,j]:.17g} {q[i+1,j]:.17g} {v[i+1,j]:.17g} {t:.17g}')
                    expected.append([float(s(t,k)) for k in [0,1,2]])
            segments+=1
    result=subprocess.run([str(binary)],input='\n'.join(inputs)+'\n',text=True,capture_output=True,check=True)
    values=np.array([[float(v) for v in line.split()] for line in result.stdout.splitlines()]);expected=np.array(expected)
    assert values.shape==expected.shape and len(expected)>0
    errors=np.max(abs(values-expected),axis=0)
    assert np.all(errors<1e-6),errors
    lib=Path('/opt/ros/humble/lib/libjoint_trajectory_controller.so')
    report=dict(passed=True,segments=segments,scalar_samples=len(expected),max_error_position_velocity_acceleration=errors.tolist(),
        controller_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
        offline_sha256=hashlib.sha256((OUT/'offline.json').read_bytes()).hexdigest(),
        scope='Installed interpolation function, not Gazebo dynamics or tracking. Analytic extrema checked separately.')
    (OUT/'controller_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
