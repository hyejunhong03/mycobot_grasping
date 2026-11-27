#!/usr/bin/env python3
"""Own one isolated simulator and run the supplied experiment after launch settles."""
import argparse,os,signal,subprocess,sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('--log',type=Path,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
a.log.parent.mkdir(parents=True,exist_ok=True);processes=[]
try:
    with a.log.open('w') as f:
        sim=subprocess.Popen(['bash','experiments/vla/launch_m0.sh','observer_camera:=true',*json.loads(os.environ.get('P3_LAUNCH_ARGS','[]'))],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);processes.append(sim)
        deadline=time.monotonic()+90
        while not any('go_home-' in l and 'process has finished cleanly' in l for l in a.log.read_text().splitlines()):
            if sim.poll() is not None:raise RuntimeError('Gazebo exited')
            if any('Failed to activate controller' in l or ('go_home-' in l and 'process has died' in l) for l in a.log.read_text().splitlines()):raise RuntimeError('Controller/home initialization failed; see Gazebo log')
            if time.monotonic()>deadline:raise TimeoutError('Launch initialization')
            time.sleep(.2)
        print('Gazebo launch settled',flush=True)
        child=subprocess.Popen(a.command,cwd=ROOT,start_new_session=True);processes.append(child)
        code=child.wait();sys.exit(code)
finally:
    for process in reversed(processes):
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGINT)
            try:process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
