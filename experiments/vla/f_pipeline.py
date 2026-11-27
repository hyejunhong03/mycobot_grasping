import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/vla/artifacts/f_series_20261118';SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'
while not (BASE/'models/F1/result.json').exists():
 if 'Traceback' in (BASE/'training.log').read_text():raise RuntimeError('Training failed; see training.log')
 time.sleep(5)
b=json.loads((BASE/'B1_offline.json').read_text());selection={};paths={'B1':str(SOURCE/'models/B1/best.pt')}
for name in ['F0','F1']:
 history=json.loads((BASE/'models'/name/'history.json').read_text());rows=[r for r in history if r['step'] in [500,1000,2000]]
 passed=[r for r in rows if all(r['metrics'][k]<=1.2*b[k] for k in ['normal_arm_mae_rad','first_target_tcp_mm'])]
 chosen=min(passed,key=lambda r:r['metrics']['correction_target_arm_mae_rad']) if passed else rows[-1]
 selection[name]=dict(step=chosen['step'],preservation_passed=bool(passed),adopted=False,purpose='candidate diagnostic' if passed else 'diagnostic only: all checkpoints failed preservation',checkpoints=rows)
 paths[name]=str(BASE/'models'/name/f"step_{chosen['step']}.pt")
(BASE/'selection.json').write_text(json.dumps(dict(paths=paths,selection=selection,threshold_ratio=1.2,selection_uses_heldout=False),indent=2))
os.symlink(SOURCE/'rephased_m1',BASE/'rephased_m1',target_is_directory=True)
with (BASE/'evaluation.log').open('w') as f:subprocess.run([sys.executable,'experiments/vla/b_sim_session.py','--log',str(BASE/'gazebo.log'),sys.executable,'experiments/vla/f_evaluate.py'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
with (BASE/'analysis.log').open('w') as f:subprocess.run([sys.executable,'experiments/vla/f_analyze.py'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
(BASE/'pipeline_complete.json').write_text(json.dumps(dict(completed=True)))
