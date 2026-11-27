"""Stage 1 only: existing checkpoints, no training or simulation."""
import argparse,collections,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
BASE=ROOT/'experiments/vla/artifacts/f_series_20261118'
SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'
RBASE=ROOT/'experiments/vla/artifacts/r_series_20261118'
OUT=BASE/'k2_horizon_diagnosis'

def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')

def execution_audit():
    OUT.mkdir(exist_ok=True);rows=[]
    for file in sorted((BASE/'evaluation').glob('*/*/policy_commands.json')):
        commands=json.loads(file.read_text());counts={k:collections.Counter() for k in ['selected','submitted','accepted_both','completed']}
        for c in commands:
            key=','.join(map(str,c['selected_indices']));counts['selected'][key]+=1
            if 'transaction_index' in c:counts['submitted'][key]+=1
            if c.get('execution',{}).get('accepted')==[True,True]:counts['accepted_both'][key]+=1
            if c.get('execution',{}).get('ok') and 'completion_qg' in c:counts['completed'][key]+=1
        rows.append(dict(model=file.parent.parent.name,episode=file.parent.name,counts={k:dict(v) for k,v in counts.items()}))
    write(OUT/'execution_indices.json',rows)
    old=json.loads((BASE/'offline_K2.json').read_text());lines=['# K=2/H=16 오차 분해 — 1단계','', '이 단계는 기존 가중치 재추론만 수행한다. 학습·시뮬레이션·손실 변경 없음.','', '## 실제 선택 index','', '| 모델/실행 | 선택 | 제출 | 양쪽 수락 | 완료 |','|---|---|---|---|---|']
    for r in rows:lines.append('| '+r['model']+'/'+r['episode']+' | '+' | '.join(str(v) for v in r['counts'].values())+' |')
    lines+=['','## 기존 K2 분석에서 확인 가능한 결과','', '아래 TCP는 실제 상태의 TCP가 아니라, 동일 Teacher 관측에서 예측 목표와 정답 목표의 FK 오차다. K2는 0-based index 1,2.','', '| 모델 | 정상 K2 TCP p95 mm | 정상 K2 TCP max mm | 교정 관측 K2 TCP p95 mm |','|---|---:|---:|---:|']
    for n in ['B1','F0_2000','F1_2000']:
        g=old[n]['groups'];lines.append(f'| {n} | {g["normal"]["K2_tcp_p95_mm"]:.3f} | {g["normal"]["K2_tcp_max_mm"]:.3f} | {g["correction"]["K2_tcp_p95_mm"]:.3f} |')
    lines+=['','전체 H16와 각 horizon의 같은 관측·같은 mask 기준 MAE/p95/max는 기존 파일에 없어 재추론이 필요하다. 기존 K2 p95와 전체 H16 MAE를 서로 같은 통계로 비교하지 않는다.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))

def infer():
    import torch
    from vla.checkpoint import load
    from m2_d5_analyze import sha
    torch.set_num_threads(2)
    audit=json.loads((RBASE/'group_audit.json').read_text())
    assert sha(SOURCE/'cache/B3/features.pt')==audit['source_cache_sha256']
    assert sha(RBASE/'groups.npz')==audit['group_file_sha256']
    p=torch.load(SOURCE/'cache/B3/features.pt',map_location='cpu',weights_only=True);groups=dict(np.load(RBASE/'groups.npz'))
    paths={'B1':SOURCE/'models/B1/best.pt'}
    for name in ['F0','F1']:
        for step in [500,1000,2000]:paths[f'{name}_{step}']=BASE/'models'/name/f'step_{step}.pt'
    records=[];digests={};valid=p['mask'].numpy();truth=p['physical_action'].numpy()
    def stats(e):
        return dict(count=len(e),axis_mae=e.mean(0).tolist(),axis_p95=np.percentile(e,95,axis=0).tolist(),axis_max=e.max(0).tolist(),arm_mae=float(e[:,:6].mean()),gripper_mae=float(e[:,6].mean())) if len(e) else dict(count=0)
    with torch.inference_mode():
        for name,path in paths.items():
            model,ck=load(path,device='cuda');assert ck['contract']==p['contract'];pred=[]
            for i in range(0,len(truth),128):
                sl=slice(i,i+128);pred.append(model.predict(p['patch_features'][sl].cuda(),p['text_features'][sl].cuda(),p['state'][sl].cuda()).cpu().numpy())
            pred=np.concatenate(pred);n=ck['contract']['normalization']['action'];pred[:,:,:6]=pred[:,:,:6]*n['std']+n['mean'];error=abs(pred-truth)
            digests[name]=sha(path)
            for group in ['normal','correction','post_recovery']:
                ix=groups[group];v=valid[ix];e=error[ix]
                for horizon in range(16):records.append(dict(model=name,group=group,window=str(horizon),**stats(e[:,horizon][v[:,horizon]])))
                for window,indices in [('K2',[1,2]),('observed_alternative_K2',[2,3]),('H16',list(range(16))),('other14',[0]+list(range(3,16)))]:records.append(dict(model=name,group=group,window=window,**stats(e[:,indices][v[:,indices]])))
                if group=='correction':records.append(dict(model=name,group=group,window='actual_corrective_targets',**stats(e[groups['correction_target_mask'][ix]&v])))
            del model
            print('Analyzed',name,flush=True)
    write(OUT/'horizon_errors.json',dict(scope='same training observations; z=0; physical arm radians and dimensionless g; valid-target weighted statistics',checkpoint_sha256=digests,source_cache_sha256=audit['source_cache_sha256'],group_sha256=audit['group_file_sha256'],joint_names=p['contract']['joint_names'],rows=records))
    with (OUT/'horizon_errors.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['model','group','window','count','arm_mae_rad','gripper_mae']+[f'{s}_axis_{i}' for s in ['mae','p95','max'] for i in range(7)])
        for r in records:
            if r['count']:w.writerow([r['model'],r['group'],r['window'],r['count'],r['arm_mae'],r['gripper_mae']]+sum([r['axis_'+s] for s in ['mae','p95','max']],[]))
    lines=['','## 동일 관측 K2/H16 MAE','', '| 모델 | 그룹 | K2 arm rad | H16 arm rad | K2 g | H16 g |','|---|---|---:|---:|---:|---:|']
    for name in paths:
        for group in ['normal','correction','post_recovery']:
            rr={r['window']:r for r in records if r['model']==name and r['group']==group};a,b=rr['K2'],rr['H16'];lines.append(f'| {name} | {group} | {a["arm_mae"]:.6f} | {b["arm_mae"]:.6f} | {a["gripper_mae"]:.6f} | {b["gripper_mae"]:.6f} |')
    lines+=['','관절별·horizon별 MAE/p95/max와 valid target 개수는 CSV/JSON에 기록했다. 교정 관측의 전체 chunk와 실제 교정 target mask 통계를 구분한다. 지표 차이는 손실 가중 실험의 근거이지, H16/K2 불일치가 파지 실패 원인이라는 증명은 아니다.']
    report=OUT/'REPORT.md';report.write_text(report.read_text()+'\n'.join(lines)+'\n')
    write(OUT/'complete.json',dict(completed=True,models=list(paths),training_updates=0,simulation_runs=0))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--audit-only',action='store_true');args=parser.parse_args()
    execution_audit()
    if not args.audit_only:infer()
