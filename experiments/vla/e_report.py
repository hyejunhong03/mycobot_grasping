"""E-series progress and fixed-endpoint report; never equate offline sensitivity with adaptation."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from e_common import config,save

def summarise(folder):
    result=json.loads((folder/'result.json').read_text());ex=result['execution'];ev=result['evaluation']
    row=dict(condition=folder.name,object_xy=result.get('object_xy'),perturbation=result.get('perturbation'),reason=ex.get('reason'),success=bool(ev.get('success')),attach=any(x.get('event')=='attach' for x in ev.get('events',[])),place_error_m=ev.get('final_place_error_m'))
    if (folder/'signals.npz').exists() and (folder/'metadata.json').exists():
        meta=json.loads((folder/'metadata.json').read_text())
        with np.load(folder/'signals.npz') as data:j=data['joints']
        active=j[j[:,1]>=meta['ready_sim']]
        if len(active):row['j1_min_deg']=float(np.degrees(active[:,3]).min())
    return row

def main():
    cfg=config();base=ROOT/cfg['output'];lines=['# E1/E2/E3 진행 및 평가 결과','', '조건당 1회 폐루프 파일럿. RGB swap은 입력 민감도이며 독립적 인과 효과가 아니다. R5는 개발 검증 1개 위치이며 최종 독립 테스트가 아니다.','', '| 모델/step | Train action loss | R5 action loss | RGB swap S0→S2 follow | 첫 청크 S2−S0 deg | Teacher deg |','|---|---:|---:|---:|---:|---:|']
    summary={}
    for name in cfg['variants']:
        entries=[]
        for p in sorted((base/'models'/name/'metrics').glob('step_*.json'),key=lambda p:int(p.stem.split('_')[-1])):
            r=json.loads(p.read_text());entries.append(r)
            if r['step'] not in cfg['checkpoints']:continue
            q=r['reaction'];f=q['first_chunk_same_state'];follow=q['rgb_swap_pairs']['S0_00->S2_00']['rgb_swap']['follow_j1']
            lines.append(f'| {name}/{r["step"]} | {r["train_z0"]["selection_loss"]:.5f} | {r["validation_z0"]["selection_loss"]:.5f} | {follow:.4f} | {f["S2_minus_S0_deg"]:.3f} | {f["teacher_S2_minus_S0_deg"]:.3f} |')
        summary[name]=dict(training_complete=(base/'models'/name/'complete.json').exists(),last_step=entries[-1]['step'] if entries else 0)
    lines+=['','## 실제 Gazebo 위치 적응 및 성공','', 'K16, 실측 상태 허용폭 0.005, 기존 관절/속도/가속도 한계. 최종 24,000 checkpoint를 고정 평가한다. 모델 선택에 따라 유리한 결과만 골라 집계하지 않는다.','', '| 모델 | base/5 | S1·S2/2 | U1–U5/5 | 교란/9 | j1 기울기(근사 Teacher 기준) |','|---|---|---|---|---|---:|']
    # Existing reference is a three-point approximation, not unseen-position IK truth.
    reference_xy=np.array([[.18,0],[.175,.01],[.16,.025]])
    coef=np.polyfit(np.degrees(np.arctan2(reference_xy[:,1],reference_xy[:,0])),[19.8,23.5,30.5],1)
    for name in ['B1','C0','C1',*cfg['variants']]:
        historical=name not in cfg['variants']
        folder=(ROOT/'experiments/vla/artifacts/gen_eval_20261120/k16'/name) if historical else (base/'evaluation/k16'/name)
        summary.setdefault(name,dict(historical_reference=historical))
        rows=[];counts={k:[0,0] for k in ['base','scenes','unseen','perturb']};pose=[]
        for p in sorted(folder.glob('*/result.json')):
            r=summarise(p.parent);rows.append(r);n=r['condition'];group='scenes' if n in ['S1','S2'] else 'unseen' if n.startswith('U') else 'base' if n.startswith('G') or n=='S0' else 'perturb'
            counts[group][0]+=r['success'];counts[group][1]+=1
            meta=p.parent/'metadata.json'
            if group!='perturb' and meta.exists():pose.append(json.loads(meta.read_text())['initial_qg'][:6])
        if not rows:continue
        position=[r for r in rows if r['perturbation'] is None and r.get('j1_min_deg') is not None]
        slope=None
        if len(position)>=2:
            needed=[float(np.polyval(coef,np.degrees(np.arctan2(r['object_xy'][1],r['object_xy'][0])))) for r in position]
            if np.ptp(needed)>1e-6:slope=float(np.polyfit(needed,[r['j1_min_deg'] for r in position],1)[0])
        pose_span=np.ptp(np.array(pose),axis=0).tolist() if pose else None
        summary[name].update(rollouts=rows,counts=counts,j1_response_slope=slope,actual_initial_arm_span_rad=pose_span,attach_counts={k:sum(bool(r.get('attach')) for r in rows if ('scenes' if r['condition'] in ['S1','S2'] else 'unseen' if r['condition'].startswith('U') else 'base' if r['condition'].startswith('G') or r['condition']=='S0' else 'perturb')==k) for k in counts},position_cases=len(position),expected_cases=21,evaluation_complete=len(rows)==21)
        cells=['{}/{} tested {}'.format(counts[k][0],total,counts[k][1]) for k,total in [('base',5),('scenes',2),('unseen',5),('perturb',9)]]
        lines.append('| '+name+' | '+' | '.join(cells)+' | '+(f'{slope:.3f}' if slope is not None else '미평가')+' |')
    lines+=['','']
    lines[-1]='위치 반응의 주 평가는 동일 초기 자세에서 물체 위치를 바꾼 Gazebo 실행이다. 실제 초기 자세 편차는 summary.json에 기록한다. 기울기는 기존 Teacher 3점 선형 근사이므로 절대적인 정답 지표가 아니다.'
    save(base/'summary.json',summary);(base/'REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))
if __name__=='__main__':main()
