#!/usr/bin/env python3
"""Map of protocol evaluation outcomes per model (V or T): where each policy succeeded/failed.

    python3 experiments/vla/p_eval_map.py --set V
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).resolve().parent))
from p_protocol import REGION
A=ROOT/'experiments/vla/artifacts';P=A/'protocol_20261125'
MODELS=[('E4_s42','C'),('E4_s43','C'),('E4_s44','C'),('modular','C'),('modular_D200','D200'),('D100_s42','D100'),('D200_s42','D200'),('D200_s43','D200'),('D200_s44','D200'),
        ('D200_s42_ema','D200'),('D200_s43_ema','D200'),('D200_s44_ema','D200')]


def outcome(name,s,rid):
    f=P/'eval'/s/(name if name.startswith('modular') else f'k16/{name}')/rid/'result.json'
    if not f.exists():return None
    d=json.loads(f.read_text());e=d['evaluation']
    if e.get('success'):return 'success'
    picked=any(x['event']=='attach' for x in e.get('events',[])) and (e.get('lift_hold_s') or 0)>=.5
    return 'picked' if picked else 'fail'


def main(s):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams['font.family']='Noto Sans CJK JP'
    pos=json.loads((P/f'{s}.json').read_text())['positions']
    m3=json.loads((A/'m3_expand_20261123/progress.json').read_text());c=np.array([e['xy'] for e in m3['episodes']]+[[.18,0],[.175,.01],[.16,.025]])
    d=sorted(json.loads((A/'d_collect_20261125/progress.json').read_text())['episodes'],key=lambda e:e['order']);dxy=np.array([e['xy'] for e in d])
    t=np.radians(np.linspace(REGION['az_min_deg'],REGION['az_max_deg'],200))
    wedge=np.r_[np.c_[REGION['r_min']*np.cos(t),REGION['r_min']*np.sin(t)],np.c_[REGION['r_max']*np.cos(t[::-1]),REGION['r_max']*np.sin(t[::-1])]]*100
    fig,axes=plt.subplots(3,4,figsize=(20,15.5))
    style={'success':dict(marker='o',c='#208147',s=90,label='완전 성공'),'picked':dict(marker='^',c='#e39b1b',s=100,label='집어 올림 · 이후 실패'),'fail':dict(marker='X',c='#ce3333',s=100,label='실패 (못 잡음)')}
    for ax,(name,data) in zip(axes.flat,MODELS):
        ax.add_patch(Polygon(wedge,fill=False,ls='--',ec='#da8521',lw=1))
        if data!='C':n=int(data[1:]);ax.scatter(dxy[:n,0]*100,dxy[:n,1]*100,s=5,c='#9bc9a9',label=f'학습: D 앞 {n}곳',zorder=1)
        ax.scatter(c[:,0]*100,c[:,1]*100,marker='s',s=14,facecolor='none',ec='#7a7a7a',label='학습: 기존 22곳 (46 ep)',zorder=2)
        cnt={'success':0,'picked':0,'fail':0}
        for p in pos:
            o=outcome(name,s,p['id'])
            if o is None:continue
            cnt[o]+=1;st=dict(style[o]);st.pop('label');ax.scatter(p['xy'][0]*100,p['xy'][1]*100,ec='white',lw=.6,zorder=5,**st)
            ax.annotate(p['id'][1:],(p['xy'][0]*100,p['xy'][1]*100),xytext=(5,4),textcoords='offset points',fontsize=7,color='#444')
        for k,v in style.items():ax.scatter([],[],ec='white',**v)
        title={'modular':'모듈식 기준선 (기존 46 ep)','modular_D200':'모듈식 기준선 (46 + D200)'}.get(name,name+(' (46 ep)' if data=='C' else f' (46 + {data})'))
        ax.set_title(f'{title} — 성공 {cnt["success"]}/{len(pos)}, 집어 올림 {cnt["success"]+cnt["picked"]}',fontsize=11)
        ax.set(xlim=(0,26),ylim=(-10,25));ax.set_aspect('equal');ax.grid(alpha=.2);ax.tick_params(labelsize=8)
    axes[0,0].legend(loc='upper left',fontsize=8);axes[1,0].legend(loc='upper left',fontsize=8)
    for ax in axes[-1]:ax.set_xlabel('World X (cm)')
    for ax in axes[:,0]:ax.set_ylabel('World Y (cm)')
    fig.suptitle(f'Protocol {s} ({len(pos)}곳) 평가 결과 — 큐브 위치별 성공/실패 (K16, 위치당 1회)',fontsize=14)
    fig.text(.5,.01,'초록 점 = 해당 모델의 학습 위치. 번호는 V 점 id. 주황 삼각형은 큐브를 집어 올린 뒤 안전 검사(가속도·속도 한계)나 놓기에서 실패한 경우입니다.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.02,1,.97));out=P/'eval'/s/'eval_map.png';fig.savefig(out,dpi=110);print(out)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--set',default='V',choices=['V','T']);main(a.parse_args().set)
