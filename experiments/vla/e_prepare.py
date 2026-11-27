"""Preserve the 46-episode train cache; build supervision and held-out R5 cache only."""
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from e_common import config,sha,save,atomic_torch,aligned_xy
from vla.data.dataset import EpisodeSamples
from vla.models.clip_encoder import FrozenCLIP

def main():
    cfg=config();out=ROOT/cfg['output'];out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/cfg['source_cache'];meta=json.loads((cache/'cache.json').read_text());digest=sha(cache/'features.pt')
    assert digest==meta['cache_sha256']
    p=torch.load(cache/'features.pt',map_location='cpu',weights_only=True)
    assert len(p['state'])==13962 and len(set(p['episode_ids']))==46
    dataset=Path(meta['source_dataset']);provenance={};xy=np.zeros((len(p['state']),2));valid=np.zeros(len(xy),bool)
    ids=np.array(p['episode_ids']);times=np.array(p['t_obs'])
    for name in dict.fromkeys(p['episode_ids']):
        path=dataset/'episodes'/name;truth=path/'evaluation/object.npy';ix=np.flatnonzero(ids==name)
        xy[ix],valid[ix]=aligned_xy(np.load(truth),times[ix],cfg['xy_max_age_s'])
        provenance[str(truth.resolve())]=sha(truth)
    labels=out/'xy_supervision.pt'
    if not labels.exists():atomic_torch(labels,dict(xy=torch.tensor((xy-np.array(cfg['xy_center_m']))/cfg['xy_scale_m'],dtype=torch.float32),mask=torch.tensor(valid),source_cache_sha256=digest))
    else:
        a=torch.load(labels,weights_only=True);assert a['source_cache_sha256']==digest
        assert torch.equal(a['mask'],torch.tensor(valid))
        assert torch.equal(a['xy'],torch.tensor((xy-np.array(cfg['xy_center_m']))/cfg['xy_scale_m'],dtype=torch.float32))
    valpath=ROOT/cfg['validation_episode'];vm=json.loads((valpath/'metadata.json').read_text())
    assert vm['camera']==p['contract']['camera'] and vm['split']=='verification_only'
    assert valpath.resolve() not in {(dataset/'episodes'/e).resolve() for e in set(ids)}
    # Validate position hold-out, including M1 scenes whose old metadata lacks object_xy.
    positions=[[.18,0],[.175,.01],[.16,.025]]
    prog=json.loads((ROOT/'experiments/vla/artifacts/m3_expand_20261123/progress.json').read_text())
    positions += [e['xy'] for e in prog['episodes']]
    assert not any(np.allclose(x,cfg['validation_xy'],atol=1e-9,rtol=0) for x in positions)
    valfile=out/'validation_R5.pt'
    val_sources={str(valpath/'steps.npz'):sha(valpath/'steps.npz'),str(valpath/'metadata.json'):sha(valpath/'metadata.json')}
    val_sources[str(valpath/'evaluation/object.npy')]=sha(valpath/'evaluation/object.npy')
    val_sources.update({str(x):sha(x) for x in sorted((valpath/'rgb').glob('*.png'))})
    if not valfile.exists():
        # Rephase R5 using the same actual-onset rule without modifying its files.
        from b1_rephase import onset_and_frame
        import yaml
        settings=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text())['initial_alignment']
        frames=[{**r,'stamp':float(r['stamp']),'received_sim':float(r['received_sim'])} for r in csv.DictReader((valpath/'frames.csv').open())]
        trace=[json.loads(l) for l in (valpath/'teacher_actions.jsonl').read_text().splitlines()]
        onset=onset_and_frame(dict(np.load(valpath/'signals.npz')),frames,vm,trace,settings)
        ds=EpisodeSamples(valpath);ts=np.load(valpath/'steps.npz')['t_obs']
        keep=[i for i in range(len(ds)) if ts[i]>=onset['first_frame_stamp'] and ds.steps['action_mask'][i].any()]
        dev='cuda' if torch.cuda.is_available() else 'cpu';enc=FrozenCLIP(p['config']['clip']).to(dev);before=enc.state_hashes()
        visual=[];states=[];actions=[];masks=[]
        for start in range(0,len(keep),32):
            batch=[ds[i] for i in keep[start:start+32]]
            visual.append(enc.images(torch.tensor(np.stack([x['rgb'] for x in batch])))['patch'].cpu())
            states.extend(x['qg_actual'] for x in batch);actions.extend(x['action'] for x in batch);masks.extend(x['action_mask'] for x in batch)
        norm=p['contract']['normalization'];state=np.array(states);action=np.array(actions);mask=np.array(masks)
        state[:,:6]=(state[:,:6]-norm['state']['mean'])/norm['state']['std']
        action[:,:,:6]=(action[:,:,:6]-norm['action']['mean'])/norm['action']['std'];action[~mask]=0
        text=enc.texts([vm['language']]).cpu().expand(len(keep),-1).clone();assert before==enc.state_hashes()
        vxy,vvalid=aligned_xy(np.load(valpath/'evaluation/object.npy'),ts[keep],cfg['xy_max_age_s'])
        atomic_torch(valfile,dict(xy=torch.tensor((vxy-np.array(cfg['xy_center_m']))/cfg['xy_scale_m'],dtype=torch.float32),xy_mask=torch.tensor(vvalid),state=torch.tensor(state),action=torch.tensor(action),mask=torch.tensor(mask),visual=torch.cat(visual),text_features=text,contract=p['contract'],source_hashes=val_sources,clip_before=before,clip_after=enc.state_hashes(),scope='R5 one held-out position; development validation, not untouched final test'))
    v=torch.load(valfile,weights_only=True);assert v['source_hashes']==val_sources and v['contract']==p['contract']
    save(out/'prepared.json',dict(config=cfg,source_cache_sha256=digest,xy_sha256=sha(labels),validation_sha256=sha(valfile),object_truth_hashes=provenance,samples=len(xy),xy_valid=int(valid.sum()),validation_samples=len(v['state']),validation_scope=v['scope']))
    print('Prepared labels and R5 validation; no training cache duplicated',flush=True)
if __name__=='__main__':main()
