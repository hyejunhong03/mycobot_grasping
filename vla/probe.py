"""M1.5 evaluation contract and train-only linear probe; no ROS or policy inputs."""
import hashlib
from pathlib import Path
import cv2
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def grid(config):
    c = config['collection']
    rng = np.random.default_rng(c['split_seed'])
    families = [(x,y) for x in range(5) for y in range(4)]
    splits = {p:'train' for p in families}
    for qx in (0,1):
        for qy in (0,1):
            group = [p for p in families if int(p[0]>=2)==qx and int(p[1]>=2)==qy]
            perm = rng.permutation(len(group))
            splits[group[perm[0]]] = 'test'
            splits[group[perm[1]]] = 'validation'
    rows = []
    for ix,x in enumerate(np.linspace(*c['x_range_m'],10)):
        for iy,y in enumerate(np.linspace(*c['y_range_m'],8)):
            family=(ix//2,iy//2)
            rows.append(dict(position_id=f'p{ix:02d}_{iy:02d}',xy=[float(x),float(y)],
                             family=f'f{family[0]}_{family[1]}',split=splits[family],
                             region=f'x{int(ix>=5)}_y{int(iy>=4)}'))
    return rows


def square224(bgr):
    h,w=bgr.shape[:2]; side=max(h,w); top=(side-h)//2; left=(side-w)//2
    padded=cv2.copyMakeBorder(bgr,top,side-h-top,left,side-w-left,cv2.BORDER_CONSTANT,value=(0,0,0))
    return cv2.resize(padded,(224,224),interpolation=cv2.INTER_CUBIC)


def evaluate(prediction, truth, widths):
    p,t,w=np.asarray(prediction),np.asarray(truth),np.asarray(widths)
    if p.shape!=t.shape or p.ndim!=2 or p.shape[1]!=2 or len(p)==0 or w.shape!=(len(p),):
        raise ValueError('Invalid metric shape or empty evaluation set')
    if not all(np.isfinite(x).all() for x in (p,t,w)) or (w<=0).any():
        raise ValueError('Invalid prediction/ground truth/object width')
    error=p-t; mae=np.abs(error).mean(); distance=np.linalg.norm(error,axis=1); relative=distance/w
    return dict(n=len(p),pixel_mae=float(mae),pixel_mae_u=float(np.abs(error[:,0]).mean()),
                pixel_mae_v=float(np.abs(error[:,1]).mean()),mean_l2_pixel_error=float(distance.mean()),
                large_error_count=int((distance>15).sum()),large_error_fraction=float((distance>15).mean()),
                relative_error=dict(mean=float(relative.mean()),median=float(np.median(relative)),p95=float(np.percentile(relative,95))),
                grade='excellent' if mae<=5 else 'further_validation' if mae<=10 else 'improve_spatial_features',
                large_error_pass=bool((distance>15).mean()<=.05),invalid_prediction_count=0)


def fit_ridge(x,y,alpha):
    """Centered dual solve, equivalent to a linear head with unpenalized intercept."""
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    xm,ym=x.mean(axis=0),y.mean(axis=0); xc=x-xm
    dual=np.linalg.solve(xc@xc.T+alpha*np.eye(len(x)),y-ym)
    return dict(coef=xc.T@dual,x_mean=xm,y_mean=ym,alpha=np.array(alpha))


def predict(model,x):
    return (np.asarray(x,dtype=np.float64)-model['x_mean'])@model['coef']+model['y_mean']


def validate_splits(rows):
    for key in ('position_id','family','rgb_sha256'):
        membership={}
        for r in rows:
            membership.setdefault(r[key],set()).add(r['split'])
        if any(len(s)!=1 for s in membership.values()):
            raise ValueError('Split leakage: '+key)
    return 0
