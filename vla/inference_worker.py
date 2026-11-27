"""Single-flight CLIP-ACT inference in a spawned process, independent of ROS/GIL.

Inputs are already square-padded RGB uint8 and normalized measured q/g. No object
truth or Teacher action enters this worker. Weights and model operations are unchanged.
"""
import multiprocessing as mp
import time


def live_rgb_view(chw):
    import numpy as np
    return np.ascontiguousarray(chw.transpose(1,2,0)).transpose(2,0,1)


def save_input_rgb(chw,path):
    """Save the exact uint8 policy input; independent raw ROS subscriptions may differ."""
    import cv2,hashlib
    from pathlib import Path
    ok,png=cv2.imencode('.png',cv2.cvtColor(chw.transpose(1,2,0),cv2.COLOR_RGB2BGR))
    if not ok:raise RuntimeError('Policy input PNG encoding failed')
    data=png.tobytes();target=Path(path);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _serve(connection,checkpoint,clip_config,language,device):
    try:
        import numpy as np
        import torch
        from vla.checkpoint import load
        from vla.models.clip_encoder import FrozenCLIP
        torch.set_num_threads(2)
        model,ck=load(checkpoint,device=device);encoder=FrozenCLIP(clip_config).to(device);mode=ck['visual_mode'];norm=ck['contract']['normalization']['action']
        with torch.inference_mode():
            text=encoder.texts([language]);dummy=encoder.images(torch.zeros(1,3,224,224,dtype=torch.uint8))[mode];model.predict(dummy,text,torch.zeros(1,7,device=device))
        before=encoder.state_hashes();connection.send(dict(ready=True,clip_before=before))
        while True:
            request=connection.recv()
            if request['command']=='close':
                after=encoder.state_hashes();connection.send(dict(closed=True,clip_after=after,clip_changed=before!=after));break
            started=time.monotonic()
            image_hash=save_input_rgb(request['rgb'],request['image_path']) if request.get('image_path') else None
            with torch.inference_mode():
                # Pipe pickling makes CHW contiguous. Restore the original RGB HWC-backed
                # view so cuDNN uses the same layout/kernels as the existing live path.
                rgb=live_rgb_view(request['rgb'])
                features=encoder.images(torch.from_numpy(rgb[None]))[mode]
                pred=model.predict(features,text,torch.tensor(request['state'],dtype=torch.float32,device=device))[0].cpu().numpy()
            pred[:,:6]=pred[:,:6]*np.array(norm['std'])+np.array(norm['mean'])
            connection.send(dict(id=request['id'],prediction=pred,compute_wall_s=time.monotonic()-started,image_sha256=image_hash))
    except BaseException as exc:
        try:connection.send(dict(error=repr(exc)))
        except (BrokenPipeError,EOFError,OSError):pass
    finally:connection.close()


class Request:
    def __init__(self,worker,index):self.worker=worker;self.index=index;self.reply=None
    def done(self):
        try:
            if self.reply is None and self.worker.connection.poll():self.reply=self.worker.connection.recv()
        except (EOFError,OSError) as exc:self.reply=dict(error='worker transport closed: '+repr(exc))
        return self.reply is not None
    def result(self):
        if not self.done():raise RuntimeError('Inference not complete')
        self.worker.pending=None
        if 'error' in self.reply:raise RuntimeError('Inference worker: '+self.reply['error'])
        if self.reply.get('id')!=self.index:raise RuntimeError('Inference response identity mismatch')
        return self.reply['prediction']


class PolicyWorker:
    def __init__(self,checkpoint,clip_config,language,device='cuda'):
        ctx=mp.get_context('spawn');self.connection,child=ctx.Pipe();self.pending=None;self.index=0;self.after=None;self.closed=False
        self.process=ctx.Process(target=_serve,args=(child,str(checkpoint),clip_config,language,device),daemon=True);self.process.start();child.close()
        if not self.connection.poll(60):self.process.terminate();self.process.join(5);raise RuntimeError('Inference worker startup timeout')
        reply=self.connection.recv()
        if not reply.get('ready'):self.process.join(5);raise RuntimeError('Inference worker startup: '+str(reply))
        self.before=reply['clip_before']
    def submit(self,rgb,state,image_path=None):
        if self.pending is not None:raise RuntimeError('Only one inference request may be in flight')
        request=Request(self,self.index);self.index+=1;self.pending=request
        try:self.connection.send(dict(command='predict',id=request.index,rgb=rgb,state=state,image_path=str(image_path) if image_path else None))
        except (EOFError,OSError) as exc:request.reply=dict(error='worker send failed: '+repr(exc))
        return request
    def discard_pending(self,timeout=2):
        if self.pending is not None:
            if not self.pending.done() and not self.connection.poll(timeout):raise RuntimeError('Inference worker did not finish after cancellation')
            self.pending.result()
    def close(self):
        if self.closed:return
        try:
            self.discard_pending();self.connection.send(dict(command='close'))
            if not self.connection.poll(10):raise RuntimeError('Inference worker close timeout')
            reply=self.connection.recv()
            if not reply.get('closed') or reply.get('clip_changed'):raise RuntimeError('Inference worker integrity: '+str(reply))
            self.after=reply['clip_after']
        finally:
            self.process.join(2)
            if self.process.is_alive():self.process.terminate();self.process.join(3)
            self.connection.close();self.closed=True
