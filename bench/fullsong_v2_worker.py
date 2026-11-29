#!/usr/bin/env python3
"""One isolated trained-checkpoint leg, with pre-sanitization finite evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ap=argparse.ArgumentParser()
ap.add_argument("--root",required=True)
ap.add_argument("--config",required=True)
ap.add_argument("--checkpoint",required=True)
ap.add_argument("--output",required=True)
ap.add_argument("--backend",choices=("hip","reference"),default="hip")
ap.add_argument("--seconds",type=float,default=0)
args=ap.parse_args()
requested_flags={k:v for k,v in sorted(os.environ.items()) if k.startswith(("SEPLAB_","PYTORCH_TUNABLEOP_","SEP_RDNA2_"))}
root=Path(args.root).resolve()
out=Path(args.output).resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(root/"src"),str(root/"src"/"msst-main"),str(root/"src"/"PoPE-pytorch")]

import librosa
import numpy as np
import torch
import torch.nn.functional as F
import seplab_rdna2_ops as sops
from utils.settings import get_model_from_config
from utils.model_utils import demix,prefer_target_instrument,strip_compile_prefix
from models.bs_roformer import attend as attend_mod
from models.bs_roformer import bs_roformer as bsr_mod
from PoPE_pytorch.pope import apply_pope_to_qk

assert Path(sops.__file__).resolve().is_relative_to(root), sops.__file__
torch.manual_seed(20261129)
dev=torch.device("cuda:0")
mix30,sr=librosa.load(str(root/"data"/"in_ex"/"mix_120_150.wav"),sr=44100,mono=False)
mix,sr=librosa.load(str(root/"data"/os.environ.get("SEPLAB_FULLSONG_WAV_NAME", "test_song_226s_44k.wav")),sr=44100,mono=False)
if args.seconds:
    mix=mix[:,:int(args.seconds*sr)]
m,cfg=get_model_from_config("bs_roformer",str(root/args.config))
ck=torch.load(str(root/args.checkpoint),map_location="cpu",weights_only=False)
for k in ("state","state_dict","model_state_dict"):
    if isinstance(ck,dict) and k in ck:
        ck=ck[k]
m.load_state_dict(strip_compile_prefix(ck))
del ck
m.eval().to(dev)
module_objects=[sys.modules[get_model_from_config.__module__],sys.modules[demix.__module__],
    sys.modules[m.__class__.__module__],sys.modules[apply_pope_to_qk.__module__],attend_mod,bsr_mod]
module_sources={mod.__name__:Path(mod.__file__).resolve() for mod in module_objects}
assert all(p.is_relative_to(root) for p in module_sources.values()),module_sources
if hasattr(m,"use_torch_checkpoint"):
    m.use_torch_checkpoint=False

def sdpa(q,k,v,scale):
    B,H,N,D=q.shape
    dv=v.shape[-1]
    q=q.reshape(B*H,1,N,D)
    k=k.reshape(B*H,1,k.shape[-2],D)
    v=v.reshape(B*H,1,v.shape[-2],dv)
    ys=[F.scaled_dot_product_attention(q[a:a+48],k[a:a+48],v[a:a+48],scale=scale) for a in range(0,B*H,48)]
    return torch.cat(ys).reshape(B,H,N,dv)

patch=None
if args.backend=="hip":
    patch=sops.install_seplab_hip(m,d64_long_mode=0,batch_bands=True,disable_checkpoint=True)
else:
    def flash_ref(self,q,k,v):
        return sdpa(q,k,v,self.scale if self.scale is not None else q.shape[-1]**-0.5)
    def pope_ref(q,k,v,pos_emb=None,softmax_scale=None,**kw):
        qp,kp=apply_pope_to_qk(pos_emb,q,k,to_magnitude=F.softplus)
        return sdpa(qp,kp,v.to(qp.dtype),softmax_scale if softmax_scale is not None else q.shape[-1]**-0.5).to(v.dtype)
    attend_mod.Attend.flash_attn=flash_ref
    bsr_mod.flash_attn_with_pope=pope_ref

inst=prefer_target_instrument(cfg)[0]
with torch.inference_mode():
    _=demix(cfg,m,mix30,dev,model_type="bs_roformer",pbar=False)[inst]
del _
torch.cuda.synchronize()
torch.cuda.empty_cache()
acc=torch.zeros((),device=dev,dtype=torch.int64)
calls=[0]
def finite(obj):
    if isinstance(obj,torch.Tensor):
        acc.add_((~torch.isfinite(obj)).sum())
    elif isinstance(obj,(tuple,list)):
        for x in obj: finite(x)
    elif isinstance(obj,dict):
        for x in obj.values(): finite(x)
def hook(mod,inp,y):
    calls[0]+=1
    finite(y)
h=m.register_forward_hook(hook)
stats_before=dict(sops.STATS)
torch.cuda.reset_peak_memory_stats(dev)
torch.cuda.synchronize()
t0=time.perf_counter()
with torch.inference_mode():
    y=demix(cfg,m,mix,dev,model_type="bs_roformer",pbar=False)[inst]
torch.cuda.synchronize()
elapsed=time.perf_counter()-t0
peak=torch.cuda.max_memory_allocated(dev)/(1024**2)
h.remove()
raw_nf=int(acc.item())
assert calls[0]>0 and raw_nf==0,(calls,raw_nf)
assert np.isfinite(y).all()
np.save(out/"waveform.npy",y)
stats={k:v-stats_before.get(k,0) for k,v in sops.STATS.items()}
if args.backend=="hip":
    assert sum(v for k,v in stats.items() if "flash_multi" in k)>0,stats
meta={
    "root":str(root),"pid":os.getpid(),"backend":args.backend,"sec":elapsed,
    "execution_flags":requested_flags,
    "effective_flags":{k:v for k,v in sorted(os.environ.items()) if k.startswith(("SEPLAB_","PYTORCH_TUNABLEOP_","SEP_RDNA2_"))},
    "imported_sources":{name:{"path":str(p),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for name,p in module_sources.items()},
    "config_sha256":hashlib.sha256((root/args.config).read_bytes()).hexdigest(),
    "checkpoint_sha256":hashlib.sha256((root/args.checkpoint).read_bytes()).hexdigest(),
    "peak_vram_mib":peak,"raw_nonfinite":raw_nf,"raw_forward_calls":calls[0],
    "duration_sec":mix.shape[-1]/sr,"sample_rate":sr,"waveform_sha256":hashlib.sha256(y.tobytes()).hexdigest(),
    "batch_size":int(cfg.inference.batch_size),"patch_info":patch,"dispatch_counts":stats,
    "source_sha256":hashlib.sha256(Path(sops.__file__).read_bytes()).hexdigest(),
    "source_bundle_sha256":{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(set(root.glob("src/seplab*.py")) | set(root.glob("hip/*.hip")) | set(root.glob("hip/*.cpp")) | set(root.glob("hip/*.inc")) | set(root.glob("hip/tuning/*.csv")))},
    "library_sha256":hashlib.sha256((root/"hip"/"librdna2_seplab.so").read_bytes()).hexdigest(),
}
(out/"metadata.json").write_text(json.dumps(meta,indent=2))
print(json.dumps(meta),flush=True)
