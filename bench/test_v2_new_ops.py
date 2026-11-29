#!/usr/bin/env python3
import os
"""Focused new API parity and axial/projection boundary checks."""
import json
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent.parent
def _inject_upstream_paths(repo_root: Path) -> None:
    import os as _os
    sys.path.insert(0, str(repo_root / "src"))
    for _ek, _sub, _fb in (
        ("POPE_ROOT", "src/PoPE-pytorch", "DevSpace/sep-lab/src/PoPE-pytorch"),
        ("MSST_ROOT", "src/msst-main", "DevSpace/sep-lab/src/msst-main"),
    ):
        _raw = _os.environ.get(_ek, "").strip()
        _cs = [Path(_raw).expanduser()] if _raw else [repo_root / _sub, Path.home() / _fb]
        for _c in _cs:
            if _c.is_dir():
                sys.path.insert(0, str(_c.resolve()))
                break

_inject_upstream_paths(ROOT)
import seplab_rdna2_ops as s
from models.bs_roformer.bs_roformer import Transformer
from rotary_embedding_torch import RotaryEmbedding
from PoPE_pytorch import PoPE
import copy
torch.manual_seed(123)
ext=s.load_hip_ext()
ct=s.load_hip_ext(prefer_ctypes=True)
results={"binding":type(ext).__name__,"dimensions":{},"packed":{}}
with torch.inference_mode():
    for D in (192,256,384,512):
        x=torch.randn(17,13,D,device="cuda",dtype=torch.float16).transpose(0,1)
        g=torch.randn(D,device="cuda",dtype=torch.float32)
        ref=ext.l2norm_scale_fp16(x.contiguous(),g)
        a=ext.l2norm_strided_fp16(x,g)
        b=ct.l2norm_strided_fp16(x,g)
        assert torch.equal(a,b)
        error=float(torch.linalg.vector_norm((a-ref).float())/torch.linalg.vector_norm(ref.float()))
        assert error<1e-4,error
        results["dimensions"][D]={"ctypes_bitwise_equal":True,"axial_nrmse":error}
    for H in (1,4,8):
        B,N=2,67
        C=((193*H+63)//64)*64
        x=torch.randn(B,N,C,device="cuda",dtype=torch.float16)
        qkv=x[:,:,:192*H].contiguous()
        gates=x[:,:,192*H:193*H].contiguous()
        phase=torch.randn(N,64,device="cuda")
        cos,sin=phase.cos(),phase.sin()
        ar=ext.qkvg_rope(x,cos,sin,H,64)
        br=ct.qkvg_rope(x,cos,sin,H,64)
        rr=ext.qkv_rope_split_d64(qkv,cos,sin,H,64)
        assert all(torch.equal(a,b) for a,b in zip(ar,br))
        assert all(torch.equal(a,b) for a,b in zip(ar[:3],rr))
        assert torch.equal(ar[3],gates)
        kphase=torch.randn(H,N,64,device="cuda")
        kc,ks=kphase.cos(),kphase.sin()
        ap=ext.qkvg_pope(x,cos,sin,kc,ks,H)
        bp=ct.qkvg_pope(x,cos,sin,kc,ks,H)
        rp=ext.qkv_pope_split_d64_to_d128(qkv,cos,sin,kc,ks,H)
        assert all(torch.equal(a,b) for a,b in zip(ap,bp))
        assert all(torch.equal(a,b) for a,b in zip(ap[:3],rp))
        assert torch.equal(ap[3],gates)
        results["packed"][H]={"rope_identical":True,"pope_identical":True,"ctypes_identical":True}
    for positional in ("rope","pope"):
        result_key="transformer_cpp_ctypes" if positional=="rope" else "transformer_pope_cpp_ctypes"
        dispatch_key="hip_d64_flash_multi" if positional=="rope" else "hip_pope_flash_multi"
        results[result_key]={}
        for D in (192,256,384,512):
            embed={"rotary_embed":RotaryEmbedding(64)} if positional=="rope" else {"pope_embed":PoPE(dim=64,heads=8)}
            ma=Transformer(dim=D,depth=1,heads=8,dim_head=64,**embed).eval().cuda()
            mb=copy.deepcopy(ma)
            s._EXT=ext
            s.install_seplab_hip(ma)
            s._EXT=ct
            s.install_seplab_hip(mb)
            z=torch.randn((2,67,D),device="cuda",dtype=torch.float16)
            before=s.STATS[dispatch_key]
            with torch.amp.autocast("cuda",dtype=torch.float16):
                ya,yb=ma(z),mb(z)
            dispatch_calls=s.STATS[dispatch_key]-before
            assert dispatch_calls==2,(positional,D,dispatch_calls)
            assert torch.equal(ya,yb),(positional,D)
            assert torch.isfinite(ya).all()
            results[result_key][D]={"bitwise_equal":True,"finite":True,
                                    "hip_dispatch":dispatch_key,"hip_dispatch_calls":dispatch_calls}
            del ma,mb
    s._EXT=ext
    for api in (ext,ct):
        alias_x=torch.zeros((2,256),device="cuda",dtype=torch.float16)
        alias_bias=alias_x.reshape(-1).view(torch.float32)
        try:
            api.bias_gelu_fp16(alias_x,alias_bias,False,True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("in-place bias alias accepted")
        bad=torch.empty((2,3,193),device="cuda",dtype=torch.float16)
        try:
            api.qkvg_rope(bad,cos,sin,1,64)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid packed row alignment accepted")
        try:
            api.l2norm_strided_fp16(torch.empty((2,3,190),device="cuda",dtype=torch.float16),torch.ones(190,device="cuda"))
        except RuntimeError:
            pass
        else:
            raise AssertionError("unsupported norm dimension accepted")
        # Odd stride, misaligned pointer, and N=0 rejection checks (Opus P2)
        odd_base=torch.zeros((2*257+10,),device="cuda",dtype=torch.float16)
        odd_view=torch.as_strided(odd_base,(2,1,256),(257,257,1))
        for bad_t in (odd_view, torch.empty((2,0,256),device="cuda",dtype=torch.float16)):
            try:
                api.l2norm_strided_fp16(bad_t,torch.ones(256,device="cuda",dtype=torch.float32))
            except RuntimeError:
                pass
            else:
                raise AssertionError("odd stride or N=0 accepted by l2norm_strided_fp16")
    # Patched RMSNorm N=0 & FFN odd-width / BF16 autocast safe fallback checks (Sol P1-7 & Opus P2)
    from models.bs_roformer.bs_roformer import RMSNorm, FeedForward
    rn=RMSNorm(256).eval().cuda()
    s._patch_rmsnorm(rn,ext)
    empty_ax=torch.empty((2,0,256),device="cuda",dtype=torch.float16).transpose(0,1)[:,:0,:]
    assert rn(empty_ax).numel()==0
    odd_ff=FeedForward(dim=256,mult=1.00390625).eval().cuda() # hidden=257 (odd!)
    assert s.patch_ffn(odd_ff,ext,s) is False
    even_ff=FeedForward(dim=256,mult=4).eval().cuda()
    assert s.patch_ffn(even_ff,ext,s) is True
    x_fp16=torch.randn((2,8,256),device="cuda",dtype=torch.float16)
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        out_bf16=even_ff(x_fp16)
    assert out_bf16.dtype==torch.bfloat16
results["invalid_contracts_rejected"]=True
results["pass"]=True
(ROOT/"results"/"v2_new_ops_verification.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
