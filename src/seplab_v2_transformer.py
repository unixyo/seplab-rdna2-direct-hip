"""Inference-only projection/residual fusion with explicit ablation switches."""
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

_TUNABLE_READY = set()


def packed_projection(attn, x, sops):
    """Cache [Q;K;V;gates;zero pad] for one aligned rocBLAS GEMM."""
    H = int(attn.heads)
    C0 = 3 * H * 64
    alignment = int(os.environ.get("SEPLAB_QKVG_ALIGN", "64"))
    if alignment not in (8,16,32,64,128):
        raise ValueError("SEPLAB_QKVG_ALIGN must be 8,16,32,64,128")
    C = ((C0+H+alignment-1)//alignment)*alignment
    sig = (x.device.index, sops._module_params_sig(attn.to_qkv), sops._module_params_sig(attn.to_gates), C)
    cached = getattr(attn, "_seplab_qkvg_cache", None)
    if cached is None or cached[0] != sig:
        w = torch.zeros((C,x.shape[-1]),device=x.device,dtype=torch.float16)
        b = torch.zeros(C,device=x.device,dtype=torch.float16)
        w[:C0].copy_(attn.to_qkv.weight.detach())
        w[C0:C0+H].copy_(attn.to_gates.weight.detach())
        if attn.to_qkv.bias is not None:
            b[:C0].copy_(attn.to_qkv.bias.detach())
        if attn.to_gates.bias is not None:
            b[C0:C0+H].copy_(attn.to_gates.bias.detach())
        cached = (sig,w,b)
        attn._seplab_qkvg_cache = cached
    with torch.amp.autocast("cuda",enabled=False):
        y = F.linear(x.to(torch.float16).reshape(-1,x.shape[-1]),cached[1],cached[2])
    sops.STATS["hip_qkvg_single_gemm"] += 1
    return y.view(*x.shape[:-1],C)


def project_attention(attn, out, residual):
    linear = attn.to_out[0] if isinstance(attn.to_out,nn.Sequential) else attn.to_out
    if (residual is not None and os.environ.get("SEPLAB_ATTN_ADDMM","1")=="1"
            and residual.dtype==out.dtype==torch.float16 and linear.bias is None):
        with torch.amp.autocast("cuda",enabled=False):
            w_sig = (int(linear.weight.data_ptr()), 0 if linear.weight.is_inference() else int(linear.weight._version), linear.weight.dtype)
            cache = getattr(attn, "_seplab_out_weight_cache", None)
            if cache is None or cache[0] != w_sig:
                cache = (w_sig, linear.weight.detach().to(dtype=out.dtype))
                attn._seplab_out_weight_cache = cache
            w = cache[1]
            return torch.addmm(residual.reshape(-1,residual.shape[-1]),
                               out.reshape(-1,out.shape[-1]),w.t()).view_as(residual)
    if not torch.is_autocast_enabled() and out.dtype!=linear.weight.dtype:
        out = out.to(linear.weight.dtype)
    y = attn.to_out(out)
    return y if residual is None else y + residual


def patch_ffn(mod,ext,sops):
    if getattr(mod.forward,"_seplab_v2_patched",False):
        return False
    net = getattr(mod,"net",None)
    if (not isinstance(net,nn.Sequential) or len(net)!=6 or not isinstance(net[1],nn.Linear)
            or not isinstance(net[2],nn.GELU) or net[2].approximate!="none"
            or not isinstance(net[4],nn.Linear) or net[1].in_features not in (192,256,384,512)
            or net[1].out_features<=0 or net[1].out_features%2!=0 or net[1].out_features>2147483647):
        return False
    orig = mod.forward

    def run(x,residual=None):
        # D384 random-init deep models retain the native biased FFN rounding.
        # Avoiding the extra FFN cache also lowers the measured six-stem peak.
        default_mode = "original" if net[1].in_features == 384 else "fused"
        mode = os.environ.get("SEPLAB_FFN_MODE",default_mode)
        autocast_on = torch.is_autocast_enabled()
        amp_fp16 = autocast_on and torch.get_autocast_gpu_dtype()==torch.float16
        non_amp_fp16 = (not autocast_on) and x.dtype==torch.float16
        if (mode=="original" or mod.training or torch.is_grad_enabled() or x.requires_grad
                or not x.is_cuda or x.device!=net[1].weight.device or not (amp_fp16 or non_amp_fp16)):
            y=orig(x)
            return y if residual is None else y+residual
        sig=(x.device.index,sops._module_params_sig(mod))
        cached=getattr(mod,"_seplab_ffn_cache",None)
        if cached is None or cached[0]!=sig:
            w1=net[1].weight.detach().half()
            w2=net[4].weight.detach().half()
            b1=(net[1].bias.detach().half() if net[1].bias is not None else torch.zeros(w1.shape[0],device=x.device,dtype=torch.float16))
            b2=(net[4].bias.detach().half() if net[4].bias is not None else torch.zeros(w2.shape[0],device=x.device,dtype=torch.float16))
            cached=(sig,w1,w2,b1,b2,b1.float())
            mod._seplab_ffn_cache=cached
        _,w1,w2,b1,b2,b1f=cached
        xn=net[0](x).half().reshape(-1,x.shape[-1])
        with torch.amp.autocast("cuda",enabled=False):
            if mode=="fused":
                h=torch.mm(xn,w1.t())
                h=ext.bias_gelu_fp16(h,b1f,os.environ.get("SEPLAB_GELU_ROUND_BIAS","0")=="1",True)
                sops.STATS["hip_ffn_bias_gelu"]+=1
            elif mode=="linear":
                h=F.gelu(F.linear(xn,w1,b1))
            else:
                raise ValueError("SEPLAB_FFN_MODE must be original, fused or linear")
            if (residual is not None and residual.dtype==torch.float16
                    and os.environ.get("SEPLAB_FFN_ADDMM","0")=="1"):
                base=residual.reshape(-1,residual.shape[-1])+b2
                y=torch.addmm(base,h,w2.t()).view_as(residual)
                sops.STATS["hip_ffn_addmm_residual"]+=1
                return y
            y=F.linear(h,w2,b2).view(*x.shape[:-1],w2.shape[0])
        return y if residual is None else y+residual

    def forward(x):
        return run(x)
    forward._seplab_v2_patched=True
    forward._orig_forward=orig
    mod.forward=forward
    mod._seplab_residual_forward=run
    return True


def patch_transformer(mod):
    if getattr(mod.forward,"_seplab_v2_patched",False):
        return False
    layers=getattr(mod,"layers",None)
    if layers is None or not len(layers) or not all(len(pair)==2 for pair in layers):
        return False
    if not all(hasattr(a,"_seplab_residual_forward") and hasattr(f,"_seplab_residual_forward") for a,f in layers):
        return False
    orig=mod.forward
    def forward(x):
        if mod.training or torch.is_grad_enabled() or not x.is_cuda:
            return orig(x)
        for attn,ff in layers:
            x=attn._seplab_residual_forward(x,x)
            x=ff._seplab_residual_forward(x,x)
        return mod.norm(x)
    forward._seplab_v2_patched=True
    forward._orig_forward=orig
    mod.forward=forward
    return True


def maybe_enable_tunable(tier,repo):
    """Load measured offline rocBLAS results only on actual gfx1030/80-CU hardware.

    Library validators guard solution IDs across PyTorch/ROCm upgrades. An
    explicit environment override that could enable online tuning or file
    recording is respected by declining this optimization.
    """
    if os.environ.get("SEPLAB_TUNABLE","1")!="1" or tier.get("tier")!="flagship_80cu":
        return False
    if str(tier.get("gcn_arch","")).split(":")[0]!="gfx1030" or tier.get("physical_cus")!=80:
        return False
    # TunableOp environment values take precedence over its Python setters.
    if os.environ.get("PYTORCH_TUNABLEOP_ENABLED")=="0":
        return False
    for name in ("PYTORCH_TUNABLEOP_TUNING","PYTORCH_TUNABLEOP_RECORD_UNTUNED"):
        if os.environ.get(name,"0").strip().lower() not in ("","0","false"):
            return False
    if os.environ.get("PYTORCH_TUNABLEOP_FILENAME"):
        return False
    # Every newly encountered GEMM/batched-GEMM type registers its candidates,
    # even if its shape misses our table. gfx1030 has no hipBLASLt library here.
    # Honor explicit user choices by declining rather than overwriting them.
    if os.environ.get("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED") not in (None,"0"):
        return False
    if os.environ.get("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED") not in (None,"1"):
        return False
    idx=torch.cuda.current_device()
    prop=torch.cuda.get_device_properties(idx)
    arch=str(getattr(prop,"gcnArchName","")).split(":")[0]
    raw_cu=int(prop.multi_processor_count)
    physical_cus=raw_cu*2 if arch.startswith("gfx103") and raw_cu<=48 else raw_cu
    if arch!="gfx1030" or physical_cus!=80:
        return False
    root=Path(repo).resolve()
    path=root/"hip"/"tuning"/"gfx1030_80cu.csv"
    if not path.is_file():
        return False
    stat=path.stat()
    key=(idx,str(path),stat.st_mtime_ns,stat.st_size)
    try:
        import atexit
        import csv
        import tempfile
        import torch.cuda.tunable as tunable
    except Exception:
        return False
    if key in _TUNABLE_READY and tunable.is_enabled():
        return not tunable.tuning_is_enabled() and not tunable.record_untuned_is_enabled()
    prev_env = {
        "PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED": os.environ.get("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED"),
        "PYTORCH_TUNABLEOP_ROCBLAS_ENABLED": os.environ.get("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED"),
    }
    prev_enabled = tunable.is_enabled()
    prev_tuning = tunable.tuning_is_enabled()
    prev_record = tunable.record_untuned_is_enabled()

    def _restore_tunable_state():
        for k_env, v_env in prev_env.items():
            if v_env is None:
                os.environ.pop(k_env, None)
            else:
                os.environ[k_env] = v_env
        try:
            tunable.enable(prev_enabled)
            tunable.tuning_enable(prev_tuning)
            tunable.record_untuned_enable(prev_record)
        except Exception:
            pass

    try:
        with path.open(newline="") as f:
            rows=list(csv.reader(f))
        validators={r[1]:r[2] for r in rows if len(r)==3 and r[0]=="Validator"}
        current=dict(tunable.get_validators())
        entries=[r for r in rows if r and r[0]!="Validator"]
        if validators!=current or not entries:
            return False
        if not all(len(r)==4 and r[0].startswith("GemmTunableOp_Half_")
                   and r[2].startswith("Gemm_Rocblas_") for r in entries):
            return False
        os.environ.setdefault("PYTORCH_TUNABLEOP_HIPBLASLT_ENABLED","0")
        os.environ.setdefault("PYTORCH_TUNABLEOP_ROCBLAS_ENABLED","1")
        tunable.tuning_enable(False)
        tunable.record_untuned_enable(False)
        if tunable.tuning_is_enabled() or tunable.record_untuned_is_enabled():
            _restore_tunable_state()
            return False
        # Route any destructor I/O to a writable per-PID temp file cleaned up at exit,
        # so read-only studio installs work and zero stale CSVs ever accumulate.
        rt_csv = Path(tempfile.gettempdir()) / f"seplab_tunable_rt_{os.getuid()}_{os.getpid()}.csv"
        atexit.register(lambda p=rt_csv: p.unlink(missing_ok=True))
        tunable.set_filename(str(rt_csv),False)
        if not tunable.read_file(str(path)):
            _restore_tunable_state()
            return False
        tunable.enable(True)
        if not tunable.is_enabled():
            _restore_tunable_state()
            return False
    except (OSError,ValueError,RuntimeError):
        _restore_tunable_state()
        return False
    _TUNABLE_READY.add(key)
    return True
