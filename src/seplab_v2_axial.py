"""Scope the single-tensor einops pack fast path to one inference model."""
import math
import types
import torch


def patch_axial_pack(model, stats):
    """einops.pack([x]) concatenates even one tensor; reshape can preserve axial views."""
    original=model.forward
    if getattr(original,"_seplab_axial_pack",False):
        return False
    fn=getattr(original,"__func__",None)
    if fn is None or "pack" not in fn.__code__.co_names or "pack" not in fn.__globals__:
        return False
    pack_orig=fn.__globals__["pack"]

    def pack_single(tensors,pattern):
        tokens=pattern.split()
        if len(tensors)!=1 or tokens.count("*")!=1:
            return pack_orig(tensors,pattern)
        x=tensors[0]
        before=tokens.index("*")
        after=len(tokens)-before-1
        if x.ndim<before+after:
            return pack_orig(tensors,pattern)
        end=x.ndim-after
        middle=tuple(x.shape[before:end])
        shape=(*x.shape[:before],math.prod(middle),*x.shape[end:])
        stats["hip_axial_single_pack_view"]+=1
        return x.reshape(shape),[middle]

    # A private globals mapping changes only this bound forward function.
    # No installed module/global einops function is monkeypatched.
    scoped=dict(fn.__globals__)
    scoped["pack"]=pack_single
    cloned=types.FunctionType(fn.__code__,scoped,fn.__name__,fn.__defaults__,fn.__closure__)
    cloned.__kwdefaults__=fn.__kwdefaults__
    bound=types.MethodType(cloned,model)
    def forward(*args,**kwargs):
        raw=args[0] if args else kwargs.get("raw_audio")
        if (model.training or torch.is_grad_enabled() or not isinstance(raw,torch.Tensor)
                or not raw.is_cuda or raw.requires_grad):
            return original(*args,**kwargs)
        return bound(*args,**kwargs)
    forward._seplab_axial_pack=True
    forward._orig_forward=original
    model.forward=forward
    return True
