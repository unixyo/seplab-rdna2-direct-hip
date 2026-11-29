#!/usr/bin/env python3
"""Unified MSST / PolarFormer RDNA2 Runner (sep-lab v1).

Supports both standard BS-Roformer (deeffect, karaoke_fb) and PolarFormer / PoPE (BS-PF-SV_V2)
via local `src/msst-main`, with 1-env rollback:
  - SEP_BACKEND=hip     (default): Wave32 Direct HIP FlashAttention + Fused QKV/RoPE/PoPE/Gate/RMSNorm + 62-band batching
  - SEP_BACKEND=triton           : Legacy Triton FlashAttention (Roformer) / Upstream Triton PoPE
  - SEP_BACKEND=sdpa             : Exact PyTorch math SDPA / non-fused FP32 PoPE reference
"""
from __future__ import annotations

import atexit
import collections
import os
from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR / "src"))
for _env_key, _rel_sub, _fb_sub in (
    ("POPE_ROOT", "src/PoPE-pytorch", "DevSpace/sep-lab/src/PoPE-pytorch"),
    ("MSST_ROOT", "src/msst-main", "DevSpace/sep-lab/src/msst-main"),
):
    _cand_raw = os.environ.get(_env_key, "").strip()
    _cands = [Path(_cand_raw).expanduser()] if _cand_raw else [REPO_DIR / _rel_sub, Path.home() / _fb_sub]
    for _c in _cands:
        if _c.is_dir():
            sys.path.insert(0, str(_c.resolve()))
            break

os.environ.setdefault("MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1", "0")
os.environ.setdefault("MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", str(REPO_DIR / "miopen" / "db"))
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(REPO_DIR / "miopen" / "cache"))
os.environ.setdefault("HSA_DISABLE_COREDUMP_ON_EXCEPTION", "1")

BACKEND = os.environ.get("SEP_BACKEND", "").strip().lower()
if not BACKEND:
    BACKEND = "sdpa" if os.environ.get("MSST_RDNA2_FLASH", "1") == "0" else "hip"
if BACKEND not in ("hip", "triton", "sdpa"):
    raise ValueError(f"Unsupported SEP_BACKEND={BACKEND!r}; expected one of 'hip', 'triton', or 'sdpa'.")

FORCE_CPU_REQUESTED = "--force_cpu" in sys.argv[1:]

if BACKEND == "triton":
    os.environ.setdefault("FLASH_ATTENTION_TRITON_AMD_ENABLE", "TRUE")
    triton_fa_root = os.environ.get("TRITON_FA_ROOT", str(Path.home() / "DevSpace" / "rdna2-fa-lab01" / "src" / "flash-attention"))
    if Path(triton_fa_root).is_dir():
        sys.path.insert(0, triton_fa_root)

import torch
import torch.nn.functional as F
from models.bs_roformer import attend as msst_attend
from models.bs_roformer import bs_roformer as bsr_mod
from PoPE_pytorch.pope import apply_pope_to_qk
import utils.settings as msst_settings

stats = collections.Counter()


def _chunked_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, bh_chunk: int = 64) -> torch.Tensor:
    B, H, N, Dq = q.shape
    Dv = v.shape[-1]
    qf, kf, vf = q.reshape(B * H, 1, N, Dq), k.reshape(B * H, 1, k.shape[2], Dq), v.reshape(B * H, 1, v.shape[2], Dv)
    outs = [F.scaled_dot_product_attention(qf[s:s + bh_chunk], kf[s:s + bh_chunk], vf[s:s + bh_chunk], scale=scale)
            for s in range(0, B * H, bh_chunk)]
    out = torch.cat(outs, dim=0)
    if out.shape[-1] != Dv:
        out = out[..., :Dv]
    return out.reshape(B, H, N, Dv)


if BACKEND == "hip" and not FORCE_CPU_REQUESTED and torch.cuda.is_available():
    import seplab_rdna2_ops as sops
    _orig_get_model = msst_settings.get_model_from_config

    def _patched_get_model_from_config(model_type, config_path):
        model, config = _orig_get_model(model_type, config_path)
        if model_type == "bs_roformer":
            batch_bands = os.environ.get("SEP_BATCH_BANDS", "1") != "0"
            d64_mode = int(os.environ.get("SEP_D64_LONG_MODE", "0"))
            info = sops.install_seplab_hip(model, d64_long_mode=d64_mode, batch_bands=batch_bands)
            use_pope = bool(getattr(config.model, "use_pope", False))
            old_bs = int(config.inference.batch_size)
            new_bs = sops.recommended_batch_size(old_bs, use_pope=use_pope)
            config.inference.batch_size = new_bs
            print(f"[seplab-hip] backend=hip tier={info['tier_info']['effective_tier']} batch_size={old_bs}->{new_bs} patched={info}", flush=True)
        return model, config

    msst_settings.get_model_from_config = _patched_get_model_from_config
    atexit.register(lambda: print(f"[seplab-hip] kernel calls {dict(sops.STATS)}", flush=True))

elif BACKEND == "triton":
    from flash_attn import flash_attn_func

    def _triton_fa(self, q, k, v):
        drop = self.dropout if self.training else 0.0
        if q.is_cuda and q.dtype == torch.float16 and q.shape[-1] <= 128 and drop == 0.0:
            q_in = q * (self.scale / (q.shape[-1] ** -0.5)) if self.scale is not None else q
            stats["triton_flash"] += 1
            return flash_attn_func(q_in.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
        sc = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)
        stats["triton_fallback_sdpa"] += 1
        return _chunked_sdpa(q, k, v, scale=sc)

    msst_attend.Attend.flash_attn = _triton_fa
    atexit.register(lambda: print(f"[seplab-triton] attention calls {dict(stats)}", flush=True))

else:
    def _sdpa_fa(self, q, k, v):
        sc = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)
        stats["sdpa"] += 1
        return _chunked_sdpa(q, k, v, scale=sc)

    def _pope_sdpa(q, k, v, pos_emb=None, softmax_scale=None, **kw):
        sc = softmax_scale if softmax_scale is not None else (q.shape[-1] ** -0.5)
        stats["pope_fp32_sdpa"] += 1
        qp, kp = apply_pope_to_qk(pos_emb, q, k, to_magnitude=F.softplus)
        return _chunked_sdpa(qp, kp, v.to(qp.dtype), scale=sc).to(v.dtype)

    msst_attend.Attend.flash_attn = _sdpa_fa
    bsr_mod.flash_attn_with_pope = _pope_sdpa
    atexit.register(lambda: print(f"[seplab-sdpa] attention calls {dict(stats)}", flush=True))


if __name__ == "__main__":
    import inference as msst_inference

    argv = sys.argv[1:]
    if argv and argv[0] == "inference":
        argv = argv[1:]
    if "--disable_detailed_pbar" not in argv:
        argv.append("--disable_detailed_pbar")
    sys.argv = [sys.argv[0]] + argv
    msst_inference.proc_folder(None)
