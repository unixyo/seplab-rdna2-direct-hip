"""RDNA2 Universal + Flagship Direct HIP acceleration layer for sep-lab & Music Craft Vault.

Audit-hardened guarantees:
  - PyTorch-ABI-independent fallback via `ctypes` (`_CtypesSeplabExt` binding directly to `librdna2_seplab.so`
    `extern "C"` entrypoints), so ANY ROCm PyTorch venv (`rocm10`, `rocm6.4`, `.venv-vr`, `vault-mir-main`) runs
    our Wave32 HIP kernels cleanly without C++ `libtorch.so` symbol mismatches!
  - Safe under `torch.inference_mode()`, `torch.no_grad()`, partial `active_stem_ids=[0]`, misaligned views,
    `.half()` model conversion, and `audio-separator` `MDXCSeparator` regional `Module.compile()`.
  - Full-parameter cache signatures (`_module_params_sig`) invalidating on any parameter/bias/gamma mutation.
  - NaN-isolated zero-initialized padded `BandSplit` for `MelBandRoformer`.
"""
from __future__ import annotations

import collections
import ctypes
import importlib.util
import os
import sys
from pathlib import Path
import sysconfig
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from seplab_v2_transformer import packed_projection, project_attention, patch_ffn, patch_transformer, maybe_enable_tunable
from seplab_v2_masks import eval_me_stack_microbatched, patch_mel_roformer
from seplab_v2_axial import patch_axial_pack

REPO_DIR = Path(__file__).resolve().parent.parent
HIP_DIR = REPO_DIR / "hip"
SUPPORTED_RMSNORM_DIMS = (192, 256, 384, 512)

_EXT = None
_TIER_BY_DEV = {}
STATS = collections.Counter()


def _param_sig(t: torch.Tensor) -> Tuple[int, int, torch.dtype]:
    ver = 0 if t.is_inference() else int(t._version)
    return (int(t.data_ptr()), ver, t.dtype)


def _module_params_sig(mod: nn.Module) -> tuple:
    return tuple(_param_sig(p) for p in mod.parameters())


def _ensure_aligned_contig(t: torch.Tensor, align_bytes: int) -> torch.Tensor:
    tc = t if t.is_contiguous() else t.contiguous()
    if tc.numel() > 0 and align_bytes > 1 and (int(tc.data_ptr()) & (align_bytes - 1)) != 0:
        tc = tc.clone(memory_format=torch.contiguous_format)
    return tc


from seplab_v2_bindings import SeplabV2Ctypes


class _CtypesSeplabExt(SeplabV2Ctypes):
    """ABI-agnostic ctypes wrapper over pure-HIP `librdna2_seplab.so` for cross-venv PyTorch compatibility."""

    def __init__(self, lib: ctypes.CDLL):
        self._lib = lib
        self._init_v2(lib)
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cf = ctypes.c_float

        self._l2_fp16 = lib.seplab_l2norm_scale_fp16
        self._l2_fp16.argtypes = [vp, vp, vp, ci, ci, vp]
        self._l2_fp16.restype = ci

        self._l2_d256 = lib.seplab_l2norm_scale_d256_fp16
        self._l2_d256.argtypes = [vp, vp, vp, ci, vp]
        self._l2_d256.restype = ci

        self._qkv_rope = lib.seplab_qkv_rope_split_d64_fp16
        self._qkv_rope.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        self._qkv_rope.restype = ci

        self._qkv_pope = lib.seplab_qkv_pope_split_d64_to_d128_fp16
        self._qkv_pope.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        self._qkv_pope.restype = ci

        self._gate_tr = lib.seplab_attn_gate_transpose_d64_fp16
        self._gate_tr.argtypes = [vp, vp, vp, ci, ci, ci, vp]
        self._gate_tr.restype = ci

        self._flash_d64 = lib.seplab_flash_d64_fwd
        self._flash_d64.argtypes = [vp, vp, vp, vp, ci, ci, ci, cf, ci, vp]
        self._flash_d64.restype = ci

        self._flash_pope = lib.seplab_flash_pope_d128qk_d64v_fwd
        self._flash_pope.argtypes = [vp, vp, vp, vp, ci, ci, ci, cf, vp]
        self._flash_pope.restype = ci

    @staticmethod
    def _stream(t: torch.Tensor) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(torch.cuda.current_stream(t.device).cuda_stream))

    @staticmethod
    def _check(t: torch.Tensor, dev: torch.device, dtype: torch.dtype, align: int, name: str) -> None:
        if not t.is_cuda or t.device != dev or t.dtype != dtype or not t.is_contiguous():
            raise RuntimeError(f"{name}: invalid CUDA/device/dtype/contiguity contract")
        if t.numel() > 0 and align > 1 and (int(t.data_ptr()) & (align - 1)) != 0:
            raise RuntimeError(f"{name}: pointer is not {align}-byte aligned")

    def query_rdna2_tier(self, device_idx: int) -> dict:
        prop = torch.cuda.get_device_properties(device_idx)
        arch = str(getattr(prop, "gcnArchName", ""))
        supported = arch.startswith(("gfx1030", "gfx1031", "gfx1032"))
        raw_mp = int(prop.multi_processor_count)
        phys_cu = raw_mp * 2 if (arch.startswith("gfx103") and raw_mp <= 48) else raw_mp
        is_flagship = arch.startswith("gfx1030") and phys_cu >= 80
        return {
            "name": str(prop.name),
            "gcn_arch": arch,
            "supported_rdna2": supported,
            "raw_mp_count": raw_mp,
            "physical_cus": phys_cu,
            "vram_mib": int(prop.total_memory // (1024 * 1024)),
            "tier": "unsupported" if not supported else ("flagship_80cu" if is_flagship else "universal_gfx103x"),
            "binding": "ctypes_pure_hip",
        }

    def l2norm_scale_fp16(self, x: torch.Tensor, gamma_f32_scaled: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or int(x.shape[-1]) not in SUPPORTED_RMSNORM_DIMS:
            raise RuntimeError("Invalid D for l2norm_scale_fp16")
        D = int(x.shape[-1])
        req_align = 16 if D == 256 else 8
        self._check(x, x.device, torch.float16, req_align, "x")
        self._check(gamma_f32_scaled, x.device, torch.float32, req_align, "gamma")
        if gamma_f32_scaled.numel() != D:
            raise RuntimeError("gamma numel mismatch")
        M = x.numel() // D
        y = torch.empty_like(x)
        if M == 0:
            return y
        with torch.cuda.device(x.device):
            rc = self._l2_fp16(x.data_ptr(), gamma_f32_scaled.data_ptr(), y.data_ptr(), M, D, self._stream(x))
        if rc != 0:
            raise RuntimeError(f"seplab_l2norm_scale_fp16 failed: {rc}")
        return y

    def l2norm_scale_d256(self, x: torch.Tensor, gamma_f32_x16: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or int(x.shape[-1]) != 256:
            raise RuntimeError("Expected D=256")
        return self.l2norm_scale_fp16(x, gamma_f32_x16)

    def qkv_rope_split_d64(self, qkv: torch.Tensor, cos_f: torch.Tensor, sin_f: torch.Tensor, heads: int, rot_dim: int):
        if qkv.ndim != 3 or heads <= 0 or rot_dim < 0 or rot_dim > 64 or (rot_dim % 2 != 0):
            raise RuntimeError("Invalid qkv_rope_split_d64 args")
        dev = qkv.device
        self._check(qkv, dev, torch.float16, 16, "qkv")
        self._check(cos_f, dev, torch.float32, 16, "cos_f")
        self._check(sin_f, dev, torch.float32, 16, "sin_f")
        B, N, C = qkv.shape
        if B <= 0 or N <= 0 or C != 3 * heads * 64 or tuple(cos_f.shape) != (N, 64) or tuple(sin_f.shape) != (N, 64):
            raise RuntimeError("qkv_rope shape mismatch")
        q_o = torch.empty((B * heads, N, 64), device=dev, dtype=torch.float16)
        k_o = torch.empty((B * heads, N, 64), device=dev, dtype=torch.float16)
        v_o = torch.empty((B * heads, N, 64), device=dev, dtype=torch.float16)
        with torch.cuda.device(dev):
            rc = self._qkv_rope(qkv.data_ptr(), cos_f.data_ptr(), sin_f.data_ptr(), q_o.data_ptr(), k_o.data_ptr(), v_o.data_ptr(), B, N, heads, rot_dim, self._stream(qkv))
        if rc != 0:
            raise RuntimeError(f"seplab_qkv_rope_split_d64_fp16 failed: {rc}")
        return q_o, k_o, v_o

    def qkv_pope_split_d64_to_d128(self, qkv: torch.Tensor, q_cos: torch.Tensor, q_sin: torch.Tensor, k_cos: torch.Tensor, k_sin: torch.Tensor, heads: int):
        if qkv.ndim != 3 or heads <= 0:
            raise RuntimeError("Invalid qkv_pope args")
        dev = qkv.device
        self._check(qkv, dev, torch.float16, 8, "qkv")
        for nm, tb in (("q_cos", q_cos), ("q_sin", q_sin), ("k_cos", k_cos), ("k_sin", k_sin)):
            self._check(tb, dev, torch.float32, 16, nm)
        B, N, C = qkv.shape
        if B <= 0 or N <= 0 or C != 3 * heads * 64 or tuple(q_cos.shape) != (N, 64) or tuple(q_sin.shape) != (N, 64) or tuple(k_cos.shape) != (heads, N, 64) or tuple(k_sin.shape) != (heads, N, 64):
            raise RuntimeError("qkv_pope shape mismatch")
        qp = torch.empty((B * heads, N, 128), device=dev, dtype=torch.float16)
        kp = torch.empty((B * heads, N, 128), device=dev, dtype=torch.float16)
        vo = torch.empty((B * heads, N, 64), device=dev, dtype=torch.float16)
        with torch.cuda.device(dev):
            rc = self._qkv_pope(qkv.data_ptr(), q_cos.data_ptr(), q_sin.data_ptr(), k_cos.data_ptr(), k_sin.data_ptr(), qp.data_ptr(), kp.data_ptr(), vo.data_ptr(), B, N, heads, self._stream(qkv))
        if rc != 0:
            raise RuntimeError(f"seplab_qkv_pope_split_d64_to_d128_fp16 failed: {rc}")
        return qp, kp, vo

    def flash_d64(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sm_scale: float, mode: int) -> torch.Tensor:
        if q.ndim < 2 or k.ndim != q.ndim or v.ndim != q.ndim:
            raise RuntimeError("Q/K/V rank mismatch")
        dev = q.device
        for nm, tb in (("q", q), ("k", k), ("v", v)):
            self._check(tb, dev, torch.float16, 16, nm)
        if q.shape[:-2] != k.shape[:-2] or q.shape[:-2] != v.shape[:-2] or q.shape[-1] != 64 or k.shape[-1] != 64 or v.shape[-1] != 64:
            raise RuntimeError("flash_d64 shape mismatch")
        NQ, NK = int(q.shape[-2]), int(k.shape[-2])
        if NQ <= 0 or NK <= 0 or int(v.shape[-2]) != NK:
            raise RuntimeError("flash_d64 seq_len mismatch")
        BH = q.numel() // (NQ * 64)
        out = torch.empty((*q.shape[:-2], NQ, 64), device=dev, dtype=torch.float16)
        with torch.cuda.device(dev):
            rc = self._flash_d64(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), BH, NQ, NK, float(sm_scale), int(mode), self._stream(q))
        if rc != 0:
            raise RuntimeError(f"seplab_flash_d64_fwd failed: {rc}")
        return out

    def flash_pope_d128qk_d64v(self, qp: torch.Tensor, kp: torch.Tensor, v: torch.Tensor, sm_scale: float) -> torch.Tensor:
        if qp.ndim < 2 or kp.ndim != qp.ndim or v.ndim != qp.ndim:
            raise RuntimeError("PoPE rank mismatch")
        dev = qp.device
        for nm, tb in (("qp", qp), ("kp", kp), ("v", v)):
            self._check(tb, dev, torch.float16, 16, nm)
        if qp.shape[:-2] != kp.shape[:-2] or qp.shape[:-2] != v.shape[:-2] or qp.shape[-1] != 128 or kp.shape[-1] != 128 or v.shape[-1] != 64:
            raise RuntimeError("flash_pope shape mismatch")
        NQ, NK = int(qp.shape[-2]), int(kp.shape[-2])
        if NQ <= 0 or NK <= 0 or int(v.shape[-2]) != NK:
            raise RuntimeError("flash_pope seq_len mismatch")
        BH = qp.numel() // (NQ * 128)
        out = torch.empty((*qp.shape[:-2], NQ, 64), device=dev, dtype=torch.float16)
        with torch.cuda.device(dev):
            rc = self._flash_pope(qp.data_ptr(), kp.data_ptr(), v.data_ptr(), out.data_ptr(), BH, NQ, NK, float(sm_scale), self._stream(v))
        if rc != 0:
            raise RuntimeError(f"seplab_flash_pope_d128qk_d64v_fwd failed: {rc}")
        return out

    def attn_gate_transpose_d64(self, o_bhnd: torch.Tensor, gates_bnh: torch.Tensor) -> torch.Tensor:
        if gates_bnh.ndim != 3 or o_bhnd.ndim != 3 or int(o_bhnd.shape[-1]) != 64:
            raise RuntimeError("attn_gate rank mismatch")
        dev = o_bhnd.device
        self._check(o_bhnd, dev, torch.float16, 16, "o_bhnd")
        self._check(gates_bnh, dev, torch.float16, 2, "gates_bnh")
        B, N, H = (int(x) for x in gates_bnh.shape)
        if B <= 0 or N <= 0 or H <= 0 or tuple(o_bhnd.shape) != (B * H, N, 64):
            raise RuntimeError("attn_gate shape mismatch")
        out = torch.empty((B, N, H * 64), device=dev, dtype=torch.float16)
        with torch.cuda.device(dev):
            rc = self._gate_tr(o_bhnd.data_ptr(), gates_bnh.data_ptr(), out.data_ptr(), B, N, H, self._stream(o_bhnd))
        if rc != 0:
            raise RuntimeError(f"seplab_attn_gate_transpose_d64_fp16 failed: {rc}")
        return out


SEPLAB_EXPECTED_ABI_VERSION = 201
_LOGGED_CTYPES_FALLBACK = False


def load_hip_ext(prefer_ctypes: bool = False):
    global _EXT, _LOGGED_CTYPES_FALLBACK
    if _EXT is not None and not prefer_ctypes:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/HIP device is not available; use --force_cpu or SEP_BACKEND=sdpa.")

    lib_so = HIP_DIR / "librdna2_seplab.so"
    if not lib_so.is_file():
        raise FileNotFoundError(f"Missing {lib_so}; run `bash {HIP_DIR}/build.sh`.")
    hip_sources = [HIP_DIR / "rdna2_seplab.hip", *HIP_DIR.glob("seplab_v2_*.hip")]
    if any(lib_so.stat().st_mtime + 1e-3 < p.stat().st_mtime for p in hip_sources):
        raise RuntimeError(f"Stale {lib_so} (older than an included HIP source); run `bash {HIP_DIR}/build.sh`.")

    c_lib = ctypes.CDLL(str(lib_so), mode=ctypes.RTLD_GLOBAL)
    ct_ext = _CtypesSeplabExt(c_lib)
    if ct_ext.abi_version() != SEPLAB_EXPECTED_ABI_VERSION:
        raise RuntimeError(
            f"ABI version mismatch in {lib_so}: got {ct_ext.abi_version()}, expected {SEPLAB_EXPECTED_ABI_VERSION}"
        )
    if prefer_ctypes or os.environ.get("SEPLAB_FORCE_CTYPES", "0") == "1":
        return ct_ext

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    exact_so = HIP_DIR / f"seplab_hip_cpp{ext_suffix}"
    cpp_sources = [HIP_DIR / "seplab_hip_cpp.cpp", HIP_DIR / "seplab_v2_bindings.inc"]
    required_v2_syms = ("abi_version", "bias_gelu_fp16", "l2norm_strided_fp16", "qkvg_rope", "qkvg_pope", "mel_mask_csr_fp16")
    fallback_reason = "missing_or_stale_cpp_so"
    if exact_so.is_file() and all(exact_so.stat().st_mtime + 1e-3 >= p.stat().st_mtime for p in cpp_sources):
        try:
            spec = importlib.util.spec_from_file_location("seplab_hip_cpp", str(exact_so))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if all(hasattr(mod, sym) for sym in required_v2_syms) and int(mod.abi_version()) == SEPLAB_EXPECTED_ABI_VERSION:
                    _EXT = mod
                    return _EXT
                fallback_reason = "cpp_abi_or_symbol_mismatch"
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"

    if not _LOGGED_CTYPES_FALLBACK:
        _LOGGED_CTYPES_FALLBACK = True
        print(f"[seplab-hip] Note: using ABI-free ctypes pure-HIP backend ({fallback_reason})", file=sys.stderr, flush=True)
    _EXT = ct_ext
    return _EXT


def get_tier_info(device_idx: int | None = None) -> dict:
    ext = load_hip_ext()
    idx = torch.cuda.current_device() if device_idx is None else int(device_idx)
    if idx not in _TIER_BY_DEV:
        info = dict(ext.query_rdna2_tier(idx))
        override = os.environ.get("SEP_RDNA2_TIER", "auto").strip().lower()
        if override in ("flagship", "flagship_80cu") and info.get("supported_rdna2"):
            info["effective_tier"] = "flagship_80cu"
        elif override in ("universal", "universal_gfx103x") and info.get("supported_rdna2"):
            info["effective_tier"] = "universal_gfx103x"
        else:
            info["effective_tier"] = info["tier"]
        _TIER_BY_DEV[idx] = info
    return dict(_TIER_BY_DEV[idx])


def recommended_batch_size(cfg_batch_size: int, use_pope: bool = False) -> int:
    env_bs = os.environ.get("SEP_BATCH_SIZE", "").strip()
    if env_bs:
        return max(1, int(env_bs))
    return cfg_batch_size


def invalidate_seplab_caches(model: nn.Module) -> None:
    """Clear all cached FP32/FP16 weights, multi-stem buffers, and RoPE/PoPE trig tables."""
    for attr in ("_seplab_ms_me_cache", "_seplab_ms_me_slot", "_seplab_ms_call_token"):
        model.__dict__.pop(attr, None)
    for mod in model.modules():
        for attr in ("_seplab_gamma_cache", "_seplab_rope_cache", "_seplab_pope_cache", "_seplab_bucket_cache", "_seplab_me_cache", "_seplab_qkvg_cache", "_seplab_ffn_cache", "_seplab_mel_csr_cache", "_seplab_out_weight_cache"):
            mod.__dict__.pop(attr, None)


def _patch_rmsnorm(mod: nn.Module, ext) -> bool:
    orig_forward = mod.forward
    if getattr(orig_forward, "_seplab_hip_patched", False):
        return False
    dim = int(mod.gamma.numel())
    if dim not in SUPPORTED_RMSNORM_DIMS:
        return False
    req_align = 16 if dim == 256 else 8

    def fast_rmsnorm_forward(x: torch.Tensor) -> torch.Tensor:
        if (
            not mod.training
            and not torch.is_grad_enabled()
            and not x.requires_grad
            and x.is_cuda
            and x.device == mod.gamma.device
            and x.dtype == torch.float16
            and x.shape[-1] == dim
        ):
            sig = (_param_sig(mod.gamma), float(mod.scale), x.device.index)
            entry = getattr(mod, "_seplab_gamma_cache", None)
            if entry is None or entry[0] != sig:
                gamma_f32_scaled = _ensure_aligned_contig(
                    mod.gamma.detach().to(device=x.device, dtype=torch.float32) * float(mod.scale), req_align
                )
                entry = (sig, gamma_f32_scaled)
                mod._seplab_gamma_cache = entry
            if (os.environ.get("SEPLAB_AXIAL_NORM", "1") == "1" and not x.is_contiguous()
                    and x.ndim == 3 and x.shape[0] >= 0 and x.shape[1] > 0
                    and x.stride(-1) == 1 and x.stride(0) >= 0 and x.stride(1) >= 0
                    and x.stride(0) % 2 == 0 and x.stride(1) % 2 == 0 and x.data_ptr() % 4 == 0):
                STATS["hip_axial_norm_fused"] += 1
                return ext.l2norm_strided_fp16(x, entry[1])
            xc = _ensure_aligned_contig(x, req_align)
            STATS[f"hip_rmsnorm_d{dim}"] += 1
            return ext.l2norm_scale_fp16(xc, entry[1])
        return orig_forward(x)

    fast_rmsnorm_forward._seplab_hip_patched = True
    fast_rmsnorm_forward._orig_forward = orig_forward
    mod.forward = fast_rmsnorm_forward
    return True


_patch_rmsnorm_d256 = _patch_rmsnorm


def _get_rope_trig_cache(attn_mod: nn.Module, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, int]:
    re_mod = attn_mod.rotary_embed
    freqs_buf = getattr(re_mod, "freqs", None)
    p_sig = _param_sig(freqs_buf) if isinstance(freqs_buf, torch.Tensor) else None
    cache: dict = getattr(attn_mod, "_seplab_rope_cache", None)
    if cache is None:
        cache = {}
        attn_mod._seplab_rope_cache = cache
    key = (seq_len, device.index, p_sig)
    if key not in cache:
        if len(cache) >= 16:
            cache.clear()
        with torch.amp.autocast("cuda", enabled=False):
            if hasattr(re_mod, "get_seq_pos"):
                seq = re_mod.get_seq_pos(seq_len, device=device, dtype=torch.float32, offset=0)
                freqs = re_mod.forward(seq, seq_len=seq_len, offset=0)
            else:
                seq = torch.arange(seq_len, device=device, dtype=torch.float32)
                freqs = re_mod(seq)
            if freqs.ndim == 3:
                freqs = freqs[-1]
            freqs = freqs[-seq_len:].float()
            rot_dim = int(freqs.shape[-1])
            cos_f = torch.ones((seq_len, 64), device=device, dtype=torch.float32)
            sin_f = torch.zeros((seq_len, 64), device=device, dtype=torch.float32)
            cos_f[:, :rot_dim] = freqs.cos()
            sin_f[:, :rot_dim] = freqs.sin()
            cache[key] = (_ensure_aligned_contig(cos_f, 16), _ensure_aligned_contig(sin_f, 16), rot_dim)
    return cache[key]


def _get_pope_trig_cache(attn_mod: nn.Module, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pe = attn_mod.pope_embed
    f_sig = _param_sig(pe.inv_freqs) if hasattr(pe, "inv_freqs") and isinstance(pe.inv_freqs, torch.Tensor) else None
    b_sig = _param_sig(pe.bias) if hasattr(pe, "bias") and isinstance(pe.bias, torch.Tensor) else None
    cache: dict = getattr(attn_mod, "_seplab_pope_cache", None)
    if cache is None:
        cache = {}
        attn_mod._seplab_pope_cache = cache
    key = (seq_len, device.index, f_sig, b_sig)
    if key not in cache:
        if len(cache) >= 16:
            cache.clear()
        with torch.amp.autocast("cuda", enabled=False):
            freqs, bias = pe(seq_len)
            freqs = freqs.to(device=device, dtype=torch.float32)
            bias = bias.to(device=device, dtype=torch.float32)
            q_cos = _ensure_aligned_contig(freqs.cos(), 16)
            q_sin = _ensure_aligned_contig(freqs.sin(), 16)
            fb = freqs.unsqueeze(0) + bias.unsqueeze(1)
            k_cos = _ensure_aligned_contig(fb.cos(), 16)
            k_sin = _ensure_aligned_contig(fb.sin(), 16)
            cache[key] = (q_cos, q_sin, k_cos, k_sin)
    return cache[key]


def _patch_attention_module(attn_mod: nn.Module, ext, d64_long_mode: int = 0) -> bool:
    orig_forward = attn_mod.forward
    if getattr(orig_forward, "_seplab_hip_patched", False):
        return False

    def fast_attn_forward(x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        amp_fp16 = torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.float16
        use_fp16_path = amp_fp16 or (not torch.is_autocast_enabled() and x.dtype == torch.float16) or (
            not torch.is_autocast_enabled() and x.dtype == torch.float32
        )
        pope_emb = getattr(attn_mod, "pope_embed", None)
        rot_emb = getattr(attn_mod, "rotary_embed", None)
        pope_ok = True
        if pope_emb is not None:
            pope_ok = (
                hasattr(pope_emb, "inv_freqs")
                and pope_emb.inv_freqs.numel() == 64
                and hasattr(pope_emb, "bias")
                and tuple(pope_emb.bias.shape) == (attn_mod.heads, 64)
            )
        if (
            not x.is_cuda
            or attn_mod.training
            or torch.is_grad_enabled()
            or x.requires_grad
            or not use_fp16_path
            or not pope_ok
            or x.device != attn_mod.to_qkv.weight.device
            or x.ndim != 3
            or x.shape[0] <= 0
            or x.shape[1] <= 0
            or (attn_mod.heads * 64) != attn_mod.to_qkv.out_features // 3
        ):
            y = orig_forward(x)
            return y if residual is None else y + residual

        x_norm = attn_mod.norm(x)
        packed = os.environ.get("SEPLAB_QKVG", "0") == "1"
        if packed:
            qkv_c = packed_projection(attn_mod, x_norm, sys.modules[__name__])
        else:
            qkv_c = _ensure_aligned_contig(attn_mod.to_qkv(x_norm).half(), 16)
            gates_c = _ensure_aligned_contig(attn_mod.to_gates(x_norm).half(), 2)

        B, N, _ = qkv_c.shape
        H = attn_mod.heads

        if pope_emb is not None:
            q_cos, q_sin, k_cos, k_sin = _get_pope_trig_cache(attn_mod, N, qkv_c.device)
            if packed:
                q_pope, k_pope, v, gates_c = ext.qkvg_pope(qkv_c, q_cos, q_sin, k_cos, k_sin, H)
            else:
                q_pope, k_pope, v = ext.qkv_pope_split_d64_to_d128(qkv_c, q_cos, q_sin, k_cos, k_sin, H)
            o_bhnd = ext.flash_pope_d128qk_d64v(q_pope, k_pope, v, float(attn_mod.scale))
            STATS["hip_pope_flash_single64" if N <= 64 else "hip_pope_flash_multi"] += 1
        elif rot_emb is not None:
            cos_f, sin_f, rot_dim = _get_rope_trig_cache(attn_mod, N, qkv_c.device)
            if packed:
                q, k, v, gates_c = ext.qkvg_rope(qkv_c, cos_f, sin_f, H, rot_dim)
            else:
                q, k, v = ext.qkv_rope_split_d64(qkv_c, cos_f, sin_f, H, rot_dim)
            o_bhnd = ext.flash_d64(q, k, v, float(attn_mod.scale), d64_long_mode)
            STATS["hip_d64_flash_single64" if N <= 64 else "hip_d64_flash_multi"] += 1
        else:
            z_cos = torch.ones((N, 64), device=qkv_c.device, dtype=torch.float32)
            z_sin = torch.zeros((N, 64), device=qkv_c.device, dtype=torch.float32)
            if packed:
                q, k, v, gates_c = ext.qkvg_rope(qkv_c, z_cos, z_sin, H, 0)
            else:
                q, k, v = ext.qkv_rope_split_d64(qkv_c, z_cos, z_sin, H, 0)
            o_bhnd = ext.flash_d64(q, k, v, float(attn_mod.scale), d64_long_mode)
            STATS["hip_d64_flash_norope"] += 1

        out_bnhd = ext.attn_gate_transpose_d64(o_bhnd, gates_c)
        return project_attention(attn_mod, out_bnhd, residual)

    fast_attn_forward._seplab_hip_patched = True
    fast_attn_forward._orig_forward = orig_forward
    attn_mod.forward = fast_attn_forward
    attn_mod._seplab_residual_forward = fast_attn_forward
    return True


def _build_contiguous_buckets(dim_inputs: Tuple[int, ...]) -> List[Tuple[int, int, int, int]]:
    buckets: List[Tuple[int, int, int, int]] = []
    f_cur = 0
    b_start = 0
    while b_start < len(dim_inputs):
        d_in = dim_inputs[b_start]
        b_end = b_start + 1
        while b_end < len(dim_inputs) and dim_inputs[b_end] == d_in:
            b_end += 1
        buckets.append((b_start, b_end, f_cur, d_in))
        f_cur += (b_end - b_start) * d_in
        b_start = b_end
    return buckets


def _patch_bandsplit_batched(bs_mod: nn.Module) -> bool:
    orig_forward = bs_mod.forward
    if getattr(orig_forward, "_seplab_hip_patched", False):
        return False

    dim_inputs = tuple(int(d) for d in bs_mod.dim_inputs)
    total_feat_dim = sum(dim_inputs)
    buckets = _build_contiguous_buckets(dim_inputs)
    use_padded_all = len(buckets) > 16
    max_d_in = max(dim_inputs)

    def fast_bandsplit_forward(x: torch.Tensor) -> torch.Tensor:
        first_w = bs_mod.to_features[0][1].weight
        amp_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
        if (
            not x.is_cuda
            or bs_mod.training
            or torch.is_grad_enabled()
            or x.requires_grad
            or x.device != first_w.device
            or x.ndim != 3
            or int(x.shape[-1]) != total_feat_dim
            or amp_dtype not in (torch.float16, torch.float32)
        ):
            return orig_forward(x)
        B, T, _ = x.shape
        BT = B * T
        F_bands = len(dim_inputs)
        dtype = amp_dtype
        sig = (x.device.index, dtype, _module_params_sig(bs_mod))

        entry = getattr(bs_mod, "_seplab_bucket_cache", None)
        if entry is None or entry["sig"] != sig:
            if use_padded_all:
                dim_out = int(first_w.shape[0])
                w_pad = torch.zeros((F_bands, max_d_in, dim_out), device=x.device, dtype=dtype)
                b_all = torch.stack([bs_mod.to_features[i][1].bias.detach().to(device=x.device, dtype=dtype) for i in range(F_bands)], dim=0).unsqueeze(1).contiguous()
                g_pad = torch.zeros((F_bands, max_d_in), device=x.device, dtype=torch.float32)
                # Build exact 1D scatter destination indices into a zero-initialized [BT, F_bands * max_d_in] buffer
                # so padded slots NEVER touch `0 * NaN` from input column 0!
                dst_cols = []
                for i, d_in in enumerate(dim_inputs):
                    scale = d_in ** 0.5
                    g_pad[i, :d_in] = bs_mod.to_features[i][0].gamma.detach().to(device=x.device, dtype=torch.float32) * scale
                    w_pad[i, :d_in, :] = bs_mod.to_features[i][1].weight.detach().to(device=x.device, dtype=dtype).t()
                    dst_cols.append(torch.arange(i * max_d_in, i * max_d_in + d_in, device=x.device, dtype=torch.long))
                dst_idx_1d = torch.cat(dst_cols, dim=0)
                entry = {"sig": sig, "padded": (g_pad, w_pad.contiguous(), b_all, dst_idx_1d)}
            else:
                built = []
                for b0, b1, f0, d_in in buckets:
                    scale = d_in ** 0.5
                    gammas = torch.stack([bs_mod.to_features[i][0].gamma.detach().to(device=x.device, dtype=torch.float32) * scale for i in range(b0, b1)], dim=0)
                    weights = torch.stack([bs_mod.to_features[i][1].weight.detach().to(device=x.device, dtype=dtype).t() for i in range(b0, b1)], dim=0).contiguous()
                    biases = torch.stack([bs_mod.to_features[i][1].bias.detach().to(device=x.device, dtype=dtype) for i in range(b0, b1)], dim=0).unsqueeze(1).contiguous()
                    built.append((gammas, weights, biases, b0, b1, f0, d_in))
                entry = {"sig": sig, "buckets": built}
            bs_mod._seplab_bucket_cache = entry

        x_flat = x.reshape(BT, total_feat_dim)
        if use_padded_all:
            g_pad, w_pad, b_all, dst_idx_1d = entry["padded"]
            seg_buf = torch.zeros((BT, F_bands * max_d_in), device=x.device, dtype=torch.float32)
            seg_buf.index_copy_(1, dst_idx_1d, x_flat.float())
            seg = seg_buf.reshape(BT, F_bands, max_d_in).permute(1, 0, 2)
            seg_norm = (F.normalize(seg, dim=-1, eps=1e-12) * g_pad.unsqueeze(1)).to(dtype)
            stacked = torch.baddbmm(b_all, seg_norm, w_pad)
        else:
            outs = []
            for gammas, weights, biases, b0, b1, f0, d_in in entry["buckets"]:
                G = b1 - b0
                seg = x_flat[:, f0:f0 + G * d_in].reshape(BT, G, d_in).permute(1, 0, 2)
                seg_norm = (F.normalize(seg.float(), dim=-1, eps=1e-12) * gammas.unsqueeze(1)).to(dtype)
                proj = torch.baddbmm(biases, seg_norm, weights)
                outs.append(proj)
            stacked = torch.cat(outs, dim=0)

        STATS["hip_bandsplit_batched"] += 1
        return stacked.permute(1, 0, 2).reshape(B, T, F_bands, -1).contiguous()

    fast_bandsplit_forward._seplab_hip_patched = True
    fast_bandsplit_forward._orig_forward = orig_forward
    bs_mod.forward = fast_bandsplit_forward
    return True


def _validate_me_mlp_structure(me_mod: nn.Module) -> int:
    if not hasattr(me_mod, "to_freqs") or len(me_mod.to_freqs) == 0:
        return 0
    seq0 = me_mod.to_freqs[0][0]
    if len(seq0) < 1 or len(seq0) % 2 == 0:
        return 0
    n_lin = (len(seq0) + 1) // 2
    for band_mod in me_mod.to_freqs:
        seq = band_mod[0]
        if len(seq) != len(seq0):
            return 0
        for idx, layer in enumerate(seq):
            if idx % 2 == 0 and not isinstance(layer, nn.Linear):
                return 0
            if idx % 2 == 1 and not isinstance(layer, nn.Tanh):
                return 0
    return n_lin


def _build_me_stack_cache(me_list: List[nn.Module], n_lin: int, device: torch.device, dtype: torch.dtype) -> dict:
    S = len(me_list)
    dim_inputs = tuple(int(d) for d in me_list[0].dim_inputs)
    F_bands = len(dim_inputs)
    buckets = _build_contiguous_buckets(dim_inputs)
    use_padded_out = len(buckets) > 16
    max_2d = 2 * max(dim_inputs)

    hidden_layers = []
    for l_idx in range(n_lin - 1):
        seq_pos = 2 * l_idx
        ws, bs = [], []
        for s in range(S):
            me = me_list[s]
            for f in range(F_bands):
                lin = me.to_freqs[f][0][seq_pos]
                ws.append(lin.weight.detach().to(device=device, dtype=dtype).t())
                bs.append(lin.bias.detach().to(device=device, dtype=dtype))
        hidden_layers.append((
            torch.stack(ws, dim=0).contiguous(),
            torch.stack(bs, dim=0).unsqueeze(1).contiguous(),
        ))

    last_pos = 2 * (n_lin - 1)
    if use_padded_out:
        d_prev = int(me_list[0].to_freqs[0][0][last_pos].in_features)
        w_out = torch.zeros((S * F_bands, d_prev, max_2d), device=device, dtype=dtype)
        b_out = torch.zeros((S * F_bands, 1, max_2d), device=device, dtype=dtype)
        for s in range(S):
            me = me_list[s]
            for f, d_in in enumerate(dim_inputs):
                lin = me.to_freqs[f][0][last_pos]
                row = s * F_bands + f
                w_out[row, :, :2 * d_in] = lin.weight.detach().to(device=device, dtype=dtype).t()
                b_out[row, 0, :2 * d_in] = lin.bias.detach().to(device=device, dtype=dtype)
        return {"hidden": hidden_layers, "padded_out": (w_out, b_out, dim_inputs), "S": S, "F_bands": F_bands}

    out_buckets = []
    for b0, b1, _f0, d_in in buckets:
        ws, bs, row_indices = [], [], []
        for s in range(S):
            me = me_list[s]
            for f in range(b0, b1):
                lin = me.to_freqs[f][0][last_pos]
                ws.append(lin.weight.detach().to(device=device, dtype=dtype).t())
                bs.append(lin.bias.detach().to(device=device, dtype=dtype))
                row_indices.append(s * F_bands + f)
        out_buckets.append((
            torch.stack(ws, dim=0).contiguous(),
            torch.stack(bs, dim=0).unsqueeze(1).contiguous(),
            torch.tensor(row_indices, device=device, dtype=torch.long),
            b1 - b0,
            d_in,
        ))
    return {"hidden": hidden_layers, "buckets": out_buckets, "S": S, "F_bands": F_bands}


def _eval_me_stack(x: torch.Tensor, cache: dict, dtype: torch.dtype) -> torch.Tensor:
    return eval_me_stack_microbatched(x, cache, dtype)


def _patch_mask_estimator_batched(me_mod: nn.Module) -> bool:
    orig_forward = me_mod.forward
    if getattr(orig_forward, "_seplab_hip_patched", False):
        return False
    n_lin = _validate_me_mlp_structure(me_mod)
    if n_lin == 0:
        return False
    expected_f = len(me_mod.dim_inputs)

    def fast_me_forward(x: torch.Tensor) -> torch.Tensor:
        first_w = me_mod.to_freqs[0][0][0].weight
        amp_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
        if (
            not x.is_cuda
            or me_mod.training
            or torch.is_grad_enabled()
            or x.requires_grad
            or x.device != first_w.device
            or x.ndim != 4
            or int(x.shape[2]) != expected_f
            or amp_dtype not in (torch.float16, torch.float32)
        ):
            return orig_forward(x)
        dtype = amp_dtype
        sig = (x.device.index, dtype, _module_params_sig(me_mod))
        cache = getattr(me_mod, "_seplab_me_cache", None)
        if cache is None or cache.get("sig") != sig:
            cache = _build_me_stack_cache([me_mod], n_lin, x.device, dtype)
            cache["sig"] = sig
            me_mod._seplab_me_cache = cache

        STATS["hip_mask_estimator_batched"] += 1
        return _eval_me_stack(x, cache, dtype)[:, 0]

    fast_me_forward._seplab_hip_patched = True
    fast_me_forward._orig_forward = orig_forward
    me_mod.forward = fast_me_forward
    return True


def _patch_multistem_mask_estimators(model: nn.Module) -> int:
    """Fuse S >= 2 MaskEstimators jointly with call-token isolation and strict `return None` hooks."""
    me_list = list(getattr(model, "mask_estimators", []))
    S = len(me_list)
    if S < 2:
        return 0
    if any(getattr(m.forward, "_seplab_hip_patched", False) for m in me_list):
        return 0
    n_lin = _validate_me_mlp_structure(me_list[0])
    if n_lin == 0:
        return 0
    dim0 = tuple(int(d) for d in me_list[0].dim_inputs)
    expected_f = len(dim0)
    for m in me_list[1:]:
        if _validate_me_mlp_structure(m) != n_lin or tuple(int(d) for d in m.dim_inputs) != dim0:
            return 0

    if not getattr(model, "_seplab_ms_cleanup_hook", False):
        def _ms_pre_hook(mod, _inp):
            mod._seplab_ms_call_token = object()
            mod.__dict__.pop("_seplab_ms_me_slot", None)
            return None

        def _ms_post_hook(mod, _inp, _out):
            mod.__dict__.pop("_seplab_ms_me_slot", None)
            mod.__dict__.pop("_seplab_ms_call_token", None)
            return None  # CRITICAL: must return None so PyTorch never replaces model output!

        model.register_forward_pre_hook(_ms_pre_hook)
        model.register_forward_hook(_ms_post_hook)
        model._seplab_ms_cleanup_hook = True

    orig_forwards = [m.forward for m in me_list]

    for stem_idx, me_mod in enumerate(me_list):
        orig_fwd = orig_forwards[stem_idx]

        def make_stem_fwd(s_i: int, m_i: nn.Module, o_fwd):
            def stem_forward(x: torch.Tensor) -> torch.Tensor:
                first_w = m_i.to_freqs[0][0][0].weight
                amp_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
                if (
                    not x.is_cuda
                    or m_i.training
                    or torch.is_grad_enabled()
                    or x.requires_grad
                    or x.device != first_w.device
                    or x.ndim != 4
                    or int(x.shape[2]) != expected_f
                    or amp_dtype not in (torch.float16, torch.float32)
                ):
                    return o_fwd(x)

                # If called directly outside model.forward() (no active call token), evaluate only this stem
                call_tok = getattr(model, "_seplab_ms_call_token", None)
                if call_tok is None:
                    dtype = amp_dtype
                    w_sigs = tuple(_module_params_sig(m) for m in me_list)
                    c_sig = (x.device.index, dtype, w_sigs)
                    cache = getattr(model, "_seplab_ms_me_cache", None)
                    if cache is None or cache.get("sig") != c_sig:
                        cache = _build_me_stack_cache(me_list, n_lin, x.device, dtype)
                        cache["sig"] = c_sig
                        model._seplab_ms_me_cache = cache
                    STATS[f"hip_multistem_me_s{S}"] += 1
                    return _eval_me_stack(x, cache, dtype)[:, s_i]

                try:
                    x_key = (call_tok, int(x.data_ptr()), tuple(x.shape))
                    slot = getattr(model, "_seplab_ms_me_slot", None)
                    if slot is None or slot[0] != x_key:
                        dtype = amp_dtype
                        w_sigs = tuple(_module_params_sig(m) for m in me_list)
                        c_sig = (x.device.index, dtype, w_sigs)
                        cache = getattr(model, "_seplab_ms_me_cache", None)
                        if cache is None or cache.get("sig") != c_sig:
                            cache = _build_me_stack_cache(me_list, n_lin, x.device, dtype)
                            cache["sig"] = c_sig
                            model._seplab_ms_me_cache = cache
                        joint_out = _eval_me_stack(x, cache, dtype)
                        slot = (x_key, joint_out)
                        model._seplab_ms_me_slot = slot
                        STATS[f"hip_multistem_me_s{S}"] += 1

                    out_s = slot[1][:, s_i]
                    if s_i == S - 1:
                        model.__dict__.pop("_seplab_ms_me_slot", None)
                    return out_s
                except Exception:
                    model.__dict__.pop("_seplab_ms_me_slot", None)
                    raise

            stem_forward._seplab_hip_patched = True
            stem_forward._orig_forward = o_fwd
            return stem_forward

        me_mod.forward = make_stem_fwd(stem_idx, me_mod, orig_fwd)
    return S


def install_seplab_hip(
    model: nn.Module,
    d64_long_mode: int = 0,
    batch_bands: bool = True,
    disable_checkpoint: bool = True,
) -> dict:
    """Non-destructively patch any BSRoformer / PolarFormer / MelBandRoformer (1-stem or 6-stem) in-place."""
    ext = load_hip_ext()
    first_param = next(model.parameters(), None)
    dev_idx = first_param.device.index if (first_param is not None and first_param.is_cuda) else torch.cuda.current_device()
    tier = get_tier_info(dev_idx)
    if not tier.get("supported_rdna2", False):
        raise RuntimeError(f"Unsupported GPU architecture for sep-lab RDNA2 HIP kernels: {tier}")

    if disable_checkpoint and hasattr(model, "use_torch_checkpoint"):
        model.use_torch_checkpoint = False

    if not getattr(model, "_seplab_state_hook_installed", False):
        def _sd_post_hook(module, _incompatible):
            invalidate_seplab_caches(module)
            return None

        model.register_load_state_dict_post_hook(_sd_post_hook)
        model._seplab_state_hook_installed = True

    n_rms, n_attn, n_bs, n_me = 0, 0, 0, 0
    if batch_bands:
        n_me += _patch_multistem_mask_estimators(model)

    for mod in model.modules():
        cls_name = mod.__class__.__name__
        if cls_name == "RMSNorm" and hasattr(mod, "gamma") and int(mod.gamma.numel()) in SUPPORTED_RMSNORM_DIMS:
            if _patch_rmsnorm(mod, ext):
                n_rms += 1
        elif cls_name == "Attention" and hasattr(mod, "to_qkv") and hasattr(mod, "to_gates"):
            if _patch_attention_module(mod, ext, d64_long_mode=d64_long_mode):
                n_attn += 1
        elif batch_bands and cls_name == "BandSplit" and hasattr(mod, "to_features") and hasattr(mod, "dim_inputs"):
            if _patch_bandsplit_batched(mod):
                n_bs += 1
        elif batch_bands and cls_name == "MaskEstimator":
            if _patch_mask_estimator_batched(mod):
                n_me += 1

    n_ff = sum(patch_ffn(mod, ext, sys.modules[__name__]) for mod in model.modules() if mod.__class__.__name__ == "FeedForward")
    n_transformer = sum(patch_transformer(mod) for mod in model.modules() if mod.__class__.__name__ == "Transformer")
    n_mel = int(patch_mel_roformer(model, ext, STATS))
    n_axial = int(patch_axial_pack(model, STATS)) if not n_mel and os.environ.get("SEPLAB_AXIAL_PACK", "1") == "1" else 0
    tuned = maybe_enable_tunable(tier, REPO_DIR)
    model._seplab_hip_installed = True
    return {
        "tier_info": tier,
        "patched_rmsnorm": n_rms,
        "patched_rmsnorm_d256": n_rms,
        "patched_attention": n_attn,
        "patched_bandsplit": n_bs,
        "patched_mask_estimator": n_me,
        "patched_ffn": n_ff,
        "patched_transformer": n_transformer,
        "patched_mel_csr": n_mel,
        "patched_axial_pack": n_axial,
        "tunableop_enabled": tuned,
    }


def uninstall_seplab_hip(model: nn.Module) -> None:
    """Restore original module forwards if partial patching encounters an error."""
    invalidate_seplab_caches(model)
    model.__dict__.pop("_seplab_hip_installed", None)
    for mod in model.modules():
        fwd = getattr(mod, "forward", None)
        orig = getattr(fwd, "_orig_forward", None)
        if orig is not None:
            mod.forward = orig
        mod.__dict__.pop("_seplab_residual_forward", None)


def install_audio_separator_hook(d64_long_mode: int = 0, batch_bands: bool = True) -> bool:
    """Safely inject RDNA2 Direct HIP kernels into `audio-separator` across any ROCm PyTorch venv."""
    try:
        from audio_separator.separator.roformer.roformer_loader import RoformerLoader
        from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator
    except Exception:
        return False

    # Pre-validate that pure-HIP library loads and current GPU is supported RDNA2
    try:
        tier = get_tier_info()
        if not tier.get("supported_rdna2", False):
            return False
    except Exception:
        return False

    orig_load = RoformerLoader.load_model
    if not getattr(orig_load, "_seplab_hip_hooked", False):
        def hooked_load_model(self, model_path: str, config: dict, device: str = "cpu"):
            res = orig_load(self, model_path, config, device=device)
            if getattr(res, "success", False) and getattr(res, "model", None) is not None and str(device).startswith("cuda"):
                try:
                    info = install_seplab_hip(res.model, d64_long_mode=d64_long_mode, batch_bands=batch_bands)
                    print(f"[seplab-hip:audio-separator] Patched {Path(model_path).name}: {info}", flush=True)
                except Exception as exc:
                    uninstall_seplab_hip(res.model)
                    print(f"[seplab-hip:audio-separator] Warning: restored unpatched RoFormer ({exc})", flush=True)
            return res

        hooked_load_model._seplab_hip_hooked = True
        RoformerLoader.load_model = hooked_load_model

    # Skip Dynamo regional `Module.compile()` on HIP-patched models so custom C++/ctypes closures never graph-break
    orig_compile_cfg = getattr(MDXCSeparator, "_configure_model_compilation", None)
    if orig_compile_cfg is not None and not getattr(orig_compile_cfg, "_seplab_hip_hooked", False):
        def safe_configure_compilation(self):
            if getattr(getattr(self, "model_run", None), "_seplab_hip_installed", False):
                self.is_torch_compiled = False
                self.effective_torch_compile = False
                return
            return orig_compile_cfg(self)

        safe_configure_compilation._seplab_hip_hooked = True
        MDXCSeparator._configure_model_compilation = safe_configure_compilation

    return True
