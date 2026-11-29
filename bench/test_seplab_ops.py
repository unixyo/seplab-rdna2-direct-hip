#!/usr/bin/env python3
"""Unit accuracy, boundary/asymmetric-length, cache-invalidation, ABI-ctypes, and MCV verification suite."""
from __future__ import annotations
import os

import json
import math
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parent.parent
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

_inject_upstream_paths(REPO)

import torch
import torch.nn.functional as F

import seplab_rdna2_ops as sops
from models.bs_roformer.bs_roformer import Attention, BSRoformer, BandSplit, MaskEstimator, RMSNorm, DEFAULT_FREQS_PER_BANDS
from models.bs_roformer.mel_band_roformer import MelBandRoformer
from rotary_embedding_torch import RotaryEmbedding
from PoPE_pytorch import PoPE


def nrmse(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    d = r - est.float()
    return float(torch.linalg.norm(d) / (torch.linalg.norm(r) + 1e-12))


def snr_tensor_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.double()
    d = r - est.double()
    ps = float((r * r).sum().item())
    pe = float((d * d).sum().item())
    return 120.0 if pe <= 1e-30 else 10.0 * math.log10(ps / pe)


def bench_ms(fn, warmup: int = 10, iters: int = 40) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        ev1.synchronize()
        return ev0.elapsed_time(ev1) / iters


def expect_error(fn, label: str) -> None:
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError(f"Expected RuntimeError for invalid contract check: {label}")


def main():
    torch.manual_seed(20261128)
    dev = torch.device("cuda:0")
    ext = sops.load_hip_ext()
    ext_ctypes = sops.load_hip_ext(prefer_ctypes=True)
    tier = sops.get_tier_info()
    print("RDNA2 Tier:", tier)
    assert tier.get("supported_rdna2") is True

    report = {"tier": tier, "checks": {}, "microbench_ms": {}}

    # 1. RMSNorm(256) accuracy, misaligned view clone safety, ctypes parity, autograd fallback, & mutation invalidation
    rms = RMSNorm(256).eval().to(dev)
    with torch.no_grad():
        rms.gamma.copy_(torch.randn(256, device=dev) * 0.2 + 1.0)
    x = torch.randn(62, 1723, 256, device=dev, dtype=torch.float16)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        y_ref = rms(x).half()
    t_rms_pt = bench_ms(lambda: rms(x))

    sops._patch_rmsnorm_d256(rms, ext)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        y_hip = rms(x)
        # Misaligned storage_offset=1 slice must cleanly run via _ensure_aligned_contig
        unaligned_x = torch.randn(4 * 16 * 256 + 1, device=dev, dtype=torch.float16)[1:].view(4, 16, 256)
        y_unaligned_ref = rms.forward._orig_forward(unaligned_x).half()
        y_unaligned_hip = rms(unaligned_x)
        assert nrmse(y_unaligned_ref, y_unaligned_hip) < 1e-3
        # Verify ABI-free ctypes wrapper produces bitwise-identical output to pybind11 shim
        g_scaled = (rms.gamma.detach().float() * float(rms.scale)).contiguous()
        assert torch.equal(y_hip, ext_ctypes.l2norm_scale_fp16(x, g_scaled))

    t_rms_hip = bench_ms(lambda: rms(x))
    err_rms = nrmse(y_ref, y_hip)
    max_rms = float((y_ref.float() - y_hip.float()).abs().max().item())
    print(f"[1] RMSNorm(256) [62x1723]: max_abs={max_rms:.2e} nrmse={err_rms:.2e} | PyTorch={t_rms_pt:.3f}ms -> HIP={t_rms_hip:.3f}ms ({t_rms_pt/t_rms_hip:.2f}x)")
    assert err_rms < 1e-3

    with torch.no_grad():
        rms.gamma.mul_(-1.5)
        assert nrmse(rms.forward._orig_forward(x).half(), rms(x)) < 1e-3

    xg = torch.randn(4, 16, 256, device=dev, dtype=torch.float16, requires_grad=True)
    yg = rms(xg)
    yg.float().sum().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()

    report["checks"]["rmsnorm_d256"] = {
        "max_abs": max_rms, "nrmse": err_rms, "mutation_invalidation_ok": True,
        "misaligned_view_ok": True, "ctypes_bitwise_equal": True, "autograd_fallback_ok": True,
    }
    report["microbench_ms"]["rmsnorm_d256"] = {"pytorch_ms": round(t_rms_pt, 4), "hip_ms": round(t_rms_hip, 4), "speedup": round(t_rms_pt / t_rms_hip, 3)}

    # 2. Flash D=64 across N=62..1723, exact tile boundaries, BH > 65535 chunking, AND asymmetric NQ != NK!
    d64_cases = [
        ("freq_N62", 1151 * 8, 62, 62),
        ("time_N1723", 62 * 8, 1723, 1723),
        ("exact_N64", 64, 64, 64),
        ("edge_N65", 64, 65, 65),
        ("edge_N127", 64, 127, 127),
        ("exact_N128", 64, 128, 128),
        ("asym_NQ97_NK62", 32, 97, 62),
        ("asym_NQ61_NK131", 32, 61, 131),
        ("grid_y_chunk_BH66000", 66000, 16, 16),
    ]
    for tag, BH, NQ, NK in d64_cases:
        q = (torch.randn(BH, NQ, 64, device=dev, dtype=torch.float16) * 0.5).contiguous()
        k = (torch.randn(BH, NK, 64, device=dev, dtype=torch.float16) * 0.5).contiguous()
        v = (torch.randn(BH, NK, 64, device=dev, dtype=torch.float16) * 0.5).contiguous()
        sc = 64 ** -0.5
        if BH <= 10000:
            o_ref = F.scaled_dot_product_attention(q.unsqueeze(1).float(), k.unsqueeze(1).float(), v.unsqueeze(1).float(), scale=sc).squeeze(1).half()
        else:
            o_ref = torch.cat([
                F.scaled_dot_product_attention(q[s:s+8192].unsqueeze(1).float(), k[s:s+8192].unsqueeze(1).float(), v[s:s+8192].unsqueeze(1).float(), scale=sc).squeeze(1).half()
                for s in range(0, BH, 8192)
            ], dim=0)
        o_m0 = ext.flash_d64(q, k, v, sc, 0)
        o_m1 = ext.flash_d64(q, k, v, sc, 1)
        assert o_m0.shape == (BH, NQ, 64) and o_m1.shape == (BH, NQ, 64)
        nr0, nr1 = nrmse(o_ref, o_m0), nrmse(o_ref, o_m1)
        assert nr0 < 1e-3 and nr1 < 1e-3, (tag, nr0, nr1)
        report["checks"][f"flash_d64_{tag}"] = {"nrmse_mode0": nr0, "nrmse_mode1": nr1, "snr_db": round(snr_tensor_db(o_ref, o_m0), 2)}
        if (NQ, NK) in ((62, 62), (1723, 1723)):
            t0 = bench_ms(lambda: ext.flash_d64(q, k, v, sc, 0))
            t1 = bench_ms(lambda: ext.flash_d64(q, k, v, sc, 1))
            t2 = bench_ms(lambda: ext.flash_d64(q, k, v, sc, 2)) if NQ == 62 else t0
            print(f"[2] Flash D64 {tag} (BH={BH}): mode0={t0:.3f}ms mode1={t1:.3f}ms (BM128_on_N62={t2:.3f}ms) | SNR={snr_tensor_db(o_ref, o_m0):.1f}dB")
            report["microbench_ms"][f"flash_d64_{tag}"] = {"mode0_ms": round(t0, 4), "mode1_ms": round(t1, 4), "bm128_forced_ms": round(t2, 4)}

    # 3. Asymmetric PoPE Flash D_qk=128, D_v=64
    pope_cases = [
        ("pope_freq_N62", 1151 * 8, 62, 62),
        ("pope_time_N1151", 62 * 8, 1151, 1151),
        ("pope_edge_N63", 32, 63, 63),
        ("pope_exact_N64", 32, 64, 64),
        ("pope_exact_N128", 32, 128, 128),
        ("pope_edge_N129", 32, 129, 129),
        ("pope_asym_NQ95_NK62", 32, 95, 62),
        ("pope_asym_NQ59_NK133", 32, 59, 133),
    ]
    for tag, BH, NQ, NK in pope_cases:
        qp = F.softplus(torch.randn(BH, NQ, 128, device=dev, dtype=torch.float32) * 0.4).half().contiguous()
        kp = F.softplus(torch.randn(BH, NK, 128, device=dev, dtype=torch.float32) * 0.4).half().contiguous()
        v = (torch.randn(BH, NK, 64, device=dev, dtype=torch.float16) * 0.5).contiguous()
        sc = 64 ** -0.5
        o_ref = F.scaled_dot_product_attention(qp.unsqueeze(1).float(), kp.unsqueeze(1).float(), v.unsqueeze(1).float(), scale=sc)[..., :64].squeeze(1).half()
        o_hip = ext.flash_pope_d128qk_d64v(qp, kp, v, sc)
        assert o_hip.shape == (BH, NQ, 64)
        nr, sdb = nrmse(o_ref, o_hip), snr_tensor_db(o_ref, o_hip)
        assert nr < 1e-3 and sdb > 65.0
        report["checks"][f"flash_pope_{tag}"] = {"nrmse": nr, "snr_db": round(sdb, 2)}
        if (NQ, NK) in ((62, 62), (1151, 1151)):
            t_hip = bench_ms(lambda: ext.flash_pope_d128qk_d64v(qp, kp, v, sc))
            print(f"[3] PoPE Asym Flash D128qk/D64v {tag} (BH={BH}): HIP={t_hip:.3f}ms | SNR={sdb:.1f}dB")
            report["microbench_ms"][f"flash_pope_{tag}"] = {"hip_ms": round(t_hip, 4)}

    # 3b. Negative C++ & ctypes contract boundary tests + non-default stream test
    q_ok = torch.randn(4, 32, 64, device=dev, dtype=torch.float16)
    k_bad_bh = torch.randn(5, 32, 64, device=dev, dtype=torch.float16)
    v_bad_nk = torch.randn(4, 16, 64, device=dev, dtype=torch.float16)
    q_zero = torch.empty(4, 0, 64, device=dev, dtype=torch.float16)
    unaligned_buf = torch.randn(4 * 32 * 64 + 1, device=dev, dtype=torch.float16)[1:].view(4, 32, 64)
    for backend_ext in (ext, ext_ctypes):
        expect_error(lambda: backend_ext.flash_d64(q_ok, k_bad_bh, q_ok, 0.125, 0), "mismatched BH")
        expect_error(lambda: backend_ext.flash_d64(q_ok, q_ok, v_bad_nk, 0.125, 0), "mismatched V NK")
        expect_error(lambda: backend_ext.flash_d64(q_zero, q_ok, q_ok, 0.125, 0), "NQ=0")
        expect_error(lambda: backend_ext.flash_d64(unaligned_buf, q_ok, q_ok, 0.125, 0), "misaligned 2B offset")
    alt_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(alt_stream):
        o_def = ext.flash_d64(q_ok, q_ok, q_ok, 0.125, 0)
        o_ct = ext_ctypes.flash_d64(q_ok, q_ok, q_ok, 0.125, 0)
    alt_stream.synchronize()
    assert torch.equal(o_def, o_ct)
    report["checks"]["cpp_and_ctypes_boundary_guards"] = {"all_rejected_cleanly": True, "non_default_stream_equal": True}

    # 4. Full Attention Block E2E Parity + alternating seq_len + state_dict reload + FP32 no-amp
    with torch.no_grad():
        rope_emb = RotaryEmbedding(dim=64).to(dev)
        attn_rope = Attention(dim=256, heads=8, dim_head=64, rotary_embed=rope_emb, flash=False).eval().to(dev)
        xin = torch.randn(62, 512, 256, device=dev, dtype=torch.float16)
        with torch.amp.autocast("cuda", enabled=True):
            y_rope_ref = attn_rope(xin).clone()
        sops.STATS.clear()
        sops._patch_rmsnorm_d256(attn_rope.norm, ext)
        sops._patch_attention_module(attn_rope, ext, d64_long_mode=0)
        with torch.amp.autocast("cuda", enabled=True):
            y_rope_hip = attn_rope(xin).clone()
            _ = attn_rope(torch.randn(16, 62, 256, device=dev, dtype=torch.float16))
            _ = attn_rope(torch.randn(8, 333, 256, device=dev, dtype=torch.float16))
            y_rope_hip_again = attn_rope(xin).clone()
        assert sops.STATS["hip_d64_flash_multi"] >= 3 and sops.STATS["hip_d64_flash_single64"] >= 1
        assert torch.equal(y_rope_hip, y_rope_hip_again)
        sdb_rope = snr_tensor_db(y_rope_ref, y_rope_hip)
        xin_f32 = torch.randn(4, 64, 256, device=dev, dtype=torch.float32)
        y_f32 = attn_rope(xin_f32)
        assert y_f32.dtype == torch.float32 and torch.isfinite(y_f32).all()

        pope_emb = PoPE(dim=64, heads=8).to(dev)
        pope_emb.bias.uniform_(-3.14, 0.0)
        attn_pope = Attention(dim=256, heads=8, dim_head=64, pope_embed=pope_emb, flash=True).eval().to(dev)
        import models.bs_roformer.bs_roformer as bsr_m
        orig_pfa = bsr_m.flash_attn_with_pope
        bsr_m.flash_attn_with_pope = lambda *a, **kw: orig_pfa(*a, **{**kw, "fused": False})
        with torch.amp.autocast("cuda", enabled=True):
            y_pope_ref = attn_pope(xin).clone()
        bsr_m.flash_attn_with_pope = orig_pfa
        sops.STATS.clear()
        sops._patch_rmsnorm_d256(attn_pope.norm, ext)
        sops._patch_attention_module(attn_pope, ext)
        with torch.amp.autocast("cuda", enabled=True):
            y_pope_hip = attn_pope(xin).clone()
        assert sops.STATS["hip_pope_flash_multi"] == 1
        sdb_pope = snr_tensor_db(y_pope_ref, y_pope_hip)
        report["checks"]["full_attention_blocks"] = {"rope_snr_db": round(sdb_rope, 2), "pope_snr_db": round(sdb_pope, 2)}

    # 5. BandSplit & MaskEstimator 62-band parity, mid-band bias mutation invalidation, & speedup
    with torch.no_grad():
        dim_inputs = tuple(f * 4 for f in DEFAULT_FREQS_PER_BANDS)
        bs_m = BandSplit(dim=256, dim_inputs=dim_inputs).eval().to(dev)
        me_m = MaskEstimator(dim=256, dim_inputs=dim_inputs, depth=2, mlp_expansion_factor=4).eval().to(dev)
        x_stft = torch.randn(2, 1151, sum(dim_inputs), device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=True):
            bs_ref = bs_m(x_stft).clone()
            me_ref = me_m(bs_ref).clone()
            t_bs_pt = bench_ms(lambda: bs_m(x_stft), warmup=5, iters=20)
            t_me_pt = bench_ms(lambda: me_m(bs_ref), warmup=5, iters=20)

        sops._patch_bandsplit_batched(bs_m)
        sops._patch_mask_estimator_batched(me_m)
        with torch.amp.autocast("cuda", enabled=True):
            bs_bat = bs_m(x_stft).clone()
            cid1 = id(bs_m._seplab_bucket_cache["buckets"])
            _ = bs_m(x_stft)
            assert id(bs_m._seplab_bucket_cache["buckets"]) == cid1
            # Mutate middle band #31 bias in-place and confirm automatic cache refresh!
            bs_m.to_features[31][1].bias.add_(2.5)
            bs_mid_mut_ref = bs_m.forward._orig_forward(x_stft)
            bs_mid_mut_bat = bs_m(x_stft)
            assert snr_tensor_db(bs_mid_mut_ref, bs_mid_mut_bat) > 95.0, "Middle-band bias mutation was not detected!"

            me_bat = me_m(bs_ref).clone()
            t_bs_bat = bench_ms(lambda: bs_m(x_stft), warmup=5, iters=20)
            t_me_bat = bench_ms(lambda: me_m(bs_ref), warmup=5, iters=20)

        sdb_bs, sdb_me = snr_tensor_db(bs_ref, bs_bat), snr_tensor_db(me_ref, me_bat)
        print(f"[5] 62-Band Batched BandSplit: {t_bs_pt:.3f}ms -> {t_bs_bat:.3f}ms ({t_bs_pt/t_bs_bat:.2f}x, SNR={sdb_bs:.1f}dB) | MaskEstimator: {t_me_pt:.3f}ms -> {t_me_bat:.3f}ms ({t_me_pt/t_me_bat:.2f}x, SNR={sdb_me:.1f}dB)")
        report["checks"]["batched_62_bands"] = {
            "bandsplit_snr_db": round(sdb_bs, 2), "mask_estimator_snr_db": round(sdb_me, 2),
            "mid_band_mutation_invalidation_ok": True,
        }
        report["microbench_ms"]["batched_62_bands"] = {
            "bandsplit_pt_ms": round(t_bs_pt, 4), "bandsplit_batched_ms": round(t_bs_bat, 4), "bandsplit_speedup": round(t_bs_pt / t_bs_bat, 3),
            "mask_est_pt_ms": round(t_me_pt, 4), "mask_est_batched_ms": round(t_me_bat, 4), "mask_est_speedup": round(t_me_pt / t_me_bat, 3),
        }

    # 6. Multi-Dim RMSNorm + 6-Stem partial `active_stem_ids=[0]` + `torch.inference_mode()` + Padded BandSplit NaN isolation
    with torch.no_grad():
        rmsnorm_multi = {}
        for dim_test in (192, 384, 512):
            rn = RMSNorm(dim_test).eval().to(dev)
            rn.gamma.copy_(torch.randn(dim_test, device=dev) * 0.2 + 1.0)
            xt = torch.randn(60, 1024, dim_test, device=dev, dtype=torch.float16)
            with torch.amp.autocast("cuda", enabled=True):
                yr = rn(xt).half()
            t_pt = bench_ms(lambda: rn(xt), warmup=5, iters=20)
            sops._patch_rmsnorm(rn, ext)
            with torch.amp.autocast("cuda", enabled=True):
                yh = rn(xt)
            t_hp = bench_ms(lambda: rn(xt), warmup=5, iters=20)
            err = nrmse(yr, yh)
            assert err < 1e-3
            rmsnorm_multi[f"d{dim_test}"] = {"nrmse": err, "pytorch_ms": round(t_pt, 4), "hip_ms": round(t_hp, 4), "speedup": round(t_pt / t_hp, 3)}
            print(f"[6a] RMSNorm(D={dim_test}): nrmse={err:.2e} | PyTorch={t_pt:.3f}ms -> HIP={t_hp:.3f}ms ({t_pt/t_hp:.2f}x)")
        report["checks"]["rmsnorm_multidim"] = rmsnorm_multi

        wav_test = torch.randn(1, 2, 131072, device=dev, dtype=torch.float32) * 0.2
        bs6 = BSRoformer(dim=384, depth=4, stereo=True, num_stems=6, time_transformer_depth=1, freq_transformer_depth=1, flash_attn=True).eval().to(dev)
        x_me6 = torch.randn(1, 256, 62, 384, device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", enabled=True):
            me6_ref = torch.stack([fn(x_me6) for fn in bs6.mask_estimators], dim=1)
            y6_ref = bs6(wav_test).clone()
            y6_sub_ref = bs6(wav_test, active_stem_ids=[0]).clone()
        sops.STATS.clear()
        p6_info = sops.install_seplab_hip(bs6)
        # Run under `torch.inference_mode()` AND partial `active_stem_ids=[0]`!
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
            me6_hip = torch.stack([fn(x_me6) for fn in bs6.mask_estimators], dim=1)
            y6_hip = bs6(wav_test).clone()
            y6_sub_hip = bs6(wav_test, active_stem_ids=[0])
        assert isinstance(y6_sub_hip, torch.Tensor) and y6_sub_hip.shape == y6_sub_ref.shape, f"active_stem_ids=[0] broke output: {type(y6_sub_hip)}"
        assert not hasattr(bs6, "_seplab_ms_me_slot"), "Multi-stem slot leaked after partial stem call!"
        snr_me6 = snr_tensor_db(me6_ref, me6_hip)
        snr_bs6 = snr_tensor_db(y6_ref, y6_hip)
        assert snr_me6 > 80.0 and snr_bs6 > 58.0
        print(f"[6b] MCV 6-Stem BS-Roformer-SW (dim=384, inference_mode + active_stem_ids=[0] OK): ME_SNR={snr_me6:.2f}dB, E2E_SNR={snr_bs6:.2f}dB")
        del bs6
        torch.cuda.empty_cache()

        mbr = MelBandRoformer(dim=384, depth=4, stereo=True, num_stems=2, num_bands=60, time_transformer_depth=1, freq_transformer_depth=1, flash_attn=True).eval().to(dev)
        # Test NaN isolation in padded BandSplit: NaN in band 0 must NEVER contaminate bands 1..59!
        bs_mel_in = torch.randn(1, 32, sum(mbr.band_split.dim_inputs), device=dev, dtype=torch.float32)
        bs_mel_in[:, :, 0] = float("nan")
        sops.install_seplab_hip(mbr)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
            bs_mel_out = mbr.band_split(bs_mel_in)
            assert torch.isfinite(bs_mel_out[:, :, 1:, :]).all(), "NaN leaked from band 0 into padded bands 1..59!"
            ym_hip = mbr(wav_test, active_stem_ids=[0])
            assert isinstance(ym_hip, torch.Tensor) and torch.isfinite(ym_hip).all()
        del mbr
        torch.cuda.empty_cache()

        report["checks"]["mcv_roformer_variants"] = {
            "standalone_6stem_me_snr_db": round(snr_me6, 2),
            "bs_roformer_6stem_d384_snr_db": round(snr_bs6, 2),
            "partial_active_stem_ids_tensor_ok": True,
            "inference_mode_ok": True,
            "padded_bandsplit_nan_isolated": True,
        }

    # 7. Cross-Venv Real `audio-separator` (`uvr_lib_v5` BSRoformer + `.half()` + regional compile bypass) Smoke Test!
    vr_py = Path(os.environ.get("SEPLAB_VR_PYTHON", str(Path.home() / "DevSpace" / "sep-lab" / ".venv-vr" / "bin" / "python")))
    if vr_py.is_file():
        cross_code = f"""
import json, sys, torch
sys.path.insert(0, {str(REPO / 'src')!r})
import seplab_rdna2_ops as sops
hook_ok = sops.install_audio_separator_hook()
assert hook_ok is True
from audio_separator.separator.roformer.roformer_loader import RoformerLoader
from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import DEFAULT_FREQS_PER_BANDS
loader = RoformerLoader()
cfg = {{'dim': 384, 'depth': 2, 'stereo': True, 'num_stems': 6, 'time_transformer_depth': 1, 'freq_transformer_depth': 1, 'freqs_per_bands': DEFAULT_FREQS_PER_BANDS, 'dim_head': 64, 'heads': 8}}
res = loader.load_model('/nonexistent_weights_in_memory.ckpt', cfg, device='cuda:0')
assert res.success and getattr(res.model, '_seplab_hip_installed', False)
# Simulate MDXCSeparator native FP16 conversion (.half() while keeping float32 rotary freqs)
from rotary_embedding_torch import RotaryEmbedding
rf = [(m, m.freqs.detach().float().clone()) for m in res.model.modules() if isinstance(m, RotaryEmbedding)]
res.model.half()
for m, f in rf: m.freqs.data = f.to(m.freqs.device)
x = torch.randn(1, 2, 65536, device='cuda:0', dtype=torch.float16) * 0.2
with torch.inference_mode():
    y = res.model(x)
assert y.shape[1] == 6 and torch.isfinite(y).all() and sops.STATS['hip_multistem_me_s6'] > 0 and sops.STATS['hip_rmsnorm_d384'] > 0
print('CROSS_VENV_AUDIO_SEPARATOR_OK', dict(sops.STATS))
"""
        proc = subprocess.run([str(vr_py), "-B", "-c", cross_code], text=True, capture_output=True, check=True)
        assert "CROSS_VENV_AUDIO_SEPARATOR_OK" in proc.stdout, proc.stdout + proc.stderr
        print("[7] Cross-Venv `audio-separator` (.venv-vr, ctypes ABI-free + .half() + inference_mode): PASS!")
        report["checks"]["cross_venv_audio_separator_smoke"] = {"passed": True, "venv": str(vr_py).replace(str(Path.home()), "~")}

    out_p = REPO / "results" / "v2_unit_ops_verification.json"
    out_p.write_text(json.dumps(report, indent=2))
    print("ALL UNIT CHECKS PASSED! Saved ->", out_p)


if __name__ == "__main__":
    main()
