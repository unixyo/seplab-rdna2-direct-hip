#!/usr/bin/env python3
"""Focused v2 mask/FFN validation and measured MaskEstimator workspace ablations."""
from __future__ import annotations
import argparse
import ctypes
import gc
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "src"), str(REPO / "src/msst-main"), str(REPO / "src/PoPE-pytorch")]
import torch
import torch.nn.functional as F
import seplab_rdna2_ops as ops
from seplab_v2_masks import eval_me_stack_microbatched, _get_mel_csr
from models.bs_roformer.bs_roformer import BSRoformer
from models.bs_roformer.mel_band_roformer import MelBandRoformer


def snr(a, b):
    a, b = a.double(), b.double()
    return float((10 * torch.log10(a.square().sum() / (a - b).square().sum().clamp_min(1e-30))).item())


def measure(fn, repeats=5):
    for _ in range(2):
        value = fn()
    del value
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del value
    return {"median_ms": statistics.median(samples),
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "workspace_mib": (torch.cuda.max_memory_allocated() - allocated) / 2**20,
            "samples_ms": samples}


def run_kernels(ext):
    result = {}
    ctypes_ext = ops._CtypesSeplabExt(ctypes.CDLL(str(REPO / "hip/librdna2_seplab.so")))
    for dim in (192, 256, 384, 512):
        x = torch.randn(8193, 4 * dim, device="cuda", dtype=torch.float16) * 2
        bias = torch.randn(4 * dim, device="cuda") * 0.1
        for round_bias in (False, True):
            value = x.float() + bias
            if round_bias:
                value = value.half().float()
            reference = F.gelu(value).half()
            y = ext.bias_gelu_fp16(x, bias, round_bias, False)
            yc = ctypes_ext.bias_gelu_fp16(x, bias, round_bias, False)
            yi = x.clone()
            returned = ext.bias_gelu_fp16(yi, bias, round_bias, True)
            assert torch.equal(y, yc) and torch.equal(y, yi) and returned.data_ptr() == yi.data_ptr()
            error = (reference.float() - y.float()).square().mean().sqrt() / reference.float().square().mean().sqrt()
            assert float(error) < 1e-4
            result[f"bias_gelu_d{dim}_round{int(round_bias)}"] = {
                "relative_rms_error": float(error), "cpp_ctypes_identical": True,
                "inplace_identical": True, **measure(lambda: ext.bias_gelu_fp16(x, bias, round_bias, False))}
    del x, bias, reference, y, yc, yi, value
    torch.cuda.empty_cache()

    model = MelBandRoformer(dim=192, depth=1, stereo=True, num_stems=1, num_bands=60).eval().cuda()
    fc = int(model.num_bands_per_freq.numel()) * 2
    source = int(model.freq_indices.numel())
    masks = torch.randn(1, 1, source, 948, 2, device="cuda", dtype=torch.float16) * 0.1
    z = torch.randn(1, fc, 948, device="cuda", dtype=torch.complex64)
    csr = _get_mel_csr(model, fc, 2, z.device)
    idx = model.freq_indices.reshape(1, 1, source, 1).expand(1, 1, source, 948)
    denom = model.num_bands_per_freq.repeat_interleave(2).reshape(1, 1, fc, 1)
    def baseline():
        mask = torch.view_as_complex(masks.float())
        summed = torch.zeros((1, 1, fc, 948), device="cuda", dtype=torch.complex64).scatter_add_(2, idx, mask)
        out = z[:, None] * (summed / denom.clamp(min=1e-8))
        return out.reshape(1, 1, fc // 2, 2, 948).permute(0, 1, 3, 2, 4).reshape(2, fc // 2, 948).contiguous()
    for zero_dc in (False, True):
        reference = baseline()
        if zero_dc:
            reference[:, 0] = 0
        y = ext.mel_mask_csr_fp16(masks, z, csr["offsets"], csr["indices"], 2, zero_dc)
        yc = ctypes_ext.mel_mask_csr_fp16(masks, z, csr["offsets"], csr["indices"], 2, zero_dc)
        y2 = ext.mel_mask_csr_fp16(masks, z, csr["offsets"], csr["indices"], 2, zero_dc)
        assert torch.equal(y, yc) and torch.equal(y, y2)
        score = snr(torch.view_as_real(reference), torch.view_as_real(y))
        assert score > 120 and torch.isfinite(y).all()
        result[f"mel_csr_dc{int(zero_dc)}"] = {
            "snr_db": score, "cpp_ctypes_identical": True, "deterministic": True,
            "baseline": measure(baseline),
            "hip": measure(lambda: ext.mel_mask_csr_fp16(masks, z, csr["offsets"], csr["indices"], 2, zero_dc))}
    bad_offsets = csr["offsets"].clone()
    bad_offsets[0] = -1
    bad = ext.mel_mask_csr_fp16(masks, z, bad_offsets, csr["indices"], 2, False)
    assert torch.count_nonzero(bad[0, 0]) == 0
    bad_indices = csr["indices"].clone()
    bad_indices[0] = source
    bad = ext.mel_mask_csr_fp16(masks, z, csr["offsets"], bad_indices, 2, False)
    assert torch.count_nonzero(bad[0, 0]) == 0
    result["malformed_csr_safe_zero"] = True
    return result


def run_me(v1_root):
    spec = importlib.util.spec_from_file_location("seplab_v1_mask_reference", str(v1_root / "src/seplab_rdna2_ops.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = BSRoformer(dim=384, depth=1, stereo=True, num_stems=6, flash_attn=True).eval().cuda()
    x = torch.randn(1, 948, 62, 384, device="cuda", dtype=torch.float16)
    count = ops._validate_me_mlp_structure(model.mask_estimators[0])
    cache = ops._build_me_stack_cache(list(model.mask_estimators), count, x.device, x.dtype)
    reference = module._eval_me_stack(x, cache, x.dtype)
    result = {"v1_all_stems": measure(lambda: module._eval_me_stack(x, cache, x.dtype), 3)}
    for chunk in (1, 2, 3, 6):
        value = eval_me_stack_microbatched(x, cache, x.dtype, stem_chunk=chunk)
        score = snr(reference, value)
        assert score >= 80
        repeat = eval_me_stack_microbatched(x, cache, x.dtype, stem_chunk=chunk)
        assert torch.equal(value, repeat)
        result[f"v2_chunk{chunk}"] = {"snr_db": score, "bitwise_equal": torch.equal(reference, value),
                                     **measure(lambda: eval_me_stack_microbatched(x, cache, x.dtype, stem_chunk=chunk), 3)}
        del value, repeat
    return result


def run_mel_model(ext):
    result = {}
    for channels, stems in ((1, 1), (2, 2)):
        model = MelBandRoformer(dim=192, depth=2, stereo=channels == 2, num_stems=stems,
                                num_bands=60, flash_attn=True, zero_dc=True).eval().cuda()
        ops.install_seplab_hip(model)
        x = torch.randn(1, channels, 65536, device="cuda") * 0.2
        choices = [None] if stems == 1 else [None, [1], [1, 0]]
        for active in choices:
            kwargs = {} if active is None else {"active_stem_ids": active}
            os.environ["SEPLAB_MEL_CSR"] = "0"
            reference = model(x, **kwargs)
            os.environ["SEPLAB_MEL_CSR"] = "1"
            value = model(x, **kwargs)
            repeat = model(x, **kwargs)
            score = snr(reference, value)
            assert score >= 110 and torch.equal(value, repeat)
            assert not hasattr(model, "_seplab_ms_me_slot")
            result[f"c{channels}_s{stems}_active{active}"] = {"snr_db": score, "deterministic": True}
        del model, x, reference, value, repeat
        torch.cuda.empty_cache()
    return result



def run_cross_venv():
    import subprocess
    venv = Path(os.environ.get("SEPLAB_VR_PYTHON", str(Path.home() / "DevSpace" / "sep-lab" / ".venv-vr" / "bin" / "python")))
    if not venv.is_file():
        raise RuntimeError("Required cross-venv Python is missing")
    script = r"""
import json, sys, os, torch, ctypes
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import seplab_rdna2_ops as ops
ops._EXT = ops._CtypesSeplabExt(ctypes.CDLL(str(Path(sys.argv[1]).parent / "hip/librdna2_seplab.so")))
ops._TIER_BY_DEV.clear()
from audio_separator.separator.uvr_lib_v5.roformer.mel_band_roformer import MelBandRoformer
from rotary_embedding_torch import RotaryEmbedding
torch.manual_seed(20261129)
model = MelBandRoformer(dim=192,depth=2,stereo=True,num_stems=1,num_bands=60,flash_attn=True).eval().cuda()
rotary = [(m,m.freqs.detach().float().clone()) for m in model.modules() if isinstance(m,RotaryEmbedding)]
model.half()
for m,f in rotary:
    m.freqs.data=f.to(m.freqs.device)
ops.install_seplab_hip(model)
x=torch.randn(1,2,65536,device="cuda")*0.2
with torch.inference_mode(), torch.amp.autocast("cuda",enabled=True):
    os.environ["SEPLAB_MEL_CSR"]="0"
    reference=model(x)
    os.environ["SEPLAB_MEL_CSR"]="1"
    value=model(x)
    repeat=model(x)
    error=(reference.double()-value.double()).square().sum()
    score=float((10*torch.log10(reference.double().square().sum()/error.clamp_min(1e-30))).item())
print("V2_CROSS_DIAGNOSTIC", score, bool(torch.equal(value,repeat)), bool(torch.isfinite(value).all()), float((value-repeat).abs().max()), flush=True)
assert score>110 and torch.equal(value,repeat) and torch.isfinite(value).all()
assert ops.STATS["hip_mel_csr_mask"]>0
assert ops.get_tier_info()["binding"]=="ctypes_pure_hip"
print("V2_CROSS_MEL "+json.dumps({"snr_db":score,"deterministic":True,"finite":True,"binding":"ctypes_pure_hip","stats":dict(ops.STATS)}))
"""
    p = subprocess.run([str(venv), "-B", "-c", script, str(REPO / "src")],
                       capture_output=True, text=True, check=False)
    if p.returncode:
        raise RuntimeError(p.stdout + p.stderr)
    lines = [line for line in p.stdout.splitlines() if line.startswith("V2_CROSS_MEL ")]
    if not lines:
        raise RuntimeError(p.stdout + p.stderr)
    return json.loads(lines[-1].split(" ", 1)[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sections", nargs="+", choices=("kernels", "me", "mel-model", "cross-venv"), default=["kernels", "me", "mel-model", "cross-venv"])
    parser.add_argument("--compare-root", type=Path, default=Path("/tmp/seplab_v1_floor"))
    parser.add_argument("--output", type=Path, default=REPO / "results/v2_masks_ablation.json")
    args = parser.parse_args()
    torch.manual_seed(20261129)
    ext = ops.load_hip_ext()
    result = {}
    with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
        if "kernels" in args.sections:
            result["kernels"] = run_kernels(ext)
            gc.collect()
            torch.cuda.empty_cache()
        if "me" in args.sections:
            result["mask_estimator"] = run_me(args.compare_root)
            gc.collect()
            torch.cuda.empty_cache()
        if "mel-model" in args.sections:
            result["mel_model"] = run_mel_model(ext)
    if "cross-venv" in args.sections:
        gc.collect()
        torch.cuda.empty_cache()
        result["cross_venv_mel"] = run_cross_venv()
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("V2_MASKS_PASS", args.output)


if __name__ == "__main__":
    main()
