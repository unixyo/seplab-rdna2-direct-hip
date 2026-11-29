#!/usr/bin/env python3
"""One isolated MCV architecture leg; imports model/operator code from --root only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--architecture", choices=("bs_roformer_6stem_d384", "mel_band_roformer_d384"), required=True)
    ap.add_argument("--backend", choices=("hip", "fp16_sdpa"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--timed-runs", type=int, default=3)
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(root / "src"), str(root / "src" / "msst-main"), str(root / "src" / "PoPE-pytorch")]

    import numpy as np
    import torch
    import torch.nn.functional as F
    import seplab_rdna2_ops as sops
    from models.bs_roformer import attend as attend_mod
    from models.bs_roformer import bs_roformer as bsr_mod
    from models.bs_roformer import mel_band_roformer as mel_mod

    origins = {name: str(Path(mod.__file__).resolve()) for name, mod in (
        ("ops", sops), ("bs_roformer", bsr_mod), ("mel_band_roformer", mel_mod), ("attend", attend_mod))}
    for origin in origins.values():
        assert Path(origin).is_relative_to(root), f"Cross-root import: {origin}"

    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    x_cpu = torch.randn(1, 2, 485100, generator=generator, dtype=torch.float32) * 0.25
    if args.architecture == "bs_roformer_6stem_d384":
        model = bsr_mod.BSRoformer(dim=384, depth=8, stereo=True, num_stems=6,
                                  time_transformer_depth=1, freq_transformer_depth=1, flash_attn=True)
    else:
        model = mel_mod.MelBandRoformer(dim=384, depth=6, stereo=True, num_stems=1, num_bands=60,
                                       time_transformer_depth=1, freq_transformer_depth=1, flash_attn=True)
    model.eval()
    state_hash = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        state_hash.update(name.encode())
        state_hash.update(str(tuple(value.shape)).encode())
        state_hash.update(value.detach().contiguous().numpy().tobytes())
    input_hash = hashlib.sha256(x_cpu.numpy().tobytes()).hexdigest()

    if args.backend == "fp16_sdpa":
        def sdpa(self, q, k, v):
            scale = self.scale if self.scale is not None else q.shape[-1] ** -0.5
            batch, heads, nq, dim = q.shape
            qf = q.reshape(batch * heads, 1, nq, dim)
            kf = k.reshape(batch * heads, 1, k.shape[2], dim)
            vf = v.reshape(batch * heads, 1, v.shape[2], dim)
            parts = [F.scaled_dot_product_attention(qf[s:s + 64], kf[s:s + 64], vf[s:s + 64], scale=scale)
                     for s in range(0, batch * heads, 64)]
            return torch.cat(parts, dim=0).reshape(batch, heads, nq, dim)
        attend_mod.Attend.flash_attn = sdpa

    device = torch.device("cuda:0")
    model.to(device)
    x = x_cpu.to(device)
    del x_cpu
    if args.backend == "hip":
        sops.STATS.clear()
        sops.install_seplab_hip(model, d64_long_mode=0, batch_bands=True, disable_checkpoint=True)

    raw_nonfinite = torch.zeros((), dtype=torch.int64, device=device)
    raw_calls = 0

    def raw_hook(_module, _inputs, output):
        nonlocal raw_calls
        raw_calls += 1
        def count(value):
            if isinstance(value, torch.Tensor):
                raw_nonfinite.add_((~torch.isfinite(value)).sum())
            elif isinstance(value, dict):
                for item in value.values():
                    count(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    count(item)
        count(output)

    handle = model.register_forward_hook(raw_hook)
    wall_samples, cuda_samples, vram_samples = [], [], []
    first_output = None
    within_repeat_max = 0.0
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
            warm = model(x)
            torch.cuda.synchronize()
            del warm
            warm_nonfinite = int(raw_nonfinite.item())
            warm_calls = raw_calls
            raw_nonfinite.zero_()
            raw_calls = 0
            for _ in range(args.timed_runs):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                start.record()
                y = model(x)
                stop.record()
                torch.cuda.synchronize()
                wall_samples.append(time.perf_counter() - t0)
                cuda_samples.append(start.elapsed_time(stop))
                vram_samples.append(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                output = y.detach().float().cpu().numpy()
                if first_output is None:
                    first_output = output.copy()
                else:
                    within_repeat_max = max(within_repeat_max, float(np.max(np.abs(first_output - output))))
                del output, y
        count = int(raw_nonfinite.item())
    finally:
        handle.remove()

    assert first_output is not None
    np.save(out / "output.npy", first_output, allow_pickle=False)
    record = {
        "root": str(root), "architecture": args.architecture, "backend": args.backend,
        "seed": args.seed, "input_seed": args.seed + 1, "input_sha256": input_hash,
        "model_state_sha256": state_hash.hexdigest(), "import_origins": origins,
        "wall_sec_samples": wall_samples, "cuda_ms_samples": cuda_samples,
        "sec": statistics.median(wall_samples), "cuda_ms": statistics.median(cuda_samples),
        "peak_vram_mib": max(vram_samples), "output_shape": list(first_output.shape),
        "output_sha256": hashlib.sha256(first_output.tobytes()).hexdigest(),
        "output_nonfinite": int((~np.isfinite(first_output)).sum()),
        "warm_raw_nonfinite": warm_nonfinite, "warm_raw_calls": warm_calls,
        "raw_nonfinite": count, "raw_forward_calls": raw_calls,
        "within_process_repeat_max_abs": within_repeat_max,
        "hip_stats": dict(sops.STATS) if args.backend == "hip" else {},
        "torch_version": torch.__version__, "torch_num_threads": torch.get_num_threads(),
    }
    (out / "leg.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record), flush=True)
    assert warm_calls > 0 and raw_calls == args.timed_runs
    assert warm_nonfinite == count == record["output_nonfinite"] == 0, record
    assert within_repeat_max <= 1e-6, record
    if args.backend == "hip":
        assert any("flash" in key and value > 0 for key, value in sops.STATS.items()), "HIP attention silently fell back"
        sops.invalidate_seplab_caches(model)
    del model, x
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
