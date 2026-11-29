"""Bounded MaskEstimator workspaces and deterministic Mel-band reconstruction.

These inference-only helpers leave training and unsupported architectures on their
original forwards. Public tensor kernels are bound by seplab_rdna2_ops.
"""
from __future__ import annotations

import functools
import inspect
import os

import torch
import torch.nn.functional as F


def _me_block(x, cache, dtype, start, stop):
    B, T, bands, dim = x.shape
    bt = B * T
    stems = stop - start
    h = x.to(dtype).permute(2, 0, 1, 3).reshape(bands, bt, dim)
    if stems > 1:
        h = h.unsqueeze(0).expand(stems, bands, bt, dim).reshape(stems * bands, bt, dim)
    r0, r1 = start * bands, stop * bands
    for weight, bias in cache["hidden"]:
        # In-place activation is safe: this is an inference-only GEMM output.
        # It avoids a second S*F*BT*4D activation allocation and memory pass.
        new_h = torch.baddbmm(bias[r0:r1], h, weight[r0:r1])
        new_h.tanh_()
        h = new_h

    if "padded_out" in cache:
        weight, bias, dim_inputs = cache["padded_out"]
        y = torch.baddbmm(bias[r0:r1], h, weight[r0:r1]).reshape(stems, bands, bt, -1)
        outputs = []
        for f, dim_in in enumerate(dim_inputs):
            yf = F.glu(y[:, f, :, :2 * dim_in], dim=-1)
            outputs.append(yf.permute(1, 0, 2).reshape(B, T, stems, dim_in).permute(0, 2, 1, 3))
        return torch.cat(outputs, dim=-1)

    outputs = []
    row_views = cache.setdefault("_v2_block_rows", {})
    row_key = (start, stop)
    if row_key not in row_views:
        row_views[row_key] = [
            rows[start * group:stop * group] if r0 == 0 else rows[start * group:stop * group] - r0
            for _weight, _bias, rows, group, _dim in cache["buckets"]
        ]
    for bucket_idx, (weight, bias, row_indices, group, dim_in) in enumerate(cache["buckets"]):
        w0, w1 = start * group, stop * group
        if stems == 1 and group == bands:
            selected = h
        else:
            # Every bucket is laid out stem-major, exactly as the cache builder.
            # Subtracting r0 converts absolute stem rows to this block's rows.
            selected = h.index_select(0, row_views[row_key][bucket_idx])
        y = torch.baddbmm(bias[w0:w1], selected, weight[w0:w1])
        y = F.glu(y, dim=-1)
        y = y.reshape(stems, group, B, T, dim_in).permute(2, 0, 3, 1, 4)
        outputs.append(y.reshape(B, stems, T, group * dim_in))
    return torch.cat(outputs, dim=-1)


def eval_me_stack_microbatched(x, cache, dtype, stem_chunk=None):
    """Evaluate a cached S-stem stack in bounded groups, preserving stem order.

    The environment override is intended for measured 1/2/3/all ablations. The
    universal default is one stem to keep the inference workspace small.
    """
    stems = int(cache["S"])
    if stem_chunk is None:
        stem_chunk = int(os.environ.get("SEPLAB_ME_STEM_CHUNK", "1"))
    if stem_chunk <= 0:
        stem_chunk = stems
    stem_chunk = min(stem_chunk, stems)
    outs = [_me_block(x, cache, dtype, s, min(stems, s + stem_chunk))
            for s in range(0, stems, stem_chunk)]
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def _buffer_sig(t):
    version = 0 if t.is_inference() else int(t._version)
    return (int(t.data_ptr()), version, tuple(t.shape), t.device, t.dtype)


def _get_mel_csr(model, frequency_channels, channels, device):
    signature = (_buffer_sig(model.freq_indices), _buffer_sig(model.num_bands_per_freq),
                 int(frequency_channels), int(channels), device)
    cache = getattr(model, "_seplab_mel_csr_cache", None)
    if cache is not None and cache["signature"] == signature:
        return cache
    # Tiny immutable architecture table; one host transfer when it changes.
    sources = model.freq_indices.detach().cpu().tolist()
    buckets = [[] for _ in range(frequency_channels)]
    for i, f in enumerate(sources):
        f = int(f)
        if f < 0 or f >= frequency_channels:
            raise ValueError("Mel frequency index outside STFT range")
        buckets[f].append(i)
    declared = model.num_bands_per_freq.detach().cpu().repeat_interleave(channels).tolist()
    counts = [len(row) for row in buckets]
    # If a caller changes the denominator independently, preserve its original
    # semantics rather than silently replacing that denominator by CSR counts.
    valid = len(declared) == len(counts) and all(a == b for a, b in zip(declared, counts))
    offsets = [0]
    order = []
    for row in buckets:
        order.extend(row)
        offsets.append(len(order))
    cache = {
        "signature": signature,
        "valid": valid,
        "offsets": torch.tensor(offsets, device=device, dtype=torch.int32),
        "indices": torch.tensor(order, device=device, dtype=torch.int32),
    }
    model._seplab_mel_csr_cache = cache
    return cache


def patch_mel_roformer(model, ext, stats):
    """Fuse overlap averaging, complex mask multiply, channel transpose and DC.

    Supports both MSST MelBandRoformer (skip/linear blocks and selected stems)
    and audio-separator's MelBandRoformer. Training/loss paths are untouched.
    """
    required = ("freq_indices", "num_bands_per_freq", "band_split", "mask_estimators",
                "layers", "stft_kwargs", "stft_window_fn", "audio_channels")
    if model.__class__.__name__ != "MelBandRoformer" or not all(hasattr(model, k) for k in required):
        return False
    original = model.forward
    if getattr(original, "_seplab_mel_csr_patched", False):
        return False
    signature = inspect.signature(original)
    audio_separator = model.__class__.__module__.startswith("audio_separator.")
    # The installed audio-separator forward stores zero_dc/skip_connection but
    # never consumes them. Preserve that forward's math; only MSST applies them.
    first_weight = next(model.parameters())

    @functools.wraps(original)
    def forward(raw_audio, *args, **kwargs):
        bound = signature.bind(raw_audio, *args, **kwargs)
        target = bound.arguments.get("target")
        apply_skip = not audio_separator and bool(getattr(model, "skip_connection", False))
        apply_dc = not audio_separator and bool(getattr(model, "zero_dc", False))
        amp_dtype = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else first_weight.dtype
        if (model.training or torch.is_grad_enabled() or raw_audio.requires_grad
                or not raw_audio.is_cuda or target is not None or amp_dtype != torch.float16
                or os.environ.get("SEPLAB_MEL_CSR", "1") == "0"):
            return original(raw_audio, *args, **kwargs)
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(1)
        if raw_audio.ndim != 3:
            return original(raw_audio, *args, **kwargs)
        batch, channels, samples = raw_audio.shape
        if channels != int(model.audio_channels):
            return original(raw_audio, *args, **kwargs)
        istft_length = samples if model.match_input_audio_length else None
        if audio_separator:
            # Its published forward builds the Hann window on CPU first.
            window = model.stft_window_fn().to(raw_audio.device)
        else:
            try:
                window = model.stft_window_fn(device=raw_audio.device)
            except TypeError:
                window = model.stft_window_fn().to(raw_audio.device)
        z = torch.stft(raw_audio.reshape(batch * channels, samples),
                       **model.stft_kwargs, window=window, return_complex=True)
        freqs, times = z.shape[-2:]
        z = z.reshape(batch, channels, freqs, times).permute(0, 2, 1, 3)
        z = z.reshape(batch, freqs * channels, times).contiguous()
        if z.dtype != torch.complex64:
            return original(raw_audio, *args, **kwargs)
        csr = _get_mel_csr(model, freqs * channels, channels, raw_audio.device)
        if not csr["valid"]:
            return original(raw_audio, *args, **kwargs)
        x = torch.view_as_real(z).index_select(1, model.freq_indices)
        x = x.permute(0, 2, 1, 3).reshape(batch, times, -1)
        if audio_separator:
            x = x.to(next(model.band_split.parameters()).dtype)
        x = model.band_split(x)
        bands, dim = x.shape[-2:]
        previous = []
        for block in model.layers:
            if len(block) == 3:
                linear, time_attn, freq_attn = block
                x = linear(x.reshape(batch, times * bands, dim)).reshape(batch, times, bands, dim)
            else:
                time_attn, freq_attn = block
            if apply_skip:
                for prior in previous:
                    x = x + prior
            x = x.permute(0, 2, 1, 3).reshape(batch * bands, times, dim)
            x = time_attn(x)
            x = x.reshape(batch, bands, times, dim).permute(0, 2, 1, 3)
            x = freq_attn(x.reshape(batch * times, bands, dim))
            x = x.reshape(batch, times, bands, dim)
            if apply_skip:
                previous.append(x)
        active = bound.arguments.get("active_stem_ids")
        heads = model.mask_estimators if active is None else [model.mask_estimators[i] for i in active]
        stems = len(heads)
        masks = torch.stack([head(x) for head in heads], dim=1)
        source_bins = int(model.freq_indices.numel())
        masks = masks.reshape(batch, stems, times, source_bins, 2).permute(0, 1, 3, 2, 4).contiguous()
        if masks.dtype != torch.float16:
            # Guard for an exotic MaskEstimator that opts out of AMP.
            return original(raw_audio, *args, **kwargs)
        out = ext.mel_mask_csr_fp16(masks, z, csr["offsets"], csr["indices"],
                                  channels, apply_dc)
        y = torch.istft(out, **model.stft_kwargs, window=window,
                        return_complex=False, length=istft_length)
        y = y.reshape(batch, stems, channels, -1)
        stats["hip_mel_csr_mask"] += 1
        return y[:, 0] if stems == 1 else y

    forward._seplab_mel_csr_patched = True
    forward._orig_forward = original
    model.forward = forward
    return True
